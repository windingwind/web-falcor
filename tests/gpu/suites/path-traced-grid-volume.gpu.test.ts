/**
 * PathTracer grid-volume transport (PathTracedGridVolume.slang, docs/path-traced-grid-volumes-design.md). Each scene
 * holds one GridVolume whose density grid the test builds voxel by voxel, so every expectation is analytic:
 *  - volumeFreeSceneUnchanged: the fixed-seed volume-free scene matches its recorded output hash.
 *  - beerLambertSlab: an absorbing homogeneous slab in front of an emissive backdrop passes exp(-sigma L / cos) of it.
 *  - stepSlabTransmittance: a slab whose layers and halves differ passes the piecewise transmittance in each half.
 *  - surfaceShadowThroughMedium: NEE from a floor to a point light behind the slab is attenuated by the slab.
 *  - emissiveSlab: an absorbing emissive slab over nothing glows Le (1 - T); pixels beside it stay background.
 *  - colouredAlbedoChannels: with a coloured albedo, each channel's emission follows (1 - albedo) sigma_t Le and
 *    in-scattered light follows albedo, channel by channel (a cyan albedo makes lit media cyan, emission orange).
 *  - singleScattering: a scattering cube lit by a point light matches a quadrature of the single-scattering integral.
 *  - disabledLeavesVolumeInvisible: useGridVolumes = false renders the volume scene as if the volume were absent.
 *  - coldVsConsecutive / freshGraphRepeat: fixed-seed frames repeat bit for bit.
 *  - invalidPropertiesRejected: a non-boolean useGridVolumes is rejected; the setter leaves the state unchanged.
 */

import {
    Grid,
    RenderGraph,
    buildNanoVDBGrid,
    createPass,
    float3,
    initScripting,
    runSceneScript,
    type Device,
    type ParsedFloatGrid,
    type Scene,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { makeScene, read } from "./stylize-helpers.js";

type Vec3 = [number, number, number];

const kHashImageSize = 128;
// Statistical tests: 64 x 64 pixels at 16 spp give 65536 paths per image.
const kImageSize = 64;
const kSamplesPerPixel = 16;
const kVoxelSize = 0.05;
// Zero-valued active voxels around each grid: the stochastic trilinear lookup ramps over one voxel at every face, and
// two layers keep that ramp inside the grid's bounds, so the optical depth along a line through a face is exactly
// densityScale * voxelSize * (sum of the voxel values the line crosses), the step-function value.
const kPadding = 2;
// Falcor's 50 mm lens on its 24 mm frame: a 27 degree field of view keeps every camera ray inside the slabs below.
const kFocalLengthMm = 50;
// NanoVDB leaves are 8^3 voxels.
const kLeafDim = 8;

/** FNV-1a over the bit patterns of a float array. */
function fnv1a(values: Float32Array): string {
    const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
    let hash = 0x811c9dc5;
    for (const word of words) {
        for (let shift = 0; shift < 32; shift += 8) {
            hash ^= (word >>> shift) & 0xff;
            hash = Math.imul(hash, 0x01000193) >>> 0;
        }
    }
    return hash.toString(16).padStart(8, "0");
}

/**
 * A grid of size[0] x size[1] x size[2] voxels with values value(i, j, k), padded by kPadding active zero voxels.
 * Index (i, j, k) maps to world translation + (i, j, k) * kVoxelSize; Falcor's stochastic lookup centres voxel i at
 * index i + 0.5, so the voxel's value fills the world interval [i, i + 1] * kVoxelSize + translation.
 */
function buildGrid(size: Vec3, value: (i: number, j: number, k: number) => number, translation: Vec3): ParsedFloatGrid {
    const leaves = new Map<string, { origin: Vec3; mask: Uint8Array; values: Float32Array }>();
    for (let i = -kPadding; i < size[0] + kPadding; i++) {
        for (let j = -kPadding; j < size[1] + kPadding; j++) {
            for (let k = -kPadding; k < size[2] + kPadding; k++) {
                const origin: Vec3 = [i, j, k].map((c) => Math.floor(c / kLeafDim) * kLeafDim) as Vec3;
                const key = origin.join(",");
                let leaf = leaves.get(key);
                if (!leaf) leaves.set(key, (leaf = { origin, mask: new Uint8Array(64), values: new Float32Array(512) }));
                const inside = i >= 0 && j >= 0 && k >= 0 && i < size[0] && j < size[1] && k < size[2];
                // Leaf voxel order is x-major: n = x * 64 + y * 8 + z.
                const n = ((i - origin[0]) << 6) | ((j - origin[1]) << 3) | (k - origin[2]);
                leaf.values[n] = inside ? value(i, j, k) : 0;
                leaf.mask[n >> 3]! |= 1 << (n & 7);
            }
        }
    }
    const list = [...leaves.values()];
    return {
        translation,
        scale: kVoxelSize,
        background: 0,
        leafOrigins: list.map((leaf) => leaf.origin),
        leafMasks: list.map((leaf) => leaf.mask),
        leafValues: list.map((leaf) => leaf.values),
    };
}

/** Medium and scene content of a test scene; the script's placeholder grids are replaced by `density` / `emission`. */
interface VolumeSceneDesc {
    density: ParsedFloatGrid;
    densityScale: number;
    /** Single-scattering albedo, grey or per channel. */
    albedo: number | Vec3;
    anisotropy?: number;
    emission?: { grid: ParsedFloatGrid; scale: number };
    /** Emissive backdrop quad (radiance 1) at y = -1 facing +y. */
    backdrop?: boolean;
    /** Diffuse floor at y = -1 facing +y. */
    floor?: boolean;
    pointLight?: { position: Vec3; intensity: number };
    camera: { position: Vec3; target: Vec3; up: Vec3 };
}

/** Builds the scene through a pyscene (as users do), then swaps in the test's grids and re-uploads them. */
async function makeVolumeScene(device: Device, desc: VolumeSceneDesc): Promise<Scene> {
    await initScripting("/node_modules/pyodide");
    const lines = [
        "v = GridVolume('medium')",
        // Placeholders: the bridge needs a grid at build time; the test's own grids replace them below.
        "v.densityGrid = Grid.createBox(0.5, 0.5, 0.5, 0.05)",
        `v.densityScale = ${desc.densityScale}`,
        `v.albedo = float3(${(typeof desc.albedo === "number" ? [desc.albedo, desc.albedo, desc.albedo] : desc.albedo).join(", ")})`,
        `v.anisotropy = ${desc.anisotropy ?? 0}`,
    ];
    if (desc.emission) lines.push("v.emissionGrid = Grid.createBox(0.5, 0.5, 0.5, 0.05)", `v.emissionScale = ${desc.emission.scale}`);
    lines.push("sceneBuilder.addGridVolume(v)");
    const quad = (name: string, material: string[]) => [
        `${name} = StandardMaterial('${name}')`,
        ...material.map((line) => `${name}.${line}`),
        `sceneBuilder.addMeshInstance(sceneBuilder.addNode('${name}', Transform(translation=float3(0, -1, 0))), ` +
            `sceneBuilder.addTriangleMesh(TriangleMesh.createQuad(float2(20, 20)), ${name}))`,
    ];
    if (desc.backdrop) lines.push(...quad("backdrop", ["baseColor = float4(0, 0, 0, 1)", "emissiveColor = float3(1, 1, 1)"]));
    if (desc.floor) lines.push(...quad("floor", ["baseColor = float4(0.8, 0.8, 0.8, 1)"]));
    if (desc.pointLight) {
        const [x, y, z] = desc.pointLight.position;
        const intensity = desc.pointLight.intensity;
        lines.push(
            "light = PointLight('key')",
            `light.position = float3(${x}, ${y}, ${z})`,
            `light.intensity = float3(${intensity}, ${intensity}, ${intensity})`,
            "sceneBuilder.addLight(light)",
        );
    }
    const scene = await runSceneScript(device, lines.join("\n"), "");
    const volume = scene.gridVolumes[0]!;
    volume.setGrid("density", new Grid(device, buildNanoVDBGrid(desc.density)));
    if (desc.emission) volume.setGrid("emission", new Grid(device, buildNanoVDBGrid(desc.emission.grid)));
    scene.finalizeGridVolumes();

    const { position, target, up } = desc.camera;
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(...up));
    scene.camera.setAspectRatio(1);
    scene.camera.setFocalLength(kFocalLengthMm);
    return scene;
}

/** VBufferRT -> PathTracer at a fixed seed; returns the colour of the last of `frames` frames. */
async function renderPathTracer(
    device: Device,
    scene: Scene,
    properties: Record<string, unknown>,
    options: { size?: number; frames?: number } = {},
): Promise<Float32Array> {
    const size = options.size ?? kImageSize;
    const graph = new RenderGraph(device, "PathTracedGridVolume");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "V");
    graph.addPass(createPass(device, "PathTracer", { fixedSeed: 1, samplesPerPixel: kSamplesPerPixel, ...properties }), "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    graph.markOutput("PT.color");
    graph.setScene(scene);
    for (let frame = 0; frame < (options.frames ?? 1); frame++) graph.execute(device.renderContext);
    return read(device, graph.getOutput("PT.color")!);
}

/** Camera ray of every pixel (row-major from the top), as Camera::computeRayPinhole builds it without jitter. */
function cameraRays(scene: Scene, size: number): { origin: Vec3; dir: Vec3 }[] {
    const data = scene.camera.getData();
    const position = scene.camera.getPosition();
    const origin: Vec3 = [position.x, position.y, position.z];
    const rays: { origin: Vec3; dir: Vec3 }[] = [];
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const ndcX = ((x + 0.5) / size) * 2 - 1;
            const ndcY = 1 - ((y + 0.5) / size) * 2;
            const d: Vec3 = [
                ndcX * data.cameraU.x + ndcY * data.cameraV.x + data.cameraW.x,
                ndcX * data.cameraU.y + ndcY * data.cameraV.y + data.cameraW.y,
                ndcX * data.cameraU.z + ndcY * data.cameraV.z + data.cameraW.z,
            ];
            const length = Math.hypot(...d);
            rays.push({ origin, dir: [d[0] / length, d[1] / length, d[2] / length] });
        }
    }
    return rays;
}

/** Mean of the red channel over the pixels `select` keeps (all channels are equal in these grey scenes). */
function meanRed(image: Float32Array, select: (pixel: number) => boolean): { mean: number; count: number } {
    let sum = 0;
    let count = 0;
    for (let pixel = 0; pixel < image.length / 4; pixel++) {
        if (!select(pixel)) continue;
        sum += image[pixel * 4]!;
        count++;
    }
    return { mean: sum / Math.max(count, 1), count };
}

// The slab scenes: 64 x 8 x 64 voxels (3.2 m x 0.4 m x 3.2 m), centred on the y axis with its lower face at y = 0,
// seen from 4 m above; the 27 degree view meets the slab within 1 m of the axis, far from its 1.6 m edges.
const kSlabSize: Vec3 = [64, 8, 64];
const kSlabTranslation: Vec3 = [(-kSlabSize[0] / 2) * kVoxelSize, 0, (-kSlabSize[2] / 2) * kVoxelSize];
const kSlabCamera = { position: [0, 4, 0] as Vec3, target: [0, 0, 0] as Vec3, up: [0, 0, -1] as Vec3 };
// densityScale 2.5 per unit value: a full-density 0.4 m slab has optical depth 1 at normal incidence.
const kSlabDensityScale = 2.5;
// 4 sigma of the 65536-path mean of a Bernoulli(T) pixel is below 0.008.
const kTransmittanceTolerance = 0.01;

gpuTest("PathTracedGridVolume.beerLambertSlab", async ({ device }) => {
    const scene = await makeVolumeScene(device, {
        density: buildGrid(kSlabSize, () => 1, kSlabTranslation),
        densityScale: kSlabDensityScale,
        albedo: 0,
        backdrop: true,
        camera: kSlabCamera,
    });
    const image = await renderPathTracer(device, scene, { maxSurfaceBounces: 0 });
    const opticalDepth = kSlabDensityScale * kVoxelSize * kSlabSize[1];
    const expected = cameraRays(scene, kImageSize).map((ray) => Math.exp(-opticalDepth / Math.abs(ray.dir[1])));
    const measured = meanRed(image, () => true);
    const expectedMean = expected.reduce((a, b) => a + b, 0) / expected.length;
    let partial = 0;
    for (let pixel = 0; pixel < expected.length; pixel++) if (image[pixel * 4]! > 0 && image[pixel * 4]! < 1) partial++;
    console.error(
        `# Beer-Lambert slab: mean ${measured.mean.toFixed(4)} vs exp(-tau / cos) ${expectedMean.toFixed(4)}; ${partial} partial px`,
    );
    expectEq(Math.abs(measured.mean - expectedMean) < kTransmittanceTolerance, true, "the slab passes exp(-sigma L) of the backdrop");
    expectEq(partial > expected.length / 2, true, "pixels mix absorbed and passed paths");
    scene.destroy();
});

gpuTest("PathTracedGridVolume.stepSlabTransmittance", async ({ device }) => {
    // Left half (x < 0): every layer at value 1. Right half: four layers at 1, then four at 0.25.
    const halfColumns = kSlabSize[0] / 2;
    const value = (i: number, j: number) => (i < halfColumns || j < 4 ? 1 : 0.25);
    const scene = await makeVolumeScene(device, {
        density: buildGrid(kSlabSize, value, kSlabTranslation),
        densityScale: kSlabDensityScale,
        albedo: 0,
        backdrop: true,
        camera: kSlabCamera,
    });
    const image = await renderPathTracer(device, scene, { maxSurfaceBounces: 0 });
    const layerDepth = kSlabDensityScale * kVoxelSize;
    const depthLeft = layerDepth * 8;
    const depthRight = layerDepth * (4 + 4 * 0.25);
    const slabTop = kSlabSize[1] * kVoxelSize;
    // Keep rays that cross the whole slab at least two voxels from the x = 0 step between the halves.
    const margin = 2 * kVoxelSize;
    const rays = cameraRays(scene, kImageSize);
    const side = rays.map((ray) => {
        const xTop = ray.origin[0] + ((slabTop - ray.origin[1]) / ray.dir[1]) * ray.dir[0];
        const xBottom = ray.origin[0] + ((0 - ray.origin[1]) / ray.dir[1]) * ray.dir[0];
        if (Math.max(xTop, xBottom) < -margin) return -1;
        if (Math.min(xTop, xBottom) > margin) return 1;
        return 0;
    });
    const expectedMean = (which: number, depth: number) => {
        const values = rays.filter((_ray, i) => side[i] === which).map((ray) => Math.exp(-depth / Math.abs(ray.dir[1])));
        return values.reduce((a, b) => a + b, 0) / values.length;
    };
    const left = meanRed(image, (pixel) => side[pixel] === -1);
    const right = meanRed(image, (pixel) => side[pixel] === 1);
    const [expectedLeft, expectedRight] = [expectedMean(-1, depthLeft), expectedMean(1, depthRight)];
    console.error(
        `# step slab: left ${left.mean.toFixed(4)} vs ${expectedLeft.toFixed(4)} (${left.count} px), ` +
            `right ${right.mean.toFixed(4)} vs ${expectedRight.toFixed(4)} (${right.count} px)`,
    );
    // Each half holds about 1900 pixels (30000 paths): 4 sigma is below 0.012.
    const tolerance = 1.5 * kTransmittanceTolerance;
    expectEq(left.count > 1000 && right.count > 1000, true, "both halves are in view");
    expectEq(Math.abs(left.mean - expectedLeft) < tolerance, true, "the uniform half passes exp(-8 layers)");
    expectEq(Math.abs(right.mean - expectedRight) < tolerance, true, "the stepped half passes exp(-(4 + 4 x 0.25) layers)");
    scene.destroy();
});

gpuTest("PathTracedGridVolume.surfaceShadowThroughMedium", async ({ device }) => {
    // A floor below the slab, lit by a point light above it, seen from below the slab: only the shadow rays cross it.
    const light: Vec3 = [0, 3, 0];
    const desc: VolumeSceneDesc = {
        density: buildGrid(kSlabSize, () => 1, kSlabTranslation),
        densityScale: kSlabDensityScale,
        albedo: 0,
        floor: true,
        pointLight: { position: light, intensity: 20 },
        camera: { position: [0, -0.4, 2.5], target: [0, -1, 0], up: [0, 1, 0] },
    };
    const scene = await makeVolumeScene(device, desc);
    // maxSurfaceBounces 0: direct light at the floor only, so the unshadowed image is noise-free.
    const shadowed = await renderPathTracer(device, scene, { maxSurfaceBounces: 0 });
    const unshadowed = await renderPathTracer(device, scene, { maxSurfaceBounces: 0, useGridVolumes: false });

    const opticalDepth = kSlabDensityScale * kVoxelSize * kSlabSize[1];
    const rays = cameraRays(scene, kImageSize);
    let expected = 0;
    let measured = 0;
    let reference = 0;
    rays.forEach((ray, pixel) => {
        if (ray.dir[1] >= 0) return;
        const t = (-1 - ray.origin[1]) / ray.dir[1];
        const floorPoint = [0, 1, 2].map((c) => ray.origin[c]! + t * ray.dir[c]!);
        const toLight = [0, 1, 2].map((c) => light[c]! - floorPoint[c]!);
        // Keep shadow rays that cross the slab well inside its 1.6 m half-width.
        const crossing = Math.hypot(floorPoint[0]! + (toLight[0]! * 1) / toLight[1]!, floorPoint[2]! + (toLight[2]! * 1) / toLight[1]!);
        if (crossing > 1.2) return;
        const cosine = toLight[1]! / Math.hypot(...toLight);
        expected += unshadowed[pixel * 4]! * Math.exp(-opticalDepth / cosine);
        measured += shadowed[pixel * 4]!;
        reference += unshadowed[pixel * 4]!;
    });
    console.error(`# floor shadow: lit share ${(measured / reference).toFixed(4)} vs transmittance ${(expected / reference).toFixed(4)}`);
    expectEq(reference > 0, true, "the floor is lit");
    expectEq(Math.abs(measured - expected) / reference < 0.02, true, "NEE from the floor is attenuated by the slab's transmittance");
    scene.destroy();
});

gpuTest("PathTracedGridVolume.emissiveSlab", async ({ device }) => {
    // An absorbing slab with a uniform emission grid in front of nothing: a camera ray gathers
    // integral of T sigma Le = Le (1 - T). The slab is narrowed to 1.2 m so empty sky shows beside it.
    const size: Vec3 = [24, 8, 24];
    const translation: Vec3 = [(-size[0] / 2) * kVoxelSize, 0, (-size[2] / 2) * kVoxelSize];
    const emissionScale = 2;
    // The emission grid extends over the density grid's padding: emission is then 1 wherever the (ramped) density is
    // non-zero, and the gathered radiance is exactly the integral of T sigma Le with constant Le.
    const emissionSize: Vec3 = [size[0] + 2 * kPadding, size[1] + 2 * kPadding, size[2] + 2 * kPadding];
    const emissionTranslation: Vec3 = [0, 1, 2].map((c) => translation[c]! - kPadding * kVoxelSize) as Vec3;
    const emissionGrid = buildGrid(emissionSize, () => 1, emissionTranslation);
    const scene = await makeVolumeScene(device, {
        density: buildGrid(size, () => 1, translation),
        densityScale: kSlabDensityScale,
        albedo: 0,
        emission: { grid: emissionGrid, scale: emissionScale },
        camera: kSlabCamera,
    });
    const image = await renderPathTracer(device, scene, { maxSurfaceBounces: 0 });
    const opticalDepth = kSlabDensityScale * kVoxelSize * size[1];
    const halfWidth = (size[0] / 2) * kVoxelSize;
    // Rays that cross the slab's top and bottom faces two voxels inside its sides, and rays that miss its bounds.
    const rays = cameraRays(scene, kImageSize);
    const footprint = rays.map((ray) => {
        const reach = (y: number) => [0, 2].map((c) => Math.abs(ray.origin[c]! + ((y - ray.origin[1]) / ray.dir[1]) * ray.dir[c]!));
        const extent = Math.max(...reach(0), ...reach(size[1] * kVoxelSize));
        // The bounds include the padding voxels.
        if (extent > halfWidth + (kPadding + 1) * kVoxelSize) return -1;
        return extent < halfWidth - 2 * kVoxelSize ? 1 : 0;
    });
    let expectedSum = 0;
    let count = 0;
    rays.forEach((ray, pixel) => {
        if (footprint[pixel] !== 1) return;
        expectedSum += emissionScale * (1 - Math.exp(-opticalDepth / Math.abs(ray.dir[1])));
        count++;
    });
    const inside = meanRed(image, (pixel) => footprint[pixel] === 1);
    let outsideNonZero = 0;
    let outsideCount = 0;
    for (let pixel = 0; pixel < rays.length; pixel++) {
        if (footprint[pixel] !== -1) continue;
        outsideCount++;
        if (image[pixel * 4] !== 0 || image[pixel * 4 + 1] !== 0 || image[pixel * 4 + 2] !== 0) outsideNonZero++;
    }
    const expectedMean = expectedSum / count;
    console.error(
        `# emissive slab: ${inside.mean.toFixed(4)} vs Le (1 - T) ${expectedMean.toFixed(4)} (${count} px); ` +
            `${outsideNonZero} of ${outsideCount} sky px non-zero`,
    );
    expectEq(count > 500 && outsideCount > 500, true, "the slab and the sky beside it are in view");
    expectEq(Math.abs(inside.mean - expectedMean) < 2 * kTransmittanceTolerance * emissionScale, true, "the slab glows Le (1 - T)");
    expectEq(outsideNonZero, 0, "the sky beside the volume stays the (black) background");
    scene.destroy();
});

/** Per-channel means of an image (red, green, blue). */
function meanRgb(image: Float32Array): Vec3 {
    let [red, green, blue] = [0, 0, 0];
    for (let pixel = 0; pixel < image.length / 4; pixel++) {
        red += image[pixel * 4]!;
        green += image[pixel * 4 + 1]!;
        blue += image[pixel * 4 + 2]!;
    }
    const count = image.length / 4;
    return [red / count, green / count, blue / count];
}

gpuTest("PathTracedGridVolume.colouredAlbedoChannels", async ({ device }) => {
    // GridVolume emission (mode Direct) is a scalar grid: its colour comes only from the source term (1 - albedo) Le,
    // while light scattered in the medium is tinted by the albedo itself. Both parts are checked per channel on the
    // wide slab, which fills the view; the emission grid covers the density's padding so Le is constant where sigma_t > 0.
    const emissionSize: Vec3 = [kSlabSize[0] + 2 * kPadding, kSlabSize[1] + 2 * kPadding, kSlabSize[2] + 2 * kPadding];
    const emissionTranslation: Vec3 = [0, 1, 2].map((c) => kSlabTranslation[c]! - kPadding * kVoxelSize) as Vec3;
    const emissionScale = 2;
    const density = buildGrid(kSlabSize, () => 1, kSlabTranslation);

    // 1. Emission only, no lights, albedo (0, 0.5, 1): red absorbs everything, so it is exactly Le (1 - T); blue
    //    scatters everything, so its source term and its radiance are zero; green gathers 0.5 Le (1 - T) on the camera
    //    segment plus up to the same again on the one continuation segment maxSurfaceBounces 0 allows.
    const emitting = await makeVolumeScene(device, {
        density,
        densityScale: kSlabDensityScale,
        albedo: [0, 0.5, 1],
        emission: { grid: buildGrid(emissionSize, () => 1, emissionTranslation), scale: emissionScale },
        camera: kSlabCamera,
    });
    const glow = meanRgb(await renderPathTracer(device, emitting, { maxSurfaceBounces: 0 }));
    const opticalDepth = kSlabDensityScale * kVoxelSize * kSlabSize[1];
    const rays = cameraRays(emitting, kImageSize);
    const absorbed = rays.reduce((sum, ray) => sum + emissionScale * (1 - Math.exp(-opticalDepth / Math.abs(ray.dir[1]))), 0) / rays.length;
    console.error(`# coloured emission: rgb ${glow.map((v) => v.toFixed(4)).join(" ")}; red expectation Le (1 - T) ${absorbed.toFixed(4)}`);
    expectEq(Math.abs(glow[0] - absorbed) < 2 * kTransmittanceTolerance * emissionScale, true, "red (albedo 0) glows Le (1 - T)");
    expectEq(glow[2] < 1e-3 * glow[0], true, "blue (albedo 1) does not glow: its source term (1 - albedo) sigma_t Le is zero");
    expectEq(glow[1] > 0.45 * absorbed && glow[1] < glow[0], true, "green (albedo 0.5) lies between half and all of red");
    emitting.destroy();

    // 2. No emission, a point light above the slab, albedo (0.2, 0.5, 1): single scattering (maxSurfaceBounces 0) makes
    //    every path's contribution albedo * (one scalar), so the image's channels stand in the albedo's ratios.
    const albedo: Vec3 = [0.2, 0.5, 1];
    const lit = await makeVolumeScene(device, {
        density,
        densityScale: kSlabDensityScale,
        albedo,
        pointLight: { position: [0.5, 3, 0], intensity: 10 },
        camera: kSlabCamera,
    });
    // Full-float sample buffers: LogLuv quantizes the chroma of such dim, saturated colours by a few percent.
    const scattered = meanRgb(await renderPathTracer(device, lit, { maxSurfaceBounces: 0, colorFormat: "RGBA32F" }));
    const ratios = [scattered[1] / scattered[0], scattered[2] / scattered[0]];
    console.error(
        `# coloured scattering: rgb ${scattered.map((v) => v.toFixed(4)).join(" ")}; g/r ${ratios[0]!.toFixed(4)}, b/r ${ratios[1]!.toFixed(4)}`,
    );
    expectEq(scattered[0] > 0, true, "the lit slab scatters light");
    expectEq(Math.abs(ratios[0]! / (albedo[1] / albedo[0]) - 1) < 1e-3, true, "green / red equals the albedo ratio");
    expectEq(Math.abs(ratios[1]! / (albedo[2] / albedo[0]) - 1) < 1e-3, true, "blue / red equals the albedo ratio");
    lit.destroy();
});

gpuTest("PathTracedGridVolume.singleScattering", async ({ device }) => {
    // A 0.8 m cube (16^3 voxels, sigma 1.5, albedo 1, isotropic) under a point light, seen from the side.
    const cells = 16;
    const half = (cells / 2) * kVoxelSize;
    const sigma = 1.5;
    const light: Vec3 = [0, 2, 0];
    const intensity = 10;
    const scene = await makeVolumeScene(device, {
        density: buildGrid([cells, cells, cells], () => 1, [-half, -half, -half]),
        densityScale: sigma,
        albedo: 1,
        anisotropy: 0,
        pointLight: { position: light, intensity },
        camera: { position: [0, 0, 3], target: [0, 0, 0], up: [0, 1, 0] },
    });
    // maxSurfaceBounces 0: one volume vertex per path (NEE there, the continuation is cut), i.e. single scattering.
    const image = await renderPathTracer(device, scene, { maxSurfaceBounces: 0 });

    /** Entry and exit distances of a ray through the cube, or null. */
    const slabs = (origin: number[], dir: number[]): [number, number] | null => {
        let near = 0;
        let far = Infinity;
        for (let c = 0; c < 3; c++) {
            const t0 = (-half - origin[c]!) / dir[c]!;
            const t1 = (half - origin[c]!) / dir[c]!;
            near = Math.max(near, Math.min(t0, t1));
            far = Math.min(far, Math.max(t0, t1));
        }
        return near < far ? [near, far] : null;
    };
    // Midpoint quadrature of the single-scattering integral of sigma T(camera) (1 / 4 pi) I / r^2 T(light) dt.
    const kSteps = 256;
    let expectedSum = 0;
    for (const ray of cameraRays(scene, kImageSize)) {
        const span = slabs(ray.origin, ray.dir);
        if (!span) continue;
        const dt = (span[1] - span[0]) / kSteps;
        for (let step = 0; step < kSteps; step++) {
            const t = span[0] + (step + 0.5) * dt;
            const x = [0, 1, 2].map((c) => ray.origin[c]! + t * ray.dir[c]!);
            const toLight = [0, 1, 2].map((c) => light[c]! - x[c]!);
            const distance = Math.hypot(...toLight);
            const lightSpan = slabs(
                x,
                toLight.map((v) => v / distance),
            )!;
            const inScattered = (intensity / (distance * distance)) * Math.exp(-sigma * lightSpan[1]);
            expectedSum += sigma * Math.exp(-sigma * (t - span[0])) * (1 / (4 * Math.PI)) * inScattered * dt;
        }
    }
    const measuredSum = meanRed(image, () => true).mean * kImageSize * kImageSize;
    console.error(`# single scattering: image sum ${measuredSum.toFixed(4)} vs quadrature ${expectedSum.toFixed(4)}`);
    expectEq(expectedSum > 0, true, "the cube is in view");
    expectEq(
        Math.abs(measuredSum - expectedSum) / expectedSum < 0.05,
        true,
        "volume NEE and the phase function give the single-scattered light",
    );
    scene.destroy();
});

gpuTest("PathTracedGridVolume.disabledLeavesVolumeInvisible", async ({ device }) => {
    const scene = await makeVolumeScene(device, {
        density: buildGrid(kSlabSize, () => 1, kSlabTranslation),
        densityScale: kSlabDensityScale,
        albedo: 0,
        backdrop: true,
        camera: kSlabCamera,
    });
    const image = await renderPathTracer(device, scene, { maxSurfaceBounces: 0, useGridVolumes: false });
    // Every pixel shows the bare backdrop: one value (radiance 1 after the LogLuv sample-buffer encoding) everywhere.
    const words = new Uint32Array(image.buffer, image.byteOffset, image.length);
    let differing = 0;
    for (let i = 0; i < words.length; i++) if (words[i] !== words[i % 4]) differing++;
    console.error(`# disabled: backdrop ${image[0]} on every pixel, ${differing} differing words`);
    expectEq(differing, 0, "with useGridVolumes = false every pixel shows the same backdrop value");
    expectEq(Math.abs(image[0]! - 1) < 0.01, true, "the value is the backdrop radiance: the volume is ignored, as before");
    scene.destroy();
});

/** A scattering, emitting cube under a point light: every code path (scatter, NEE, emission, multiple bounces). */
async function makeDeterminismScene(device: Device): Promise<Scene> {
    const cells = 16;
    const half = (cells / 2) * kVoxelSize;
    const radial = (i: number, j: number, k: number) => 1 - Math.hypot(i - cells / 2, j - cells / 2, k - cells / 2) / cells;
    return makeVolumeScene(device, {
        density: buildGrid([cells, cells, cells], radial, [-half, -half, -half]),
        densityScale: 3,
        albedo: 0.8,
        anisotropy: 0.4,
        emission: { grid: buildGrid([cells, cells, cells], radial, [-half, -half, -half]), scale: 0.5 },
        floor: true,
        pointLight: { position: [0.5, 2, 0.5], intensity: 10 },
        camera: { position: [0, 0.3, 3], target: [0, -0.2, 0], up: [0, 1, 0] },
    });
}

gpuTest("PathTracedGridVolume.coldVsConsecutive", async ({ device }) => {
    const scene = await makeDeterminismScene(device);
    const cold = await renderPathTracer(device, scene, { maxSurfaceBounces: 4 });
    const consecutive = await renderPathTracer(device, scene, { maxSurfaceBounces: 4 }, { frames: 3 });
    const cmp = new Uint32Array(cold.buffer);
    const other = new Uint32Array(consecutive.buffer);
    let differing = 0;
    for (let i = 0; i < cmp.length; i++) if (cmp[i] !== other[i]) differing++;
    let lit = 0;
    for (let i = 0; i < cold.length; i += 4) if (cold[i]! > 0) lit++;
    console.error(`# cold vs consecutive: ${differing} differing words, ${lit} lit px`);
    expectEq(lit > kImageSize * kImageSize * 0.3, true, "the scene renders");
    expectEq(differing, 0, "a fixed-seed frame is the same cold and after two earlier frames");
    scene.destroy();
});

gpuTest("PathTracedGridVolume.freshGraphRepeat", async ({ device }) => {
    const first = await makeDeterminismScene(device);
    const a = await renderPathTracer(device, first, { maxSurfaceBounces: 4 });
    first.destroy();
    const second = await makeDeterminismScene(device);
    const b = await renderPathTracer(device, second, { maxSurfaceBounces: 4 });
    second.destroy();
    expectEq(fnv1a(a), fnv1a(b), "fresh scenes and graphs repeat bit for bit");
});

gpuTest("PathTracedGridVolume.invalidPropertiesRejected", async ({ device }) => {
    let message = "";
    try {
        createPass(device, "PathTracer", { useGridVolumes: 1 });
    } catch (error) {
        message = String(error);
    }
    expectEq(message.includes("property 'useGridVolumes' must be true or false"), true, "a non-boolean property is rejected");

    const pass = createPass(device, "PathTracer", {}) as unknown as {
        useGridVolumes: unknown;
        getProperties(): { toJSON?: unknown; has(key: string): boolean };
    };
    expectEq(pass.getProperties().has("useGridVolumes"), false, "the default is not serialized (native configurations unchanged)");
    let setterMessage = "";
    try {
        pass.useGridVolumes = "no";
    } catch (error) {
        setterMessage = String(error);
    }
    expectEq(setterMessage.includes("useGridVolumes must be true or false"), true, "the setter rejects a non-boolean");
    expectEq(pass.useGridVolumes, true, "a rejected update leaves the property unchanged");
    pass.useGridVolumes = false;
    expectEq(pass.getProperties().has("useGridVolumes"), true, "the off switch is serialized");
});

// FNV-1a of the PathTracer colour of the volume-free stylize test scene (floor, two boxes, directional light, sky),
// 4 spp, 3 bounces, seed 1, with default Russian roulette on (A206 e38fdc68, A262 ruling (a): Cycles-first default
// useRussianRoulette=true, rrStartBounce=3, rrMaxSurvival=0.95) on A219 Tiny Uniform default (6a48b75d, LogLuvHDR).
// Measured c62578ae (16,384 lit pixels) on visuspool06 (NVIDIA RTX A6000, driver 620.70.10).
const kVolumeFreeSceneHash = "c62578ae";

gpuTest("PathTracedGridVolume.volumeFreeSceneUnchanged", async ({ device }) => {
    const scene = makeScene(device, [0.3, 0.4, 0.6]);
    const color = await renderPathTracer(device, scene, { samplesPerPixel: 4, maxSurfaceBounces: 3 }, { size: kHashImageSize });
    const hash = fnv1a(color);
    let lit = 0;
    for (let i = 0; i < color.length; i += 4) if (color[i]! > 0) lit++;
    console.error(`# volume-free PathTracer hash ${hash}, ${lit} lit pixels`);
    expectEq(lit > kHashImageSize * kHashImageSize * 0.9, true, "the scene renders");
    expectEq(hash, kVolumeFreeSceneHash, "a scene without grid volumes renders the same bits as before");
    scene.destroy();
});

gpuTest("PathTracedGridVolume.a355MultiVolumeHeightFogAndRTXDI", async ({ device }) => {
    await initScripting("/node_modules/pyodide");

    // 1. Multiple GridVolumes: two stacked absorbing slabs (slab 0 at y in [0, 0.4] tau0=0.6; slab 1 at y in [0.8, 1.2] tau1=0.8)
    //    in front of a unit emissive backdrop at y = -1 -> combined transmittance exp(-(0.6 + 0.8) / |dir.y|).
    const multiLines = [
        "v0 = GridVolume('slab0')",
        "v0.densityGrid = Grid.createBox(0.5, 0.5, 0.5, 0.05)",
        "v0.densityScale = 1.5",
        "v0.albedo = float3(0, 0, 0)",
        "sceneBuilder.addGridVolume(v0)",
        "v1 = GridVolume('slab1')",
        "v1.densityGrid = Grid.createBox(0.5, 0.5, 0.5, 0.05)",
        "v1.densityScale = 2.0",
        "v1.albedo = float3(0, 0, 0)",
        "sceneBuilder.addGridVolume(v1)",
        "bd = StandardMaterial('bd')",
        "bd.baseColor = float4(0, 0, 0, 1)",
        "bd.emissiveColor = float3(1, 1, 1)",
        "sceneBuilder.addMeshInstance(sceneBuilder.addNode('bd', Transform(translation=float3(0, -1, 0))), sceneBuilder.addTriangleMesh(TriangleMesh.createQuad(float2(20, 20)), bd))",
    ];
    const multiScene = await runSceneScript(device, multiLines.join("\n"), "");
    multiScene.gridVolumes[0]!.setGrid("density", new Grid(device, buildNanoVDBGrid(buildGrid(kSlabSize, () => 1, kSlabTranslation))));
    const slab1Trans: Vec3 = [kSlabTranslation[0], 0.8, kSlabTranslation[2]];
    multiScene.gridVolumes[1]!.setGrid("density", new Grid(device, buildNanoVDBGrid(buildGrid(kSlabSize, () => 1, slab1Trans))));
    multiScene.finalizeGridVolumes();
    multiScene.camera.setPosition(new float3(...kSlabCamera.position));
    multiScene.camera.setTarget(new float3(...kSlabCamera.target));
    multiScene.camera.setUpVector(new float3(...kSlabCamera.up));
    multiScene.camera.setAspectRatio(1);
    multiScene.camera.setFocalLength(kFocalLengthMm);

    const multiImg = await renderPathTracer(device, multiScene, { maxSurfaceBounces: 0, emissiveSampler: "Uniform" });
    const totalTau = (1.5 + 2.0) * kVoxelSize * kSlabSize[1]; // 3.5 * 0.4 = 1.4
    const multiRays = cameraRays(multiScene, kImageSize);
    const expectedMulti = multiRays.reduce((acc, r) => acc + Math.exp(-totalTau / Math.abs(r.dir[1])), 0) / multiRays.length;
    const measuredMulti = meanRed(multiImg, () => true).mean;
    console.error(`# A355 multi-GridVolume: mean ${measuredMulti.toFixed(4)} vs exp(-1.4/cos) ${expectedMulti.toFixed(4)}`);
    expectEq(Math.abs(measuredMulti - expectedMulti) < 0.015, true, `two-slab transmittance ${measuredMulti} vs ${expectedMulti}`);

    // GridVolume + RTXDI must fail closed explicitly before pipeline creation (not hit 19 storage buffers).
    let rtxdiGvErr = "";
    try {
        await renderPathTracer(device, multiScene, { maxSurfaceBounces: 0, useRTXDI: true, emissiveSampler: "Uniform" });
    } catch (e) { rtxdiGvErr = String(e); }
    expectEq(rtxdiGvErr.includes("useRTXDI") && rtxdiGvErr.includes("GridVolumes"), true, `GridVolume+RTXDI refused explicitly before pipeline creation (got: ${rtxdiGvErr})`);
    multiScene.destroy();

    // 2. Analytical exponential height fog (shared params with FroxelFog): camera at y=4 looking straight down at
    //    emissive backdrop at y=-1 (L = 5 / |dir.y|). With fogDensity=0.4, fogHeightFalloff=0.5, fogHeightBase=-1,
    //    albedo=0, exact optical depth along ray y(t) = 4 + t*dy from y=4 to y=-1 is (0.4 / (0.5 * |dy|)) * (1 - exp(-2.5)).
    const fogLines = [
        "bd = StandardMaterial('bd')",
        "bd.baseColor = float4(0, 0, 0, 1)",
        "bd.emissiveColor = float3(1, 1, 1)",
        "sceneBuilder.addMeshInstance(sceneBuilder.addNode('bd', Transform(translation=float3(0, -1, 0))), sceneBuilder.addTriangleMesh(TriangleMesh.createQuad(float2(20, 20)), bd))",
        "light = PointLight('key')",
        "light.position = float3(0, 3, 0)",
        "light.intensity = float3(1, 1, 1)",
        "sceneBuilder.addLight(light)",
    ];
    const fogScene = await runSceneScript(device, fogLines.join("\n"), "");
    fogScene.camera.setPosition(new float3(...kSlabCamera.position));
    fogScene.camera.setTarget(new float3(...kSlabCamera.target));
    fogScene.camera.setUpVector(new float3(...kSlabCamera.up));
    fogScene.camera.setAspectRatio(1);
    fogScene.camera.setFocalLength(kFocalLengthMm);

    const fogProps = {
        maxSurfaceBounces: 0,
        emissiveSampler: "Uniform",
        fogDensity: 0.4,
        fogHeightFalloff: 0.5,
        fogHeightBase: -1,
        fogUpAxis: [0, 1, 0],
        fogAlbedo: [0, 0, 0],
        fogAnisotropy: 0.3,
        fogMaxDistance: 100,
    };
    const fogImg = await renderPathTracer(device, fogScene, fogProps);
    const fogRays = cameraRays(fogScene, kImageSize);
    const expectedFog = fogRays.reduce((acc, r) => {
        const tau = (0.4 / (0.5 * Math.abs(r.dir[1]))) * (1 - Math.exp(-0.5 * 5));
        return acc + Math.exp(-tau);
    }, 0) / fogRays.length;
    const measuredFog = meanRed(fogImg, () => true).mean;
    console.error(`# A355 exponential height fog: mean ${measuredFog.toFixed(4)} vs analytical ${expectedFog.toFixed(4)}`);
    expectEq(Math.abs(measuredFog - expectedFog) < 0.015, true, `exponential height fog transmittance ${measuredFog} vs ${expectedFog}`);

    // 3. RTXDI with media (height fog): useRTXDI=true must compile within 16 storage buffers and match analytical transmittance.
    const rtxdiFogImg = await renderPathTracer(device, fogScene, { ...fogProps, useRTXDI: true });
    const measuredRtxdiFog = meanRed(rtxdiFogImg, () => true).mean;
    console.error(`# A355 RTXDI + height fog: mean ${measuredRtxdiFog.toFixed(4)} vs analytical ${expectedFog.toFixed(4)}`);
    expectEq(Math.abs(measuredRtxdiFog - expectedFog) < 0.02, true, `RTXDI + height fog transmittance ${measuredRtxdiFog} vs ${expectedFog}`);
    fogScene.destroy();
});
