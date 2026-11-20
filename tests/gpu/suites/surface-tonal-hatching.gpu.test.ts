/**
 * SurfaceTonalHatching (D04): surface-attached tonal hatching on synthetic scenes, checked against the CPU reference
 * (TonalArtMap.ts) and against the claim that strokes live on the surface:
 *  - on a tube lit from above, ink grows with darkness: per tone level the mean ink matches the CPU mirror of every
 *    pixel and the level's reference coverage, and a darker exposure never inks less at any pixel;
 *  - a quad turned by 90 degrees in its plane and shifted by whole pixels shows the same ink at the same UV, while the
 *    ink at a fixed screen pixel changes (the strokes moved with the surface, they did not stay on the screen);
 *  - on a skinned tube that bends while the camera orbits, the UV-space ink maps of the two frames agree, unlike the
 *    map a screen-fixed pattern would give;
 *  - on the bent skinned tube, strokes keep their direction across triangle edges, where the per-triangle tangent jumps;
 *  - strength 0 is the identity and background or UV-less surfaces pass through bit for bit;
 *  - the seed changes the irregularity and repeats bit for bit, fresh graphs repeat, invalid updates are atomic.
 */

import {
    EnvMap,
    LightType,
    Properties,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    float4x4,
    quatf,
    type Device,
} from "@web-falcor/falcor";
import type { AnimationChannel, SceneNode, SkinDesc } from "../../../packages/falcor/src/Scene/Animation/SceneAnimation.js";
import {
    HatchingToneCurve,
    hatchingDarkness,
    hatchingInk,
    kDefaultSurfaceTonalHatching,
    selectUvDifference,
    tamLevelCoverage,
    type HatchingUv,
    type SurfaceTonalHatching,
    type SurfaceTonalHatchingSettings,
} from "@web-falcor/render-passes";
import { expectEq, gpuTest, saveArtifact } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";

type Point2 = [number, number];
type Point3 = [number, number, number];

const kSize = 256;
const kFovYDegrees = 45;
const kFrameHeightMm = 24;
const kRadiansPerDegree = Math.PI / 180;

/** A tube along x: u runs along it, v around it (seam on top, at normal +y). */
interface TubeShape {
    readonly rings: number;
    readonly segments: number;
    readonly radius: number;
    readonly halfLength: number;
}

// Large enough to cover a good part of the frame; fine enough that a pixel covers at most one triangle edge.
const kTube: TubeShape = { rings: 48, segments: 64, radius: 0.5, halfLength: 1.2 };
// Skinning as in the H06 suite: the upper bone takes over between x = -0.3 and x = +0.3; at t = 1 the root has moved
// by kRootTranslation and the elbow is bent by kBendDegrees about z.
const kBlendStart = -0.3;
const kBlendEnd = 0.3;
const kRootTranslation: Point3 = [0.3, 0.2, 0];
const kBendDegrees = 60;

const kCameraTarget: Point3 = [0, 0.4, 0];
const kCameraDistance = 4.5;

interface Vertex {
    position: float3;
    normal: float3;
    tangent: float4;
    texCrd: float2;
}

interface MeshDesc {
    vertices: Vertex[];
    indices: Uint32Array;
    materialID: number;
    skin?: SkinDesc;
    transform?: float4x4;
}

function vertex(position: Point3, normal: Point3, texCoord: Point2): Vertex {
    return {
        position: new float3(...position),
        normal: new float3(...normal),
        tangent: new float4(0, 0, 0, 0),
        texCrd: new float2(...texCoord),
    };
}

function tubeVertexIndex(shape: TubeShape, ring: number, segment: number): number {
    return ring * (shape.segments + 1) + segment;
}

/** The tube mesh, optionally skinned to the two-bone rig (node 0 root, node 1 elbow). */
function makeTubeMesh(shape: TubeShape, skinned: boolean): MeshDesc {
    const vertices: Vertex[] = [];
    for (let ring = 0; ring <= shape.rings; ring++) {
        for (let segment = 0; segment <= shape.segments; segment++) {
            const x = -shape.halfLength + (2 * shape.halfLength * ring) / shape.rings;
            const phi = (2 * Math.PI * segment) / shape.segments;
            const normal: Point3 = [0, Math.cos(phi), Math.sin(phi)];
            vertices.push(
                vertex([x, shape.radius * normal[1], shape.radius * normal[2]], normal, [ring / shape.rings, segment / shape.segments]),
            );
        }
    }
    const indices: number[] = [];
    for (let ring = 0; ring < shape.rings; ring++) {
        for (let segment = 0; segment < shape.segments; segment++) {
            const a = tubeVertexIndex(shape, ring, segment);
            const b = tubeVertexIndex(shape, ring + 1, segment);
            const c = tubeVertexIndex(shape, ring + 1, segment + 1);
            const d = tubeVertexIndex(shape, ring, segment + 1);
            indices.push(a, d, c, a, c, b);
        }
    }
    const mesh: MeshDesc = { vertices, indices: new Uint32Array(indices), materialID: 0 };
    if (!skinned) return mesh;
    const boneIDs = new Uint32Array(vertices.length * 4);
    const weights = new Float32Array(vertices.length * 4);
    vertices.forEach((entry, index) => {
        const blend = Math.min(Math.max((entry.position.x - kBlendStart) / (kBlendEnd - kBlendStart), 0), 1);
        const upper = blend * blend * (3 - 2 * blend);
        boneIDs[index * 4 + 1] = 1;
        weights[index * 4] = 1 - upper;
        weights[index * 4 + 1] = upper;
    });
    mesh.skin = { boneNodeIDs: [0, 1], inverseBind: [float4x4.identity(), float4x4.identity()], boneIDs, weights };
    return mesh;
}

/**
 * Triangle of the tube under a texture coordinate: quad (ring, segment) and which of its two triangles, (a, d, c)
 * where fv >= fu and (a, c, b) where fu > fv. Pixels with different ids lie on different triangles.
 */
function tubeTriangleId(shape: TubeShape, uv: HatchingUv): number {
    const ringCoordinate = uv[0] * shape.rings;
    const segmentCoordinate = uv[1] * shape.segments;
    const ring = Math.min(Math.floor(ringCoordinate), shape.rings - 1);
    const segment = Math.min(Math.floor(segmentCoordinate), shape.segments - 1);
    const second = ringCoordinate - ring > segmentCoordinate - segment;
    return 2 * (ring * shape.segments + segment) + (second ? 1 : 0);
}

function rigNodesAndChannels(): { nodes: SceneNode[]; channels: AnimationChannel[] } {
    const identity = () => ({ t: new float3(0, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) });
    const nodes: SceneNode[] = [
        { parent: -1, ...identity() },
        { parent: 0, ...identity() },
    ];
    const half = 0.5 * kBendDegrees * kRadiansPerDegree;
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            interp: "LINEAR",
            times: new Float32Array([0, 1, 2]),
            values: new Float32Array([0, 0, 0, ...kRootTranslation, ...kRootTranslation]),
        },
        {
            nodeID: 1,
            path: "rotation",
            interp: "LINEAR",
            times: new Float32Array([0, 1, 2]),
            values: new Float32Array([0, 0, 0, 1, 0, 0, Math.sin(half), Math.cos(half), 0, 0, Math.sin(half), Math.cos(half)]),
        },
    ];
    return { nodes, channels };
}

/** A grey material without metal; `albedo` is also what GBufferRaster writes to diffuseOpacity. */
function greyMaterial(albedo: number) {
    return { name: "Surface", basic: { baseColor: new float4(albedo, albedo, albedo, 1), specular: new float4(0, 1, 0, 0) } };
}

/** Camera looking at kCameraTarget from kCameraDistance, orbited by `orbitDegrees` about the vertical axis. */
function placeCamera(scene: Scene, orbitDegrees = 0, target: Point3 = kCameraTarget, distance = kCameraDistance): void {
    const orbit = orbitDegrees * kRadiansPerDegree;
    scene.camera.setPosition(new float3(target[0] + distance * Math.sin(orbit), target[1], target[2] + distance * Math.cos(orbit)));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(kFrameHeightMm);
    scene.camera.setFocalLength((0.5 * kFrameHeightMm) / Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree));
}

/** Where the hatching pass takes its colour from. */
enum ColorSource {
    /** DeferredLighting colour: a lit gradient. */
    Lit,
    /** GBufferRaster diffuseOpacity: the constant albedo, so the tone does not change with pose or view. */
    Albedo,
}

let graphCount = 0;

/**
 * GBufferRaster "G" -> (DeferredLighting "L") -> SurfaceTonalHatching "H" (+ "H2" with `secondProperties`). Marks
 * the colour source as "color", and H.dst, H.inkMask, G.texC, G.posW.
 */
function buildGraph(
    device: Device,
    scene: Scene,
    source: ColorSource,
    properties: Record<string, unknown>,
    options: { secondProperties?: Record<string, unknown>; envBackground?: boolean; anchors?: boolean } = {},
): { graph: RenderGraph; color: string } {
    const graph = new RenderGraph(device, `SurfaceTonalHatchingTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    let color = "G.diffuseOpacity";
    if (source === ColorSource.Lit) {
        const lighting = { brdf: "LambertGGX", shadowMode: "None", envLighting: false, envBackground: options.envBackground === true };
        graph.addPass(createPass(device, "DeferredLighting", lighting), "L");
        graph.addEdge("G.vbuffer", "L.vbuffer");
        graph.addEdge("G.viewW", "L.viewW");
        color = "L.color";
    }
    const hatchingPasses: [string, Record<string, unknown>][] = [["H", properties]];
    if (options.secondProperties) hatchingPasses.push(["H2", options.secondProperties]);
    for (const [name, passProperties] of hatchingPasses) {
        graph.addPass(createPass(device, "SurfaceTonalHatching", passProperties), name);
        graph.addEdge(color, `${name}.color`);
        graph.addEdge("G.vbuffer", `${name}.vbuffer`);
        graph.markOutput(`${name}.dst`);
        graph.markOutput(`${name}.inkMask`);
    }
    if (options.anchors) {
        graph.addPass(createPass(device, "SkinnedSurfaceAnchors", { anchors: [] }), "A");
        graph.addEdge("G.vbuffer", "A.vbuffer");
        graph.markOutput("A.surfaceTangent");
    }
    for (const output of [color, "G.texC", "G.posW"]) graph.markOutput(output);
    graph.setScene(scene);
    return { graph, color };
}

async function readTexture(device: Device, graph: RenderGraph, name: string): Promise<Float32Array> {
    const raw = await device.renderContext.readTextureSubresource(graph.getOutput(name)!);
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

/** The readbacks every test uses: colour, hatched output, ink mask, texture coordinates and coverage. */
interface HatchingFrame {
    readonly color: Float32Array;
    readonly dst: Float32Array;
    readonly inkMask: Float32Array;
    readonly texC: Float32Array;
    readonly posW: Float32Array;
}

async function readFrame(device: Device, graph: RenderGraph, color: string, pass = "H"): Promise<HatchingFrame> {
    return {
        color: await readTexture(device, graph, color),
        dst: await readTexture(device, graph, `${pass}.dst`),
        inkMask: await readTexture(device, graph, `${pass}.inkMask`),
        texC: await readTexture(device, graph, "G.texC"),
        posW: await readTexture(device, graph, "G.posW"),
    };
}

function isCovered(frame: HatchingFrame, x: number, y: number): boolean {
    if (x < 0 || y < 0 || x >= kSize || y >= kSize) return false;
    return frame.posW[(y * kSize + x) * 4 + 3] !== 0;
}

function texCoordAt(frame: HatchingFrame, x: number, y: number): HatchingUv {
    const index = (y * kSize + x) * 2;
    return [frame.texC[index]!, frame.texC[index + 1]!];
}

function isHatched(frame: HatchingFrame, pixel: number): boolean {
    return frame.inkMask[pixel * 4 + 3] === 1;
}

/**
 * The CPU mirror of one pixel on a single-instance scene: the footprint from G.texC of the covered neighbours
 * (selectUvDifference, as the shader), the darkness from the colour readback, then hatchingInk(). Null where the
 * shader passes through (background, or no covered neighbour).
 */
function mirrorPixel(
    frame: HatchingFrame,
    x: number,
    y: number,
    settings: SurfaceTonalHatchingSettings,
): { ink: number; darkness: number } | null {
    if (!isCovered(frame, x, y)) return null;
    const center = texCoordAt(frame, x, y);
    const neighbor = (dx: number, dy: number): HatchingUv | null =>
        isCovered(frame, x + dx, y + dy) ? texCoordAt(frame, x + dx, y + dy) : null;
    const alongX = selectUvDifference(center, neighbor(1, 0), neighbor(-1, 0));
    const alongY = selectUvDifference(center, neighbor(0, 1), neighbor(0, -1));
    if (!alongX && !alongY) return null;
    const pixel = y * kSize + x;
    const color: Point3 = [frame.color[pixel * 4]!, frame.color[pixel * 4 + 1]!, frame.color[pixel * 4 + 2]!];
    const darkness = hatchingDarkness(color, settings);
    const footprint = { dx: alongX ?? ([0, 0] as HatchingUv), dy: alongY ?? ([0, 0] as HatchingUv) };
    return { ink: hatchingInk(center, footprint, darkness, settings).ink, darkness };
}

function settingsOf(graph: RenderGraph, pass = "H"): SurfaceTonalHatchingSettings {
    return (graph.getPass(pass) as SurfaceTonalHatching).settings;
}

/** Saves the hatched output as an sRGB PNG artifact. */
async function saveHatchingArtifact(name: string, dst: Float32Array): Promise<void> {
    const pixels = new Uint8ClampedArray(kSize * kSize * 4);
    for (let index = 0; index < kSize * kSize * 4; index++) {
        const linear = Math.min(Math.max(dst[index]!, 0), 1);
        const encoded = index % 4 === 3 ? 1 : linear <= 0.0031308 ? 12.92 * linear : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
        pixels[index] = Math.round(encoded * 255);
    }
    await saveArtifact(`surface-tonal-hatching-${name}`, pixels, kSize, kSize, false);
}

function makeStaticTubeScene(device: Device, material = greyMaterial(0.8)): Scene {
    // Light from the front and above: N.L is about 1 on the upper front and falls to 0 below the front, so the lit
    // colour (albedo 0.8 x 4 / pi x N.L, up to about 1) sweeps every tone level across the visible half.
    const light = { type: LightType.Directional, dirW: new float3(0, -0.5, -1), intensity: new float3(4, 4, 4) };
    const scene = new Scene(device, [makeTubeMesh(kTube, false)], [material], [light]);
    placeCamera(scene);
    return scene;
}

function makeSkinnedTubeScene(device: Device, albedo: number, orbitDegrees = 0): Scene {
    const { nodes, channels } = rigNodesAndChannels();
    const light = { type: LightType.Directional, dirW: new float3(0, -1, -0.25), intensity: new float3(3, 3, 3) };
    const scene = new Scene(device, [makeTubeMesh(kTube, true)], [greyMaterial(albedo)], [light], undefined, [], nodes, channels);
    placeCamera(scene, orbitDegrees);
    return scene;
}

gpuTest("SurfaceTonalHatching.coverageFollowsToneOnLitTube", async ({ device }) => {
    const scene = makeStaticTubeScene(device);
    // A linear tone curve spreads the lit gradient evenly over the levels.
    const properties = { irregularity: 0.5, seed: 3, paperMix: 0.25, toneCurve: "Linear" };
    const { graph, color } = buildGraph(device, scene, ColorSource.Lit, properties, { secondProperties: { ...properties, exposure: -1 } });
    graph.execute(device.renderContext);
    const frame = await readFrame(device, graph, color);
    const darker = await readFrame(device, graph, color, "H2");
    const settings = settingsOf(graph);
    await saveHatchingArtifact("lit-tube", frame.dst);

    const levelCount = settings.levelCount;
    // Pixels within 0.15 of a level (in level units) are counted for that level.
    const kLevelBand = 0.15;
    const bands = Array.from({ length: levelCount }, () => ({ pixels: 0, gpu: 0, cpu: 0 }));
    let hatched = 0;
    let setMismatch = 0;
    let worstDarkness = 0;
    let inkDifferenceSum = 0;
    let inkOutliers = 0;
    let worstCompose = 0;
    let darkerViolations = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const pixel = y * kSize + x;
            const expected = mirrorPixel(frame, x, y, settings);
            if ((expected !== null) !== isHatched(frame, pixel)) setMismatch++;
            if (!expected || !isHatched(frame, pixel)) continue;
            hatched++;
            const gpuInk = frame.inkMask[pixel * 4]!;
            const gpuDarkness = frame.inkMask[pixel * 4 + 1]!;
            worstDarkness = Math.max(worstDarkness, Math.abs(gpuDarkness - expected.darkness));
            inkDifferenceSum += Math.abs(gpuInk - expected.ink);
            if (Math.abs(gpuInk - expected.ink) > 0.05) inkOutliers++;
            const scaled = gpuDarkness * (levelCount - 1);
            const level = Math.round(scaled);
            if (Math.abs(scaled - level) < kLevelBand) {
                bands[level]!.pixels++;
                bands[level]!.gpu += gpuInk;
                bands[level]!.cpu += expected.ink;
            }
            // dst = lerp(color, lerp(lerp(color, paper, paperMix), ink colour, ink), strength) with the GPU's ink.
            for (let channel = 0; channel < 3; channel++) {
                const lit = frame.color[pixel * 4 + channel]!;
                const base = lit + (settings.paperColor[channel]! - lit) * settings.paperMix;
                const hatchedColor = base + (settings.inkColor[channel]! - base) * gpuInk;
                worstCompose = Math.max(worstCompose, Math.abs(frame.dst[pixel * 4 + channel]! - hatchedColor));
            }
            if (darker.inkMask[pixel * 4]! < gpuInk - 1e-6) darkerViolations++;
        }
    }
    log(
        `${hatched} hatched px; darkness <= ${worstDarkness.toExponential(2)} from CPU; |ink - CPU mirror| mean ${(inkDifferenceSum / hatched).toExponential(2)}, > 0.05 on ${inkOutliers} px; compose <= ${worstCompose.toExponential(2)}`,
    );
    expectEq(hatched > 8000, true, "the tube covers the frame");
    expectEq(setMismatch, 0, "the hatched pixels are exactly the covered pixels with a covered neighbour");
    expectEq(worstDarkness < 1e-4, true, `darkness matches the CPU tone curve (${worstDarkness})`);
    expectEq(inkDifferenceSum / hatched < 2e-3 && inkOutliers / hatched < 0.005, true, "per-pixel ink matches the CPU mirror");
    expectEq(worstCompose < 1e-5, true, `dst composes ink and paper as documented (${worstCompose})`);
    expectEq(darkerViolations, 0, "exposure -1 (darker) never inks less at any pixel: the levels are nested");

    let previous = -1;
    let comparedLevels = 0;
    for (let level = 0; level < levelCount; level++) {
        const band = bands[level]!;
        const reference = tamLevelCoverage(level, settings, 192);
        if (band.pixels < 150) {
            log(`level ${level}: ${band.pixels} px (too few to compare), reference coverage ${reference.toFixed(4)}`);
            continue;
        }
        const gpu = band.gpu / band.pixels;
        const cpu = band.cpu / band.pixels;
        log(
            `level ${level}: ${band.pixels} px, GPU ink ${gpu.toFixed(4)}, CPU mirror ${cpu.toFixed(4)}, reference coverage ${reference.toFixed(4)}`,
        );
        expectEq(Math.abs(gpu - cpu) < 0.01, true, `level ${level}: GPU coverage matches the CPU mirror`);
        // The tube's footprint is not on an integer octave and foreshortened towards the silhouette: within 20 %.
        expectEq(Math.abs(gpu - reference) <= 0.2 * reference + 0.01, true, `level ${level}: coverage is the level's reference coverage`);
        expectEq(gpu > previous, true, `level ${level}: coverage increases with darkness`);
        previous = gpu;
        comparedLevels++;
    }
    expectEq(comparedLevels >= levelCount - 1, true, `the lit gradient shows at least ${levelCount - 1} of ${levelCount} levels`);
});

/** Translation by whole pixels at the quad's depth, for a camera at distance `distance` looking straight at it. */
function pixelSizeAtDistance(distance: number): number {
    return (2 * distance * Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree)) / kSize;
}

/** A 2 x 2 quad in the z = 0 plane with UV [0, 1]^2, turned by `turnDegrees` about z and moved by `offset`. */
function makePlacedQuad(turnDegrees: number, offset: Point2): MeshDesc {
    const corners: Point3[] = [
        [-1, -1, 0],
        [1, -1, 0],
        [1, 1, 0],
        [-1, 1, 0],
    ];
    const uvs: Point2[] = [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
    ];
    const turn = turnDegrees * kRadiansPerDegree;
    const transform = float4x4.identity();
    transform.set(0, 0, Math.cos(turn));
    transform.set(0, 1, -Math.sin(turn));
    transform.set(1, 0, Math.sin(turn));
    transform.set(1, 1, Math.cos(turn));
    transform.set(0, 3, offset[0]);
    transform.set(1, 3, offset[1]);
    return {
        vertices: corners.map((corner, index) => vertex(corner, [0, 0, 1], uvs[index]!)),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
        transform,
    };
}

/** Index of hatched pixels by texture coordinate (quantised), to find the pixel of another frame showing the same UV. */
function indexByTexCoord(frame: HatchingFrame): Map<string, number[]> {
    const index = new Map<string, number[]>();
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isHatched(frame, pixel)) continue;
        const key = `${Math.round(frame.texC[pixel * 2]! * 1e4)},${Math.round(frame.texC[pixel * 2 + 1]! * 1e4)}`;
        const list = index.get(key) ?? [];
        list.push(pixel);
        index.set(key, list);
    }
    return index;
}

/** The pixel of `frame` whose texture coordinate is within `tolerance` of `uv`, or -1. */
function findPixelAtTexCoord(frame: HatchingFrame, index: Map<string, number[]>, uv: HatchingUv, tolerance: number): number {
    const u = Math.round(uv[0] * 1e4);
    const v = Math.round(uv[1] * 1e4);
    for (let du = -1; du <= 1; du++) {
        for (let dv = -1; dv <= 1; dv++) {
            for (const pixel of index.get(`${u + du},${v + dv}`) ?? []) {
                const distance = Math.hypot(frame.texC[pixel * 2]! - uv[0], frame.texC[pixel * 2 + 1]! - uv[1]);
                if (distance <= tolerance) return pixel;
            }
        }
    }
    return -1;
}

gpuTest("SurfaceTonalHatching.strokesMoveWithRigidSurface", async ({ device }) => {
    // The camera looks straight at the quad from z = 4 along the axis through the frame centre (a pixel corner), so a
    // 90-degree turn about that axis and a shift by whole pixels map pixel centres onto pixel centres.
    const distance = 4;
    const pixelSize = pixelSizeAtDistance(distance);
    const poses: { turn: number; offset: Point2 }[] = [
        { turn: 0, offset: [0, 0] },
        { turn: 90, offset: [17 * pixelSize, -9 * pixelSize] },
    ];
    const properties = { strokeSpacing: 7, lineWidth: 2, irregularity: 0.6, seed: 11, toneCurve: "Srgb" };
    const frames: HatchingFrame[] = [];
    for (const pose of poses) {
        const scene = new Scene(device, [makePlacedQuad(pose.turn, pose.offset)], [greyMaterial(0.12)], []);
        placeCamera(scene, 0, [0, 0, 0], distance);
        const { graph, color } = buildGraph(device, scene, ColorSource.Albedo, properties);
        graph.execute(device.renderContext);
        frames.push(await readFrame(device, graph, color));
    }
    const [first, second] = [frames[0]!, frames[1]!];
    await saveHatchingArtifact("quad-pose-a", first.dst);
    await saveHatchingArtifact("quad-pose-b", second.dst);

    const firstIndex = indexByTexCoord(first);
    let matched = 0;
    let inked = 0;
    let worstSameUv = 0;
    let screenFixedSum = 0;
    let screenFixedPixels = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isHatched(second, pixel)) continue;
        const ink = second.inkMask[pixel * 4]!;
        // A pattern fixed on the screen would show the first frame's ink at this pixel.
        if (isHatched(first, pixel)) {
            screenFixedSum += Math.abs(first.inkMask[pixel * 4]! - ink);
            screenFixedPixels++;
        }
        const uv: HatchingUv = [second.texC[pixel * 2]!, second.texC[pixel * 2 + 1]!];
        const source = findPixelAtTexCoord(first, firstIndex, uv, 1e-5);
        if (source < 0) continue;
        matched++;
        if (ink > 0.5) inked++;
        worstSameUv = Math.max(worstSameUv, Math.abs(first.inkMask[source * 4]! - ink));
    }
    const screenFixed = screenFixedSum / screenFixedPixels;
    log(
        `${matched} px show the same UV in both poses (${inked} inked): |ink difference| <= ${worstSameUv.toExponential(2)}; ` +
            `at the same screen pixel the ink differs by ${screenFixed.toFixed(4)} on average`,
    );
    expectEq(matched > 15000 && inked > 2000, true, "most of the quad is visible in both poses, with strokes");
    expectEq(worstSameUv < 1e-3, true, `the same UV carries the same ink after the move (${worstSameUv})`);
    expectEq(screenFixed > 0.05, true, "a screen-fixed pattern would not match (the check is sensitive)");
});

/** Mean ink per UV bin (u and v in [0, 1), `bins` per axis); NaN where no pixel landed. */
function uvInkMap(frame: HatchingFrame, bins: number, ink: (pixel: number) => number | null): Float64Array {
    const sums = new Float64Array(bins * bins);
    const counts = new Float64Array(bins * bins);
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isHatched(frame, pixel)) continue;
        const value = ink(pixel);
        if (value === null) continue;
        const u = Math.min(Math.floor(frame.texC[pixel * 2]! * bins), bins - 1);
        const v = Math.min(Math.floor(frame.texC[pixel * 2 + 1]! * bins), bins - 1);
        sums[v * bins + u]! += value;
        counts[v * bins + u]! += 1;
    }
    return sums.map((sum, bin) => (counts[bin]! > 0 ? sum / counts[bin]! : Number.NaN));
}

/** Pearson correlation and mean absolute difference of two maps over the bins both filled (and `select` accepts). */
function compareMaps(
    a: Float64Array,
    b: Float64Array,
    select: (bin: number) => boolean = () => true,
): { correlation: number; meanDifference: number; bins: number } {
    const pairs: [number, number][] = [];
    a.forEach((value, bin) => {
        if (!Number.isNaN(value) && !Number.isNaN(b[bin]!) && select(bin)) pairs.push([value, b[bin]!]);
    });
    const mean = (values: number[]) => values.reduce((total, value) => total + value, 0) / values.length;
    const meanA = mean(pairs.map((pair) => pair[0]));
    const meanB = mean(pairs.map((pair) => pair[1]));
    let covariance = 0;
    let varianceA = 0;
    let varianceB = 0;
    let difference = 0;
    for (const [valueA, valueB] of pairs) {
        covariance += (valueA - meanA) * (valueB - meanB);
        varianceA += (valueA - meanA) ** 2;
        varianceB += (valueB - meanB) ** 2;
        difference += Math.abs(valueA - valueB);
    }
    return { correlation: covariance / Math.sqrt(varianceA * varianceB), meanDifference: difference / pairs.length, bins: pairs.length };
}

gpuTest("SurfaceTonalHatching.strokesStayOnSkinnedTubeUnderOrbit", async ({ device }) => {
    // Constant albedo as colour: the tone does not change with the pose, so any change of the UV pattern would be swimming.
    const properties = { strokeSpacing: 8, lineWidth: 3, irregularity: 0.5, seed: 5, toneCurve: "Linear" };
    const captures: { time: number; orbit: number }[] = [
        { time: 0, orbit: 0 },
        { time: 1, orbit: 20 },
    ];
    const frames: HatchingFrame[] = [];
    for (const capture of captures) {
        const scene = makeSkinnedTubeScene(device, 0.35, capture.orbit);
        const { graph, color } = buildGraph(device, scene, ColorSource.Albedo, properties);
        scene.animate(capture.time);
        graph.execute(device.renderContext);
        frames.push(await readFrame(device, graph, color));
    }
    const [rest, posed] = [frames[0]!, frames[1]!];
    await saveHatchingArtifact("skinned-rest", rest.dst);
    await saveHatchingArtifact("skinned-bent-orbit", posed.dst);

    const kBins = 128;
    const restMap = uvInkMap(rest, kBins, (pixel) => rest.inkMask[pixel * 4]!);
    const posedMap = uvInkMap(posed, kBins, (pixel) => posed.inkMask[pixel * 4]!);
    // A screen-fixed pattern: the rest frame's ink at the same screen pixel, seen at the posed frame's UV.
    const screenFixedMap = uvInkMap(posed, kBins, (pixel) => (isHatched(rest, pixel) ? rest.inkMask[pixel * 4]! : null));
    const ours = compareMaps(restMap, posedMap);
    const screenFixed = compareMaps(restMap, screenFixedMap);
    // u < 0.375 is x < -0.3: the part moved only by the root translation and the orbit.
    const unbent = compareMaps(restMap, posedMap, (bin) => (bin % kBins) / kBins < 0.375);
    const bent = compareMaps(restMap, posedMap, (bin) => (bin % kBins) / kBins >= 0.625);
    log(
        `UV ink maps (${ours.bins} bins): correlation ${ours.correlation.toFixed(4)}, mean |difference| ${ours.meanDifference.toFixed(4)}; ` +
            `unbent part ${unbent.correlation.toFixed(4)} (${unbent.bins} bins), bent part ${bent.correlation.toFixed(4)} (${bent.bins} bins); ` +
            `screen-fixed pattern ${screenFixed.correlation.toFixed(4)}, mean |difference| ${screenFixed.meanDifference.toFixed(4)} (${screenFixed.bins} bins)`,
    );
    expectEq(ours.bins > 3000 && bent.bins > 500, true, "both frames show a large common part of the tube, including the bent half");
    expectEq(ours.correlation > 0.8 && bent.correlation > 0.7, true, "the UV-space pattern is the same after skinning and orbit");
    expectEq(screenFixed.correlation < 0.3, true, "a screen-fixed pattern decorrelates (the check is sensitive)");
});

/** Line orientation in [0, pi) of a 2D direction. */
function lineAngle(x: number, y: number): number {
    const angle = Math.atan2(y, x);
    return angle < 0 ? angle + Math.PI : angle >= Math.PI ? angle - Math.PI : angle;
}

function lineAngleDifference(a: number, b: number): number {
    const difference = Math.abs(a - b) % Math.PI;
    return Math.min(difference, Math.PI - difference);
}

function percentile(values: number[], share: number): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))] ?? Number.NaN;
}

gpuTest("SurfaceTonalHatching.strokesContinuousAcrossSkinnedTriangles", async ({ device }) => {
    // One full family of regular primary rows (two levels: paper and all rows; black albedo is darkness 1).
    const properties = { levelCount: 2, strokeSpacing: 6, lineWidth: 2, irregularity: 0, angle: 30, toneCurve: "Linear" };
    const scene = makeSkinnedTubeScene(device, 0);
    const { graph, color } = buildGraph(device, scene, ColorSource.Albedo, properties, { anchors: true });
    scene.animate(1);
    graph.execute(device.renderContext);
    const frame = await readFrame(device, graph, color);
    const tangent = await readTexture(device, graph, "A.surfaceTangent");
    const settings = settingsOf(graph);
    await saveHatchingArtifact("skinned-edges", frame.dst);

    const ink = (x: number, y: number) => frame.inkMask[(y * kSize + x) * 4]!;
    const hatchedAt = (x: number, y: number) => x >= 0 && y >= 0 && x < kSize && y < kSize && isHatched(frame, y * kSize + x);
    const angle = settings.angle * kRadiansPerDegree;
    const across: HatchingUv = [-Math.sin(angle), Math.cos(angle)];
    const kWindow = 3;
    const errors = { edge: [] as number[], interior: [] as number[] };
    const mirrorDifference = { edge: 0, edgePixels: 0 };
    const tangentJumps: number[] = [];
    for (let y = kWindow + 1; y < kSize - kWindow - 1; y++) {
        for (let x = kWindow + 1; x < kSize - kWindow - 1; x++) {
            if (!hatchedAt(x, y)) continue;
            const uv = texCoordAt(frame, x, y);
            // The bent half and the skinning blend region (x > -0.3 at rest), away from the UV seam on top.
            if (uv[0] < 0.375 || uv[1] < 0.1 || uv[1] > 0.9) continue;
            const id = tubeTriangleId(kTube, uv);
            const neighbors: Point2[] = [
                [x + 1, y],
                [x, y + 1],
            ];
            let onEdge = false;
            for (const [nx, ny] of neighbors) {
                if (!hatchedAt(nx, ny) || tubeTriangleId(kTube, texCoordAt(frame, nx, ny)) === id) continue;
                onEdge = true;
                const a = (y * kSize + x) * 4;
                const b = (ny * kSize + nx) * 4;
                const cosine = tangent[a]! * tangent[b]! + tangent[a + 1]! * tangent[b + 1]! + tangent[a + 2]! * tangent[b + 2]!;
                tangentJumps.push(Math.acos(Math.min(1, cosine)) / kRadiansPerDegree);
            }
            if (onEdge) {
                const expected = mirrorPixel(frame, x, y, settings);
                if (expected) {
                    mirrorDifference.edge += Math.abs(expected.ink - ink(x, y));
                    mirrorDifference.edgePixels++;
                }
            }

            // Stroke orientation from the ink image: the structure tensor of central ink gradients in a 7 x 7 window.
            let xx = 0;
            let xy = 0;
            let yy = 0;
            let complete = true;
            for (let wy = y - kWindow; wy <= y + kWindow && complete; wy++) {
                for (let wx = x - kWindow; wx <= x + kWindow; wx++) {
                    if (!hatchedAt(wx - 1, wy) || !hatchedAt(wx + 1, wy) || !hatchedAt(wx, wy - 1) || !hatchedAt(wx, wy + 1)) {
                        complete = false;
                        break;
                    }
                    const gx = 0.5 * (ink(wx + 1, wy) - ink(wx - 1, wy));
                    const gy = 0.5 * (ink(wx, wy + 1) - ink(wx, wy - 1));
                    xx += gx * gx;
                    xy += gx * gy;
                    yy += gy * gy;
                }
            }
            if (!complete || xx + yy < 0.5) continue;
            const measured = lineAngle(Math.cos(0.5 * Math.atan2(2 * xy, xx - yy)), Math.sin(0.5 * Math.atan2(2 * xy, xx - yy)));
            // Expected: the screen gradient of the across-stroke coordinate t, from central differences of G.texC.
            const left = texCoordAt(frame, x - 1, y);
            const right = texCoordAt(frame, x + 1, y);
            const up = texCoordAt(frame, x, y - 1);
            const down = texCoordAt(frame, x, y + 1);
            const gradientX = 0.5 * ((right[0] - left[0]) * across[0] + (right[1] - left[1]) * across[1]);
            const gradientY = 0.5 * ((down[0] - up[0]) * across[0] + (down[1] - up[1]) * across[1]);
            const error = lineAngleDifference(measured, lineAngle(gradientX, gradientY)) / kRadiansPerDegree;
            (onEdge ? errors.edge : errors.interior).push(error);
        }
    }
    const mean = (values: number[]) => values.reduce((total, value) => total + value, 0) / values.length;
    const edgeMirror = mirrorDifference.edge / mirrorDifference.edgePixels;
    log(
        `stroke orientation vs the UV stripe direction: at triangle edges mean ${mean(errors.edge).toFixed(2)} deg, p95 ${percentile(errors.edge, 0.95).toFixed(2)} deg (${errors.edge.length} px); ` +
            `inside triangles mean ${mean(errors.interior).toFixed(2)} deg, p95 ${percentile(errors.interior, 0.95).toFixed(2)} deg (${errors.interior.length} px)`,
    );
    log(
        `edge pixels: |ink - CPU mirror on continuous UV| mean ${edgeMirror.toExponential(2)} (${mirrorDifference.edgePixels} px); ` +
            `across the same edges the H06 per-triangle tangent turns by median ${percentile(tangentJumps, 0.5).toFixed(2)} deg, p95 ${percentile(tangentJumps, 0.95).toFixed(2)} deg (${tangentJumps.length} pairs)`,
    );
    expectEq(errors.edge.length > 300 && errors.interior.length > 300, true, "enough edge and interior windows with strokes");
    expectEq(percentile(errors.edge, 0.95) < 10, true, "strokes at triangle edges follow the continuous UV direction");
    expectEq(Math.abs(mean(errors.edge) - mean(errors.interior)) < 2, true, "no extra direction error at triangle edges");
    expectEq(edgeMirror < 3e-3, true, "edge pixels match the CPU mirror evaluated on the continuous UV");
});

gpuTest("SurfaceTonalHatching.identityAndPassThrough", async ({ device }) => {
    // The tube, a quad without UVs (all texture coordinates 0: degenerate UVs) and a constant sky behind them.
    const flatQuad: MeshDesc = {
        vertices: [
            vertex([-2.2, -1.6, -0.5], [0, 0, 1], [0, 0]),
            vertex([-0.6, -1.6, -0.5], [0, 0, 1], [0, 0]),
            vertex([-0.6, -0.2, -0.5], [0, 0, 1], [0, 0]),
            vertex([-2.2, -0.2, -0.5], [0, 0, 1], [0, 0]),
        ],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
    };
    const light = { type: LightType.Directional, dirW: new float3(0, -1, -0.25), intensity: new float3(3.5, 3.5, 3.5) };
    const scene = new Scene(device, [makeTubeMesh(kTube, false), flatQuad], [greyMaterial(0.8)], [light]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.3, 0.4, 0.5, 1]) } as never));
    placeCamera(scene);
    const { graph, color } = buildGraph(
        device,
        scene,
        ColorSource.Lit,
        { strength: 1 },
        { secondProperties: { strength: 0 }, envBackground: true },
    );
    graph.execute(device.renderContext);
    const frame = await readFrame(device, graph, color);
    const identity = await readFrame(device, graph, color, "H2");
    const bits = (values: Float32Array) => new Uint32Array(values.buffer, values.byteOffset, values.length);
    expectEq(bitwiseEqual(identity.dst, identity.color), true, "strength 0: dst = color bit for bit");
    expectEq(
        identity.inkMask.every((value) => value === 0),
        true,
        "strength 0: the ink mask is empty",
    );

    const colorBits = bits(frame.color);
    const dstBits = bits(frame.dst);
    let background = 0;
    let flat = 0;
    let passThroughBroken = 0;
    let changedOnTube = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        const same = [0, 1, 2, 3].every((channel) => colorBits[pixel * 4 + channel] === dstBits[pixel * 4 + channel]);
        const covered = frame.posW[pixel * 4 + 3] !== 0;
        // The flat quad is the only geometry at z = -0.5.
        const onFlatQuad = covered && Math.abs(frame.posW[pixel * 4 + 2]! + 0.5) < 1e-4;
        if (!covered) background++;
        if (onFlatQuad) flat++;
        if ((!covered || onFlatQuad) && (!same || isHatched(frame, pixel))) passThroughBroken++;
        if (covered && !onFlatQuad && !same) changedOnTube++;
    }
    log(`${background} background px and ${flat} px of the UV-less quad pass through; ${changedOnTube} tube px changed`);
    expectEq(background > 10000 && flat > 2000, true, "background and the UV-less quad are in view");
    expectEq(frame.color[0]! > 0, true, "the background colour is the sky (not zero)");
    expectEq(passThroughBroken, 0, "background and degenerate-UV pixels pass through bit for bit with an empty ink mask");
    expectEq(changedOnTube > 2000, true, "the tube is hatched");
});

gpuTest("SurfaceTonalHatching.seedAndFreshGraphsRepeat", async ({ device }) => {
    const render = async (seed: number) => {
        const scene = makeSkinnedTubeScene(device, 0.25);
        const { graph, color } = buildGraph(device, scene, ColorSource.Lit, { seed, irregularity: 0.7 });
        scene.animate(0.25);
        graph.execute(device.renderContext);
        scene.animate(0.4);
        graph.execute(device.renderContext);
        const first = await readFrame(device, graph, color);
        graph.execute(device.renderContext);
        const again = await readFrame(device, graph, color);
        return { first, again };
    };
    const seedOne = await render(1);
    const seedOneFresh = await render(1);
    const seedTwo = await render(2);
    expectEq(bitwiseEqual(seedOne.first.dst, seedOne.again.dst), true, "re-executing the same frame repeats dst bit for bit");
    expectEq(bitwiseEqual(seedOne.first.dst, seedOneFresh.first.dst), true, "a fresh graph repeats dst bit for bit");
    expectEq(bitwiseEqual(seedOne.first.inkMask, seedOneFresh.first.inkMask), true, "a fresh graph repeats the ink mask bit for bit");
    let hatched = 0;
    let different = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isHatched(seedOne.first, pixel)) continue;
        hatched++;
        if (Math.abs(seedOne.first.inkMask[pixel * 4]! - seedTwo.first.inkMask[pixel * 4]!) > 0.05) different++;
    }
    log(`seed 1 vs 2: ink differs by more than 0.05 on ${different} of ${hatched} hatched px`);
    expectEq(different > 0.05 * hatched, true, "another seed changes the stroke irregularity");
});

gpuTest("SurfaceTonalHatching.invalidUpdateKeepsState", async ({ device }) => {
    const scene = makeStaticTubeScene(device);
    const { graph } = buildGraph(device, scene, ColorSource.Lit, { levelCount: 5, seed: 9, toneCurve: "Reinhard" });
    graph.execute(device.renderContext);
    const before = await readTexture(device, graph, "H.dst");
    const pass = graph.getPass("H") as SurfaceTonalHatching;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    const invalid: Record<string, unknown>[] = [
        { seed: 1, levelCount: 1 },
        { seed: 1, toneCurve: "Hable" },
        { seed: 1, lineWidth: 20 },
        { seed: 1, strokeSpacing: 2, lineWidth: 3 },
        { seed: 1, inkColor: [0, 0] },
        { seed: -1 },
        { seed: 1, angel: 10 },
    ];
    for (const update of invalid) {
        let message = "";
        try {
            pass.setProperties(new Properties(update as ConstructorParameters<typeof Properties>[0]));
        } catch (error) {
            message = (error as Error).message;
        }
        expectEq(message.startsWith("SurfaceTonalHatching:"), true, `invalid update throws (${message})`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "the previous properties are kept");
    }
    expectEq(pass.settings.toneCurve, HatchingToneCurve.Reinhard, "the tone curve is still Reinhard");
    graph.execute(device.renderContext);
    const after = await readTexture(device, graph, "H.dst");
    expectEq(bitwiseEqual(before, after), true, "the output still follows the previous properties");
    expectEq(kDefaultSurfaceTonalHatching.strength, 1, "defaults are full strength");
});
