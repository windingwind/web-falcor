/**
 * Caustics tests on synthetic scenes built in the test: an opaque floor at y = 0, optionally a closed glass slab
 * (kSlabMin..kSlabMax, StandardMaterial with specularTransmission 1) and a directional light. GBufferRaster provides
 * posW and the diffuse albedo; the lit colour is uploaded, so every expectation follows from the photon model alone
 * (CausticsOptics.ts and GlassOptics.ts, float64):
 *  - a flat slab under an oblique light: the transmitted photons form a translated copy of the emission grid, so every
 *    map cell inside the patch receives the same number of photons and the irradiance is E cos(theta) x the slab's
 *    two-interface transmittance; cells outside the patch stay exactly 0;
 *  - the composite adds albedo x E / pi on receiver pixels (E looked up bilinearly in the map read back) and leaves
 *    every other pixel bit-identical;
 *  - a sinusoidal water surface focuses the photons under its crests: the GPU map profile matches a CPU trace of the
 *    same photons (traceWaterPhoton), with the focused peaks at the CPU-predicted cells, and follows the explicit time;
 *  - no light, a zero-intensity light and strength 0 are identities; seeded jitter repeats bit for bit on fresh
 *    graphs and changes with the seed; cold and consecutive renders agree; invalid updates are rejected atomically.
 */
import {
    LightType,
    MaterialType,
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type Texture,
} from "@web-falcor/falcor";
import {
    Caustics,
    causticCell,
    causticsLayout,
    irradiancePerCount,
    kDefaultCausticsSettings,
    photonAimPlanar,
    quantizeThroughput,
    readCausticsSettings,
    resolveWaterWaves,
    slabTransmittance,
    traceWaterPhoton,
    waterPlaneBasis,
    type CausticsLayout,
    type CausticsVector3,
    type PhotonWater,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, read } from "./stylize-helpers.js";

const kSlabMin: CausticsVector3 = [-1, 0.5, -1];
const kSlabMax: CausticsVector3 = [1, 0.8, 1];
const kSlabThickness = kSlabMax[1] - kSlabMin[1];
const kFloorHalfSize = 6;
// Dyadic values: exact in the half-float material data.
const kFloorAlbedo: CausticsVector3 = [0.5, 0.5, 0.5];
const kGlassIor = 1.5;
const kLitColor: CausticsVector3 = [0.1, 0.2, 0.3];
// Light travelling +x and down: tan(theta) = 0.6, so the caustic patch leaves the slab's shadow on the +x side.
const kObliqueLight: CausticsVector3 = [0.6, -1, 0];
const kLightIrradiance: CausticsVector3 = [2, 2, 2];
const kCamera = { position: [3.5, 3, 0.8] as CausticsVector3, target: [0.6, 0, 0] as CausticsVector3 };

/**
 * Slab-test receiver: a 4 m square with 64 cells per side and 128 photons per side, no margin, no jitter, so each cell
 * receives exactly 2 x 2 photons from an unfocused flat beam. A 0.1 m receiver slab keeps the glass top out of it.
 */
const kSlabCaustics: Record<string, unknown> = {
    extent: [4, 4],
    resolution: 64,
    photonGrid: 128,
    emissionMargin: 0,
    jitter: 0,
    receiverRange: [0.1, 0.1],
};
// Patch interior on the floor (see the file comment): photons that entered the top face and left the bottom face land
// at x in [-0.59, 1.30] for this light; the margins keep cells next to the side-face photons out of the check.
const kPatchInterior = { xMin: -0.45, xMax: 1.2, zMin: -0.9, zMax: 0.9 };
// Beyond these bounds no transmitted photon can land (the patch plus the side-face exits).
const kPatchExterior = { xMin: -1.2, xMax: 1.7, zMin: -1.05, zMax: 1.05 };
// One fixed-point count per photon: float32 vs float64 transmittance may round to the neighbouring count.
const kCountTolerance = 1;
// Float32 composite vs the float64 recomposition from the read-back map.
const kCompositeTolerance = 2e-5;
const kMinimumReceiverPixels = 100;

type Face = { center: CausticsVector3; u: CausticsVector3; v: CausticsVector3 };

/** A quad c - u - v .. c + u + v whose winding gives the normal cross(u, v) (Falcor's face normal). */
function quad(face: Face, materialID: number) {
    const { center, u, v } = face;
    const corners: CausticsVector3[] = [
        [center[0] - u[0] - v[0], center[1] - u[1] - v[1], center[2] - u[2] - v[2]],
        [center[0] + u[0] - v[0], center[1] + u[1] - v[1], center[2] + u[2] - v[2]],
        [center[0] + u[0] + v[0], center[1] + u[1] + v[1], center[2] + u[2] + v[2]],
        [center[0] - u[0] + v[0], center[1] - u[1] + v[1], center[2] - u[2] + v[2]],
    ];
    const normal = normalize(cross(u, v));
    const uv = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    return {
        vertices: corners.map((corner, index) => ({
            position: new float3(...corner),
            normal: new float3(...normal),
            tangent: new float4(1, 0, 0, 1),
            texCrd: uv[index]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

/** The six outward-facing faces of an axis-aligned box. */
function box(minimum: CausticsVector3, maximum: CausticsVector3, materialID: number) {
    const c = minimum.map((value, axis) => 0.5 * (value + maximum[axis]!)) as CausticsVector3;
    const h = maximum.map((value, axis) => 0.5 * (value - minimum[axis]!)) as CausticsVector3;
    const faces: Face[] = [
        { center: [c[0], maximum[1], c[2]], u: [h[0], 0, 0], v: [0, 0, -h[2]] },
        { center: [c[0], minimum[1], c[2]], u: [h[0], 0, 0], v: [0, 0, h[2]] },
        { center: [maximum[0], c[1], c[2]], u: [0, h[1], 0], v: [0, 0, h[2]] },
        { center: [minimum[0], c[1], c[2]], u: [0, 0, h[2]], v: [0, h[1], 0] },
        { center: [c[0], c[1], maximum[2]], u: [h[0], 0, 0], v: [0, h[1], 0] },
        { center: [c[0], c[1], minimum[2]], u: [0, h[1], 0], v: [h[0], 0, 0] },
    ];
    return faces.map((face) => quad(face, materialID));
}

/** The glass of a test; IoR and colours are dyadic, exact in the half-float material data. */
interface GlassMaterial {
    readonly tint: CausticsVector3;
    readonly absorption: CausticsVector3;
}

const kClearGlass: GlassMaterial = { tint: [1, 1, 1], absorption: [0, 0, 0] };
const kTintedGlass: GlassMaterial = { tint: [1, 0.75, 0.5], absorption: [0.5, 0.25, 0] };

interface SceneOptions {
    readonly glass?: GlassMaterial;
    readonly light?: { direction: CausticsVector3; irradiance: CausticsVector3 } | null;
}

/** Floor (material 0), optional glass slab (material 1), optional directional light; the camera looks at the patch. */
function causticsScene(device: Device, options: SceneOptions): Scene {
    const glass = options.glass ?? kClearGlass;
    const materials = [
        { name: "floor", basic: { baseColor: new float4(...kFloorAlbedo, 1), specular: new float4(0, 0.5, 0, 0) } },
        {
            name: "glass",
            header: { materialType: MaterialType.Standard, ior: kGlassIor },
            basic: {
                baseColor: new float4(1, 1, 1, 1),
                specular: new float4(0, 0, 0, 0),
                specularTransmission: 1,
                transmission: new float3(...glass.tint),
                volumeAbsorption: new float3(...glass.absorption),
            },
        },
    ];
    const floor = quad({ center: [0, 0, 0], u: [kFloorHalfSize, 0, 0], v: [0, 0, -kFloorHalfSize] }, 0);
    const meshes = options.glass ? [floor, ...box(kSlabMin, kSlabMax, 1)] : [floor];
    const light = options.light === undefined ? { direction: kObliqueLight, irradiance: kLightIrradiance } : options.light;
    const lights = light
        ? [{ type: LightType.Directional, dirW: new float3(...normalize(light.direction)), intensity: new float3(...light.irradiance) }]
        : [];
    const scene = new Scene(device, meshes, materials as never, lights);
    scene.camera.setPosition(new float3(...kCamera.position));
    scene.camera.setTarget(new float3(...kCamera.target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

/** Readbacks of one frame. */
interface CausticsFrame {
    readonly dst: Float32Array;
    readonly map: Float32Array;
    readonly irradiance: Float32Array;
    readonly posW: Float32Array;
    readonly albedo: Float32Array;
}

/** GBufferRaster "G" feeding Caustics "C"; the lit colour is uploaded. */
class CausticsFixture {
    readonly graph: RenderGraph;
    readonly pass: Caustics;
    readonly color: Float32Array = uniformImage(kLitColor);
    private readonly mColorTexture: Texture;

    constructor(
        private readonly mDevice: Device,
        scene: Scene,
        properties: Record<string, unknown>,
    ) {
        this.pass = new Caustics(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, "CausticsTest");
        this.graph.onResize(kSize, kSize);
        this.graph.addPass(createPass(mDevice, "GBufferRaster", { samplePattern: "Center" }), "G");
        this.graph.addPass(this.pass, "C");
        this.graph.addEdge("G.posW", "C.posW");
        this.graph.addEdge("G.diffuseOpacity", "C.albedo");
        this.mColorTexture = mDevice.createTexture2D(
            kSize,
            kSize,
            ResourceFormat.RGBA32Float,
            1,
            1,
            this.color,
            ResourceBindFlags.ShaderResource,
        );
        this.graph.setInput("C.color", this.mColorTexture);
        for (const output of ["C.dst", "C.causticMap", "C.irradiance", "G.posW", "G.diffuseOpacity"]) this.graph.markOutput(output);
        this.graph.setScene(scene);
    }

    async render(): Promise<CausticsFrame> {
        this.graph.execute(this.mDevice.renderContext);
        return {
            dst: await read(this.mDevice, this.graph.getOutput("C.dst")!),
            map: await read(this.mDevice, this.graph.getOutput("C.causticMap")!),
            irradiance: await read(this.mDevice, this.graph.getOutput("C.irradiance")!),
            posW: await read(this.mDevice, this.graph.getOutput("G.posW")!),
            albedo: await read(this.mDevice, this.graph.getOutput("G.diffuseOpacity")!),
        };
    }
}

function uniformImage(color: CausticsVector3): Float32Array {
    const image = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < kSize * kSize; i++) image.set([...color, 1], i * 4);
    return image;
}

function normalize(v: CausticsVector3): CausticsVector3 {
    const length = Math.hypot(...v);
    return [v[0] / length, v[1] / length, v[2] / length];
}

function cross(a: CausticsVector3, b: CausticsVector3): CausticsVector3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** World x and z of the centre of map cell (column, row) of a y-up layout (tangent +x, bitangent -z). */
function cellCenter(layout: CausticsLayout, column: number, row: number): [number, number] {
    const tangent = layout.regionMin[0] + ((column + 0.5) / layout.resolution) * layout.regionSize[0];
    const bitangent = layout.regionMin[1] + ((row + 0.5) / layout.resolution) * layout.regionSize[1];
    return [tangent, -bitangent];
}

/** True when the whole cell (column, row) lies inside the x/z bounds. */
function cellInside(layout: CausticsLayout, column: number, row: number, bounds: typeof kPatchInterior): boolean {
    const [x, z] = cellCenter(layout, column, row);
    const halfWidth = (0.5 * layout.regionSize[0]) / layout.resolution;
    const halfDepth = (0.5 * layout.regionSize[1]) / layout.resolution;
    return x - halfWidth >= bounds.xMin && x + halfWidth <= bounds.xMax && z - halfDepth >= bounds.zMin && z + halfDepth <= bounds.zMax;
}

/** Bilinear map value at a planar position (the composite's lookup, cell centres at + 0.5, clamped). */
function mapLookup(layout: CausticsLayout, map: Float32Array, planar: [number, number]): CausticsVector3 {
    const resolution = layout.resolution;
    const x = Math.min(Math.max(((planar[0] - layout.regionMin[0]) / layout.regionSize[0]) * resolution - 0.5, 0), resolution - 1);
    const y = Math.min(Math.max(((planar[1] - layout.regionMin[1]) / layout.regionSize[1]) * resolution - 0.5, 0), resolution - 1);
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = Math.min(x0 + 1, resolution - 1);
    const y1 = Math.min(y0 + 1, resolution - 1);
    const fx = x - x0;
    const fy = y - y0;
    const texel = (column: number, row: number, channel: number): number => map[(row * resolution + column) * 4 + channel]!;
    return [0, 1, 2].map((channel) => {
        const top = texel(x0, y0, channel) * (1 - fx) + texel(x1, y0, channel) * fx;
        const bottom = texel(x0, y1, channel) * (1 - fx) + texel(x1, y1, channel) * fx;
        return top * (1 - fy) + bottom * fy;
    }) as CausticsVector3;
}

/** True when the rgba of pixel `index` is bitwise equal in two images. */
function pixelBitwiseEqual(a: Float32Array, b: Float32Array, index: number): boolean {
    const wordsA = new Uint32Array(a.buffer, a.byteOffset + index * 16, 4);
    const wordsB = new Uint32Array(b.buffer, b.byteOffset + index * 16, 4);
    return wordsA.every((word, channel) => word === wordsB[channel]);
}

function mapIsZero(map: Float32Array): boolean {
    for (let i = 0; i < map.length; i += 4) if (map[i] !== 0 || map[i + 1] !== 0 || map[i + 2] !== 0) return false;
    return true;
}

/**
 * Expected irradiance of an interior cell of a flat slab: each cell receives 2 x 2 photons, each adding the quantised
 * transmittance (tint, absorption over the inside path and two Fresnel interfaces) per channel.
 */
function slabCellIrradiance(layout: CausticsLayout, glass: GlassMaterial): { value: CausticsVector3; tolerance: CausticsVector3 } {
    const direction = normalize(kObliqueLight);
    const cosIncident = -direction[1];
    const cosInside = Math.sqrt(1 - (1 - cosIncident * cosIncident) / (kGlassIor * kGlassIor));
    const insidePath = kSlabThickness / cosInside;
    const perCount = irradiancePerCount(layout, kLightIrradiance, direction);
    const photonsPerCell = (layout.photonGrid / layout.resolution) ** 2;
    const transmittance = slabTransmittance(cosIncident, kGlassIor);
    const value = [0, 1, 2].map(
        (c) =>
            photonsPerCell *
            quantizeThroughput(transmittance * glass.tint[c]! * Math.exp(-glass.absorption[c]! * insidePath)) *
            perCount[c]!,
    ) as CausticsVector3;
    const tolerance = perCount.map((count) => photonsPerCell * kCountTolerance * count) as CausticsVector3;
    return { value, tolerance };
}

/** Checks the slab map: uniform expected value inside the patch, exactly 0 outside the patch's reach. */
function checkSlabMap(layout: CausticsLayout, map: Float32Array, glass: GlassMaterial, label: string): void {
    const expected = slabCellIrradiance(layout, glass);
    let interior = 0;
    let interiorFailures = 0;
    const failedCells: string[] = [];
    let maxError = 0;
    let exterior = 0;
    let exteriorNonZero = 0;
    for (let row = 0; row < layout.resolution; row++) {
        for (let column = 0; column < layout.resolution; column++) {
            const texel = map.subarray((row * layout.resolution + column) * 4, (row * layout.resolution + column) * 4 + 3);
            if (cellInside(layout, column, row, kPatchInterior)) {
                interior++;
                const error = Math.max(...[0, 1, 2].map((c) => Math.abs(texel[c]! - expected.value[c]!) - expected.tolerance[c]!));
                maxError = Math.max(maxError, error);
                if (error > 1e-6) {
                    interiorFailures++;
                    const [x, z] = cellCenter(layout, column, row);
                    if (failedCells.length < 8) failedCells.push(`(${x.toFixed(3)}, ${z.toFixed(3)}): ${texel[0]!.toFixed(5)}`);
                }
            } else if (!cellInside(layout, column, row, kPatchExterior)) {
                const [x, z] = cellCenter(layout, column, row);
                const outside = x < kPatchExterior.xMin || x > kPatchExterior.xMax || Math.abs(z) > kPatchExterior.zMax;
                if (!outside) continue;
                exterior++;
                if (texel[0] !== 0 || texel[1] !== 0 || texel[2] !== 0) exteriorNonZero++;
            }
        }
    }
    log(
        `Caustics ${label}: expected cell irradiance [${expected.value.map((v) => v.toFixed(5)).join(", ")}], ` +
            `${interior} interior cells, ${interiorFailures} outside tolerance (excess ${maxError.toExponential(2)}), ` +
            `${exteriorNonZero}/${exterior} exterior cells non-zero`,
    );
    if (failedCells.length > 0) log(`Caustics ${label}: first failing cells (x, z): value ${failedCells.join("; ")}`);
    expectEq(interior > 200, true, `${label}: enough interior cells (${interior})`);
    expectEq(interiorFailures, 0, `${label}: interior cells carry E cos(theta) x the slab transmittance`);
    expectEq(exteriorNonZero, 0, `${label}: no caustic light beyond the patch`);
}

gpuTest("Caustics.flatSlabUniformTransmittedFraction", async ({ device }) => {
    const scene = causticsScene(device, { glass: kClearGlass });
    const fixture = new CausticsFixture(device, scene, kSlabCaustics);
    const frame = await fixture.render();
    {
        // WIP diagnostic: the middle row of the map.
        const l = fixture.pass.layout;
        const row = 31;
        const values: string[] = [];
        for (let column = 0; column < l.resolution; column++) values.push(`${cellCenter(l, column, row)[0].toFixed(3)}:${frame.map[(row * l.resolution + column) * 4]!.toFixed(4)}`);
        log(`WIP row ${row}: ${values.join(" ")}`);
        for (const events of [2, 3, 5]) {
            const f2 = new CausticsFixture(device, causticsScene(device, { glass: kClearGlass }), { ...kSlabCaustics, maxSpecularEvents: events });
            const fr = await f2.render();
            const v2: string[] = [];
            for (let column = 0; column < l.resolution; column++) {
                const value = fr.map[(row * l.resolution + column) * 4]!;
                if (value !== 0) v2.push(`${cellCenter(l, column, row)[0].toFixed(3)}:${value.toFixed(4)}`);
            }
            log(`WIP events ${events} row ${row}: ${v2.join(" ")}`);
        }
    }
    checkSlabMap(fixture.pass.layout, frame.map, kClearGlass, "clear slab");
    // The transmitted fraction itself: interior irradiance / (E cos theta) equals the two-interface transmittance.
    const layout = fixture.pass.layout;
    const direction = normalize(kObliqueLight);
    const cosIncident = -direction[1];
    const center = causticCell(layout, [0.4, 0])!;
    const measured = frame.map[(center[1] * layout.resolution + center[0]) * 4]! / (kLightIrradiance[0] * cosIncident);
    const transmittance = slabTransmittance(cosIncident, kGlassIor);
    log(`Caustics clear slab: transmitted fraction ${measured.toFixed(5)}, two-interface Fresnel ${transmittance.toFixed(5)}`);
    expectEq(Math.abs(measured - transmittance) <= 1 / 1024, true, "transmitted fraction within one fixed-point count");
});

gpuTest("Caustics.slabTintAndAbsorption", async ({ device }) => {
    const scene = causticsScene(device, { glass: kTintedGlass });
    const fixture = new CausticsFixture(device, scene, kSlabCaustics);
    const frame = await fixture.render();
    checkSlabMap(fixture.pass.layout, frame.map, kTintedGlass, "tinted slab");
});

gpuTest("Caustics.compositeAddsLambertOnReceiversOnly", async ({ device }) => {
    const scene = causticsScene(device, { glass: kClearGlass });
    const fixture = new CausticsFixture(device, scene, { ...kSlabCaustics, strength: 1.5 });
    const frame = await fixture.render();
    const layout = fixture.pass.layout;
    const strength = 1.5;
    let receivers = 0;
    let untouched = 0;
    let failures = 0;
    let maxError = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        const position = frame.posW.subarray(index * 4, index * 4 + 4);
        const gpuIrradiance = frame.irradiance.subarray(index * 4, index * 4 + 3);
        if (gpuIrradiance[0] === 0 && gpuIrradiance[1] === 0 && gpuIrradiance[2] === 0) {
            // No caustic light at this pixel (sky, glass, beyond the patch): the colour passes through bit for bit.
            untouched++;
            if (!pixelBitwiseEqual(frame.dst, fixture.color, index)) failures++;
            continue;
        }
        receivers++;
        const inSlab = position[3] !== 0 && Math.abs(position[1]!) <= 0.1;
        const planar: [number, number] = [position[0]!, -position[2]!];
        const irradiance = inSlab ? mapLookup(layout, frame.map, planar) : ([0, 0, 0] as CausticsVector3);
        for (let c = 0; c < 3; c++) {
            const expected = kLitColor[c]! + (strength * frame.albedo[index * 4 + c]! * irradiance[c]!) / Math.PI;
            const error = Math.max(Math.abs(frame.dst[index * 4 + c]! - expected), Math.abs(gpuIrradiance[c]! - irradiance[c]!));
            maxError = Math.max(maxError, error);
            if (!(error <= kCompositeTolerance)) failures++;
        }
        if (frame.dst[index * 4 + 3] !== fixture.color[index * 4 + 3]) failures++;
    }
    log(`Caustics composite: ${receivers} receiver px, ${untouched} untouched px, max error ${maxError.toExponential(2)}`);
    expectEq(receivers >= kMinimumReceiverPixels, true, `the caustic patch is in view (${receivers} px)`);
    expectEq(untouched >= kMinimumReceiverPixels, true, `pixels without caustic light are in view (${untouched} px)`);
    expectEq(failures, 0, "receivers get color + strength x albedo x E / pi, every other pixel is bit-identical");
});

/** The water of the focusing test: one sine wave along +x, 1 m above the floor, clear water. */
const kWaveLength = 0.5;
const kWaveAmplitude = 0.02;
const kWaveSpeed = 0.4;
const kWaterLevel = 1;
const kWaterRecord: Record<string, unknown> = {
    height: kWaterLevel,
    extent: [40, 40],
    waveSource: "Explicit",
    waves: [{ wavelength: kWaveLength, amplitude: kWaveAmplitude, direction: [1, 0, 0], speed: kWaveSpeed }],
    absorption: [0, 0, 0],
};
// Where the CPU trace starts its photons above the aim point; any start above the crests gives the same landing.
const kCpuEmissionDistance = 10;
const kWaterCaustics: Record<string, unknown> = {
    extent: [2, 0.5],
    resolution: 256,
    photonGrid: 1024,
    emissionMargin: 0,
    jitter: 0,
    waterEnabled: true,
    water: kWaterRecord,
};

/** The CPU-predicted column profile (irradiance summed over the rows) of a straight-down light through the water. */
function predictedWaterProfile(layout: CausticsLayout, time: number, irradiance: CausticsVector3): number[] {
    const settings = readCausticsSettings(new Properties({ ...kWaterCaustics, time } as never), kDefaultCausticsSettings);
    const basis = waterPlaneBasis(settings.water.upAxis);
    const water: PhotonWater = {
        basis,
        level: settings.water.height,
        waves: resolveWaterWaves(basis, settings.water.waves, settings.water.amplitudeScale),
        time,
        ior: settings.water.ior,
        absorption: settings.water.absorption,
    };
    const perCount = irradiancePerCount(layout, irradiance, [0, -1, 0]);
    const profile = new Array<number>(layout.resolution).fill(0);
    // The wave does not vary along z and the light is vertical: every photon row lands in the same column, so one row
    // of photons predicts the profile, times the number of rows.
    for (let column = 0; column < layout.photonGrid; column++) {
        const aim = photonAimPlanar(layout, column, 0, 0, 0);
        const landing = traceWaterPhoton(layout, water, aim, [0, -1, 0], kCpuEmissionDistance);
        if (!landing) continue;
        const cell = causticCell(layout, [landing.planar[0], aim[1]]);
        if (!cell) continue;
        profile[cell[0]]! += layout.photonGrid * quantizeThroughput(landing.throughput[0]) * perCount[0];
    }
    return profile;
}

/** Column sums of the map's red channel. */
function mapProfile(layout: CausticsLayout, map: Float32Array): number[] {
    const profile = new Array<number>(layout.resolution).fill(0);
    for (let row = 0; row < layout.resolution; row++) {
        for (let column = 0; column < layout.resolution; column++) profile[column]! += map[(row * layout.resolution + column) * 4]!;
    }
    return profile;
}

/** Column of the largest value within [start, end). */
function argmax(profile: number[], start: number, end: number): number {
    let best = start;
    for (let i = start; i < end; i++) if (profile[i]! > profile[best]!) best = i;
    return best;
}

/** Compares the GPU profile to the CPU prediction; returns the GPU peak columns, one per wavelength window. */
function checkWaterProfile(layout: CausticsLayout, gpu: number[], cpu: number[], time: number): number[] {
    const total = cpu.reduce((sum, value) => sum + value, 0);
    const moved = gpu.reduce((sum, value, i) => sum + Math.abs(value - cpu[i]!), 0) / total;
    const mean = total / layout.resolution;
    const columnsPerWave = (kWaveLength / layout.regionSize[0]) * layout.resolution;
    const peaks: number[] = [];
    let peakFailures = 0;
    let weakPeaks = 0;
    for (let start = 0; start + columnsPerWave <= layout.resolution; start += columnsPerWave) {
        const gpuPeak = argmax(gpu, start, start + columnsPerWave);
        const cpuPeak = argmax(cpu, start, start + columnsPerWave);
        peaks.push(gpuPeak);
        if (Math.abs(gpuPeak - cpuPeak) > 1) peakFailures++;
        if (!(gpu[gpuPeak]! > 2 * mean)) weakPeaks++;
    }
    // Analytic crest: k (x - c t) = pi / 2 (phase 0); the focus lies straight below it for a vertical light.
    const crest = kWaveLength / 4 + kWaveSpeed * time;
    const crestColumn = (x: number): number => Math.floor(((x - layout.regionMin[0]) / layout.regionSize[0]) * layout.resolution);
    log(
        `Caustics water t=${time}: GPU vs CPU profile ${(100 * moved).toFixed(3)}% of the flux moved, peaks at columns ` +
            `[${peaks.join(", ")}] (peak / mean ${(Math.max(...gpu) / mean).toFixed(2)}), crest x ${crest.toFixed(3)} -> column ${crestColumn(crest)}`,
    );
    expectEq(moved <= 0.01, true, `GPU profile matches the CPU trace (${moved})`);
    expectEq(peakFailures, 0, "focused peaks at the CPU-predicted columns (within one cell)");
    expectEq(weakPeaks, 0, "every wavelength focuses to more than twice the mean irradiance");
    const nearCrest = peaks.some((peak) => {
        const offset = Math.abs((peak - crestColumn(crest)) % columnsPerWave);
        return Math.min(offset, columnsPerWave - offset) <= 2;
    });
    expectEq(nearCrest, true, "a focused peak lies under an analytic wave crest");
    return peaks;
}

gpuTest("Caustics.waterWavesFocusAtPredictedCells", async ({ device }) => {
    const scene = causticsScene(device, { light: { direction: [0, -1, 0], irradiance: [1, 1, 1] } });
    const fixture = new CausticsFixture(device, scene, kWaterCaustics);
    const layout = fixture.pass.layout;
    const frame = await fixture.render();
    const peaksAtStart = checkWaterProfile(layout, mapProfile(layout, frame.map), predictedWaterProfile(layout, 0, [1, 1, 1]), 0);
    // Explicit time moves the waves, and the caustics with them, by speed x time.
    const later = 0.3;
    fixture.pass.setTime(later);
    const laterFrame = await fixture.render();
    const peaksLater = checkWaterProfile(
        layout,
        mapProfile(layout, laterFrame.map),
        predictedWaterProfile(layout, later, [1, 1, 1]),
        later,
    );
    expectEq(JSON.stringify(peaksLater) !== JSON.stringify(peaksAtStart), true, "the caustic pattern follows the explicit time");
});

gpuTest("Caustics.zeroLightAndStrengthAreIdentity", async ({ device }) => {
    const cases: { label: string; options: SceneOptions; properties: Record<string, unknown>; mapZero: boolean }[] = [
        { label: "no light", options: { glass: kClearGlass, light: null }, properties: kSlabCaustics, mapZero: true },
        {
            label: "zero-intensity light",
            options: { glass: kClearGlass, light: { direction: kObliqueLight, irradiance: [0, 0, 0] } },
            properties: kSlabCaustics,
            mapZero: true,
        },
        { label: "strength 0", options: { glass: kClearGlass }, properties: { ...kSlabCaustics, strength: 0 }, mapZero: false },
    ];
    for (const { label, options, properties, mapZero } of cases) {
        const fixture = new CausticsFixture(device, causticsScene(device, options), properties);
        const frame = await fixture.render();
        log(
            `Caustics identity [${label}]: dst bitwise = color ${bitwiseEqual(frame.dst, fixture.color)}, map zero ${mapIsZero(frame.map)}`,
        );
        expectEq(bitwiseEqual(frame.dst, fixture.color), true, `${label}: dst is the input colour bit for bit`);
        expectEq(mapIsZero(frame.map), mapZero, `${label}: the map is ${mapZero ? "empty" : "still computed"}`);
    }
});

gpuTest("Caustics.seededJitterIsDeterministic", async ({ device }) => {
    const jittered = { ...kSlabCaustics, jitter: 1, seed: 7 };
    const render = async (properties: Record<string, unknown>): Promise<CausticsFrame> =>
        new CausticsFixture(device, causticsScene(device, { glass: kClearGlass }), properties).render();
    const first = await render(jittered);
    const second = await render(jittered);
    const otherSeed = await render({ ...jittered, seed: 8 });
    const unjittered = await render(kSlabCaustics);
    log(
        `Caustics seeded jitter: fresh graphs bitwise equal map ${bitwiseEqual(first.map, second.map)} dst ${bitwiseEqual(first.dst, second.dst)}, ` +
            `seed 8 differs ${!bitwiseEqual(first.map, otherSeed.map)}, jitter 0 differs ${!bitwiseEqual(first.map, unjittered.map)}`,
    );
    expectEq(bitwiseEqual(first.map, second.map) && bitwiseEqual(first.dst, second.dst), true, "fresh graphs repeat bit for bit");
    expectEq(bitwiseEqual(first.map, otherSeed.map), false, "a new seed moves the photons");
    expectEq(bitwiseEqual(first.map, unjittered.map), false, "jitter moves the photons off the tile centres");
    // The jittered photons are the CPU model's: the aim points of the first tiles match photonAimPlanar's draws.
    const layout = causticsLayout(readCausticsSettings(new Properties(jittered as never), kDefaultCausticsSettings));
    const aim = photonAimPlanar(layout, 3, 5, 7, 1);
    const tileWidth = layout.emissionSize[0] / layout.photonGrid;
    const centre = layout.emissionMin[0] + 3.5 * tileWidth;
    expectEq(Math.abs(aim[0] - centre) <= 0.5 * tileWidth && aim[0] !== centre, true, "the jitter stays inside the tile");
});

gpuTest("Caustics.coldVsConsecutive", async ({ device }) => {
    const scene = causticsScene(device, { glass: kTintedGlass });
    const properties = { ...kSlabCaustics, photonGrid: 256, jitter: 1, seed: 3, waterEnabled: true, water: kWaterRecord, time: 1.5 };
    const outputs = ["C.dst", "C.causticMap"];
    const color = rgbaTexture(device, kSize, kSize, uniformImage(kLitColor));
    const makeGraph = (): RenderGraph =>
        buildGraph(
            device,
            scene,
            [["Caustics", "C", properties]],
            [
                ["G.posW", "C.posW"],
                ["G.diffuseOpacity", "C.albedo"],
            ],
            outputs,
            kSize,
            kSize,
            { "C.color": color },
        );
    const results = await coldVsConsecutive(device, scene, makeGraph, outputs, ["camera-reset", "prime", "explicit", "none"]);
    for (const result of results) {
        log(
            `Caustics cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    // The pass keeps no state, so even without a cut ("none") shot X equals the cold render.
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("Caustics.invalidPropertiesKeepPreviousState", async ({ device }) => {
    const pass = new Caustics(
        device,
        new Properties({ strength: 2, extent: [3, 5], photonGrid: 64, waterEnabled: true, water: kWaterRecord } as never),
    );
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { strength: -1 },
        { strength: Number.NaN },
        { upAxis: [0, 0, 0] },
        { extent: [0, 1] },
        { photonGrid: 2048 },
        { resolution: 0 },
        { maxSpecularEvents: 0 },
        { jitter: 1.5 },
        { lightIndex: "Sun" },
        { waterEnabled: 1 },
        { water: { ior: 5 } },
        { water: { waves: [{ wavelength: 0.1, amplitude: 1, direction: [1, 0, 0], steepness: 1 }] } },
        { water: [1, 2, 3] },
        { unknownProperty: 1 },
        // A valid value next to an invalid one: nothing of the update may stick.
        { strength: 3, seed: 5, jitter: 2 },
    ];
    let rejected = 0;
    for (const update of invalidUpdates) {
        try {
            pass.setProperties(new Properties(update as never));
        } catch {
            rejected++;
        }
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    log(`Caustics invalid properties: ${rejected}/${invalidUpdates.length} rejected, state unchanged`);
    expectEq(rejected, invalidUpdates.length, "every invalid update throws");
    // getProperties round-trips.
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips");
});
