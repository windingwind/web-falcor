/**
 * ParticleEmitterBindings GPU tests on a synthetic scene built here: a floor, an emitter mesh of three triangles with
 * very different areas under a rotation + translation (instance 1), and an occluding box in front of it. Expectations
 * come from the float64 CPU reference in ParticleEmitter.ts (evaluateParticles) and ParticleEmitterBindings.ts
 * (particleSprite); the GPU evaluates the same closed forms in float32. Stated bounds:
 *  - triangle area prefix sums within 1e-5 relative of the CPU sums;
 *  - the same slots alive as on the CPU; birth positions within 1e-4 and positions at the time within 2e-4 world units
 *    (float32 of values of order 1 to 10), except at most 0.5% of the surface particles whose CDF sample lies within
 *    float32 rounding of a triangle boundary;
 *  - layer coverage within 2e-4 of a CPU splat of the GPU records on at least 99.5% of the pixels (depth ties).
 * Determinism: the records and the layer are pure functions of the settings, so fresh graphs, other render orders and
 * other shots give the same bits.
 */
import {
    LightType,
    Properties,
    Scene,
    float2,
    float3,
    float4,
    float4x4,
    type Buffer,
    type Device,
    type RenderGraph,
} from "@web-falcor/falcor";
import {
    ParticleEmitterBindings,
    PropertyReader,
    decodeParticleRecords,
    evaluateParticles,
    kDefaultParticleEmitter,
    kDefaultParticleSprite,
    kNoParticleDepth,
    kSplatFixedPointScale,
    particleSlotCount,
    particleSprite,
    particleView,
    readParticleEmitterSettings,
    readParticleSpriteSettings,
    surfaceCdf,
    type EmitterFrame,
    type ParticleEmitterSettings,
    type ParticleRecordData,
    type ParticleSpriteSettings,
    type ParticleView,
    type EmitterTriangle,
    type Vector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, kPoseA, setPose, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, read, type PassDecl } from "./stylize-helpers.js";

const kPixelCount = kSize * kSize;
const kBirthTolerance = 1e-4;
const kPositionTolerance = 2e-4;
const kCdfTolerance = 1e-5;
const kCoverageTolerance = 2e-4;
// Share of surface particles or pixels allowed off the reference (float32 ties at CDF or depth boundaries).
const kOffShare = 0.005;
/** Instance index of the emitter mesh in the test scene (the floor is instance 0). */
const kEmitterInstance = 1;
const kLayerOutputs = ["P.color", "P.depth"];

/** Emitter mesh in its local frame: three triangles in the plane z = 0 with areas 0.5, 0.18 and 0.02. */
const kLocalTriangles: EmitterTriangle[] = [
    [
        [-1, 0, 0],
        [0, 0, 0],
        [-1, 1, 0],
    ],
    [
        [0.2, 0, 0],
        [0.8, 0, 0],
        [0.2, 0.6, 0],
    ],
    [
        [1, 0, 0],
        [1.2, 0, 0],
        [1, 0.2, 0],
    ],
];

/** Emitter mesh transform: a rotation by 30 degrees about y, then a translation to (0, 0.6, -0.4). */
const kEmitterRows: number[][] = (() => {
    const angle = Math.PI / 6;
    return [
        [Math.cos(angle), 0, Math.sin(angle), 0],
        [0, 1, 0, 0.6],
        [-Math.sin(angle), 0, Math.cos(angle), -0.4],
        [0, 0, 0, 1],
    ];
})();
const kEmitterFrame: EmitterFrame = [kEmitterRows[0]!, kEmitterRows[1]!, kEmitterRows[2]!];

/** Occluding box in front of the emitter mesh, as seen from kPoseA. */
const kOccluder: [Vector3, Vector3] = [
    [0.3, 0, 0.5],
    [0.9, 0.9, 0.9],
];

/** Emitter mesh triangles in world space (float64), the CPU reference input. */
const kWorldTriangles: EmitterTriangle[] = kLocalTriangles.map(
    (triangle) =>
        triangle.map((vertex) =>
            [0, 1, 2].map((row) => kEmitterRows[row]!.reduce((sum, value, column) => sum + value * (column < 3 ? vertex[column]! : 1), 0)),
        ) as unknown as EmitterTriangle,
);

type MeshVertex = { position: float3; normal: float3; tangent: float4; texCrd: float2 };

function vertex(position: readonly number[], normal: readonly number[]): MeshVertex {
    return {
        position: new float3(position[0]!, position[1]!, position[2]!),
        normal: new float3(...(normal as Vector3)),
        tangent: new float4(1, 0, 0, 1),
        texCrd: new float2(0, 0),
    };
}

function quadMesh(corners: readonly Vector3[], normal: Vector3, materialID: number) {
    return { vertices: corners.map((corner) => vertex(corner, normal)), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), materialID };
}

/** The test scene: floor (instance 0), emitter mesh (instance 1), occluding box (instances 2-6); camera at kPoseA. */
function emitterScene(device: Device): Scene {
    const floorSize = 6;
    const floor = quadMesh(
        [
            [-floorSize, 0, floorSize],
            [floorSize, 0, floorSize],
            [floorSize, 0, -floorSize],
            [-floorSize, 0, -floorSize],
        ],
        [0, 1, 0],
        0,
    );
    const emitterMesh = {
        vertices: kLocalTriangles.flatMap((triangle) => triangle.map((corner) => vertex(corner, [0, 0, 1]))),
        indices: Uint32Array.from({ length: 9 }, (_, index) => index),
        materialID: 1,
        transform: float4x4.fromRows(kEmitterRows),
    };
    const [[x0, y0, z0], [x1, y1, z1]] = kOccluder;
    const occluder = [
        quadMesh(
            [
                [x0, y1, z1],
                [x1, y1, z1],
                [x1, y1, z0],
                [x0, y1, z0],
            ],
            [0, 1, 0],
            2,
        ),
        quadMesh(
            [
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            [0, 0, 1],
            2,
        ),
        quadMesh(
            [
                [x1, y0, z0],
                [x0, y0, z0],
                [x0, y1, z0],
                [x1, y1, z0],
            ],
            [0, 0, -1],
            2,
        ),
        quadMesh(
            [
                [x1, y0, z1],
                [x1, y0, z0],
                [x1, y1, z0],
                [x1, y1, z1],
            ],
            [1, 0, 0],
            2,
        ),
        quadMesh(
            [
                [x0, y0, z0],
                [x0, y0, z1],
                [x0, y1, z1],
                [x0, y1, z0],
            ],
            [-1, 0, 0],
            2,
        ),
    ];
    const albedos: Vector3[] = [
        [0.6, 0.6, 0.6],
        [0.2, 0.5, 0.2],
        [0.3, 0.3, 0.7],
    ];
    const materials = albedos.map((albedo) => ({
        basic: { baseColor: new float4(albedo[0], albedo[1], albedo[2], 1), specular: new float4(0, 0.6, 0, 0) },
    }));
    const scene = new Scene(device, [floor, emitterMesh, ...occluder], materials, [
        { type: LightType.Directional, dirW: new float3(0.4, -1, 0.3), intensity: new float3(3, 3, 3) },
    ]);
    setPose(scene, kPoseA);
    return scene;
}

/** A dense surface emitter: 1500 particles per second living 0.8 s, slow launch along the normals. */
const kSurfaceEmitter: Readonly<Record<string, unknown>> = {
    shape: "MeshSurface",
    instance: kEmitterInstance,
    seed: 21,
    rate: 1500,
    lifetime: 0.8,
    lifetimeVariation: 0.5,
    speed: 0.4,
    speedVariation: 0.3,
    spreadAngle: 35,
    gravity: [0, -0.5, 0],
    wind: [0.3, 0, 0.1],
    drag: 0.8,
    turbulence: 0.02,
    turbulenceFrequency: 2,
    time: 2.37,
    size: 0.04,
    sizeEnd: 0.02,
    softDepthFade: 0,
};

/** Reads `properties` on top of the defaults, as the pass does. */
function settingsOf(properties: Readonly<Record<string, unknown>>): { emitter: ParticleEmitterSettings; sprite: ParticleSpriteSettings } {
    const reader = new PropertyReader("ParticleEmitterBindings", new Properties(properties as never));
    const emitter = readParticleEmitterSettings(reader, kDefaultParticleEmitter);
    const sprite = readParticleSpriteSettings(reader, kDefaultParticleSprite);
    reader.rejectUnknown();
    return { emitter, sprite };
}

/** G-buffer + the pass "P" + DepthComposite "C" (additive) over the G-buffer albedo. */
function emitterGraph(device: Device, scene: Scene, properties: Readonly<Record<string, unknown>>): RenderGraph {
    const passes: PassDecl[] = [
        ["ParticleEmitterBindings", "P", { ...properties }],
        ["DepthComposite", "C", { alphaMode: "additive" }],
    ];
    return buildGraph(
        device,
        scene,
        passes,
        [
            ["G.posW", "P.posW"],
            ["G.diffuseOpacity", "C.src"],
            ["G.posW", "C.posW"],
            ["P.color", "C.layer"],
            ["P.depth", "C.layerDepth"],
        ],
        [...kLayerOutputs, "C.dst", "G.diffuseOpacity"],
        kSize,
        kSize,
    );
}

/** A prepared scene (G-buffer shows it) for single-frame renders. */
async function preparedScene(device: Device): Promise<Scene> {
    const scene = emitterScene(device);
    await warmUp(device, scene);
    scene.camera.resetHistory();
    return scene;
}

async function readRecordBits(device: Device, buffer: Buffer): Promise<Uint32Array> {
    const raw = await device.renderContext.readBuffer(buffer);
    return new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

/** One rendered frame: layer, records and the pass. */
interface Frame {
    readonly color: Float32Array;
    readonly depth: Float32Array;
    readonly posW: Float32Array;
    readonly recordBits: Uint32Array;
    readonly records: ParticleRecordData[];
    readonly pass: ParticleEmitterBindings;
    readonly graph: RenderGraph;
}

async function renderFrame(device: Device, scene: Scene, properties: Readonly<Record<string, unknown>>): Promise<Frame> {
    const graph = emitterGraph(device, scene, properties);
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const pass = graph.getPass("P") as unknown as ParticleEmitterBindings;
    const color = await read(device, graph.getOutput("P.color")!);
    const depth = await read(device, graph.getOutput("P.depth")!);
    const posW = await read(device, graph.getOutput("G.posW")!);
    const recordBits = await readRecordBits(device, pass.records!);
    return { color, depth, posW, recordBits, records: decodeParticleRecords(recordBits, pass.slotCount), pass, graph };
}

function distance3(a: readonly number[], b: readonly number[]): number {
    return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

/** Compares GPU records with the CPU reference; returns counts for the log and the assertions. */
function compareRecords(gpu: ParticleRecordData[], emitter: ParticleEmitterSettings, frame: EmitterFrame, triangles: EmitterTriangle[]) {
    const cpu = evaluateParticles(emitter, frame, triangles);
    let alive = 0;
    let aliveMismatch = 0;
    let off = 0;
    let birthError = 0;
    let positionError = 0;
    gpu.forEach((record, slot) => {
        const reference = cpu[slot]!;
        if (reference.slot.alive !== record.lifetime > 0) aliveMismatch++;
        if (!reference.slot.alive) return;
        alive++;
        const birth = distance3(record.birthPosition, reference.birth.position);
        const now = distance3(record.position, reference.now.position);
        if (birth > kBirthTolerance || now > kPositionTolerance || record.identity !== reference.identity) {
            off++;
            return;
        }
        birthError = Math.max(birthError, birth);
        positionError = Math.max(positionError, now);
    });
    return { slots: cpu.length, alive, aliveMismatch, off, birthError, positionError };
}

/** View depth of the scene per pixel (kNoParticleDepth on the sky), from G.posW. */
function sceneDepths(view: ParticleView, posW: Float32Array): Float64Array {
    const depths = new Float64Array(kPixelCount);
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        if (posW[pixel * 4 + 3] === 0) {
            depths[pixel] = kNoParticleDepth;
            continue;
        }
        let depth = 0;
        for (let axis = 0; axis < 3; axis++) depth += (posW[pixel * 4 + axis]! - view.cameraPosition[axis]!) * view.cameraForward[axis]!;
        depths[pixel] = depth;
    }
    return depths;
}

/** CPU splat of GPU records (coverage per pixel and the number of sprite samples hidden by the scene). */
function cpuCoverage(records: ParticleRecordData[], sprite: ParticleSpriteSettings, view: ParticleView, scene: Float64Array) {
    const coverage = new Float64Array(kPixelCount);
    let hidden = 0;
    for (const record of records) {
        const shape = particleSprite(sprite, view, record);
        if (!shape) continue;
        const [cx, cy] = shape.center;
        for (let y = Math.max(Math.floor(cy - shape.radius), 0); y <= Math.min(Math.floor(cy + shape.radius), kSize - 1); y++) {
            for (let x = Math.max(Math.floor(cx - shape.radius), 0); x <= Math.min(Math.floor(cx + shape.radius), kSize - 1); x++) {
                const normalised = Math.hypot(x + 0.5 - cx, y + 0.5 - cy) / shape.radius;
                if (normalised >= 1) continue;
                const surface = scene[y * kSize + x]!;
                const visibility =
                    sprite.softDepthFade > 0
                        ? Math.min(Math.max((surface - shape.depth) / sprite.softDepthFade, 0), 1)
                        : shape.depth < surface
                          ? 1
                          : 0;
                if (visibility < 1) hidden++;
                const falloff = 1 - normalised * normalised;
                const fixed = Math.floor(shape.peakWeight * falloff * falloff * visibility * kSplatFixedPointScale + 0.5);
                if (fixed > 0) coverage[y * kSize + x]! += fixed / kSplatFixedPointScale;
            }
        }
    }
    return { alpha: coverage.map((value) => Math.min(value, 1)), hidden };
}

function sameFrame(a: Frame, b: Frame): boolean {
    return (
        bitwiseEqual(a.color, b.color) &&
        bitwiseEqual(a.depth, b.depth) &&
        a.recordBits.every((value, index) => value === b.recordBits[index])
    );
}

gpuTest("ParticleEmitterBindings.surfaceEmissionMatchesCpu", async ({ device }) => {
    const scene = await preparedScene(device);
    const { emitter } = settingsOf(kSurfaceEmitter);
    const frame = await renderFrame(device, scene, kSurfaceEmitter);
    // Area prefix sums of the instance's world-space triangles.
    const cdfBits = await readRecordBits(device, frame.pass.triangleCdf!);
    const gpuCdf = new Float32Array(cdfBits.buffer, cdfBits.byteOffset, kLocalTriangles.length);
    const cpuCdf = surfaceCdf(kWorldTriangles);
    const cdfError = Math.max(...cpuCdf.map((value, index) => Math.abs(gpuCdf[index]! / value - 1)));
    const result = compareRecords(frame.records, emitter, kEmitterFrame, kWorldTriangles);
    // Area weighting: births per triangle against the area shares (barycentric test in the local frame).
    const counts = [0, 0, 0];
    let offSurface = 0;
    for (const record of frame.records) {
        if (!(record.lifetime > 0)) continue;
        const local = toLocal(record.birthPosition);
        if (Math.abs(local[2]) > kBirthTolerance) offSurface++;
        const triangle = kLocalTriangles.findIndex((corners) => insideTriangle(local, corners));
        if (triangle < 0) offSurface++;
        else counts[triangle]!++;
    }
    const total = counts.reduce((sum, count) => sum + count, 0);
    const shares = counts.map((count) => count / total);
    const areaShares = [cpuCdf[0]!, cpuCdf[1]! - cpuCdf[0]!, cpuCdf[2]! - cpuCdf[1]!].map((area) => area / cpuCdf[2]!);
    log(
        `ParticleEmitterBindings surface: cdf error ${cdfError.toExponential(2)}; ${result.alive}/${result.slots} alive, ` +
            `alive mismatches ${result.aliveMismatch}, off-reference ${result.off}, max birth error ${result.birthError.toExponential(2)}, ` +
            `max position error ${result.positionError.toExponential(2)}; off surface ${offSurface}; shares ${shares.map((s) => s.toFixed(4))} ` +
            `vs areas ${areaShares.map((s) => s.toFixed(4))}`,
    );
    expectEq(cdfError <= kCdfTolerance, true, "GPU triangle area prefix sums = CPU");
    expectEq(result.alive > 500, true, "control: many particles alive");
    expectEq(
        result.aliveMismatch + result.off <= kOffShare * result.alive,
        true,
        "the same slots alive; births and positions = CPU reference",
    );
    expectEq(offSurface, 0, "every birth lies on one of the instance's triangles");
    // Binomial standard deviation at ~1000 samples is at most 0.016: allow 0.05.
    expectEq(
        shares.every((share, index) => Math.abs(share - areaShares[index]!) < 0.05),
        true,
        "births per triangle follow the world-space areas",
    );
});

/** World point to the emitter mesh's local frame (inverse of the rigid kEmitterRows). */
function toLocal(world: Vector3): Vector3 {
    const offset = [world[0] - kEmitterRows[0]![3]!, world[1] - kEmitterRows[1]![3]!, world[2] - kEmitterRows[2]![3]!];
    return [0, 1, 2].map((column) => offset.reduce((sum, value, row) => sum + kEmitterRows[row]![column]! * value, 0)) as Vector3;
}

/** Point-in-triangle test in the local plane z = 0 (barycentrics with a float32 margin). */
function insideTriangle(point: Vector3, [a, b, c]: EmitterTriangle): boolean {
    const margin = 1e-4;
    const denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
    const first = ((b[1] - c[1]) * (point[0] - c[0]) + (c[0] - b[0]) * (point[1] - c[1])) / denominator;
    const second = ((c[1] - a[1]) * (point[0] - c[0]) + (a[0] - c[0]) * (point[1] - c[1])) / denominator;
    return first >= -margin && second >= -margin && 1 - first - second >= -margin;
}

gpuTest("ParticleEmitterBindings.pointBoxAndNodeEmissionMatchCpu", async ({ device }) => {
    const scene = await preparedScene(device);
    const cases: { name: string; properties: Record<string, unknown>; frame: EmitterFrame }[] = [
        {
            name: "box",
            properties: { shape: "Box", position: [0, 0.8, 0], boxHalfExtent: [0.6, 0.2, 0.4], rate: 400, lifetime: 1.5, spreadAngle: 90 },
            frame: [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
            ],
        },
        {
            name: "node-bound point with bursts",
            properties: {
                shape: "Point",
                instance: kEmitterInstance,
                position: [0.5, 0.3, 0],
                axis: [0, 0, 1],
                rate: 100,
                burstTimes: [1.0, 2.0],
                burstCount: 64,
                spreadAngle: 50,
                turbulence: 0.05,
            },
            frame: kEmitterFrame,
        },
    ];
    let allMatch = true;
    const lines: string[] = [];
    for (const { name, properties, frame } of cases) {
        const merged = { ...properties, seed: 8, time: 2.21, gravity: [0, -1, 0], drag: 0.3, wind: [0.2, 0, 0] };
        const { emitter } = settingsOf(merged);
        const gpu = await renderFrame(device, scene, merged);
        const result = compareRecords(gpu.records, emitter, frame, []);
        allMatch &&= result.alive > 100 && result.aliveMismatch === 0 && result.off === 0;
        lines.push(
            `${name}: ${result.alive}/${result.slots} alive, mismatches ${result.aliveMismatch}, off ${result.off}, ` +
                `max birth error ${result.birthError.toExponential(2)}, max position error ${result.positionError.toExponential(2)}`,
        );
    }
    log(`ParticleEmitterBindings point/box/node: ${lines.join("; ")}`);
    expectEq(allMatch, true, "box and node-bound point emission = CPU reference (node frame = the instance's world matrix)");
});

gpuTest("ParticleEmitterBindings.seededDeterminism", async ({ device }) => {
    const scene = await preparedScene(device);
    const properties = { ...kSurfaceEmitter, burstTimes: [2.0, 2.2], burstSeeds: [5, 6], burstCount: 128, softDepthFade: 0.1 };
    const first = await renderFrame(device, scene, properties);
    const second = await renderFrame(device, scene, properties);
    const otherSeed = await renderFrame(device, scene, { ...properties, seed: 22 });
    const otherBurst = await renderFrame(device, scene, { ...properties, burstSeeds: [5, 7] });
    // Re-seeding burst 1 (event 2) changes exactly its slots' records, bit for bit nothing else.
    const words = 16;
    let unexpected = 0;
    let changed = 0;
    first.records.forEach((record, slot) => {
        const same = first.recordBits
            .subarray(slot * words, slot * words + words)
            .every((value, index) => value === otherBurst.recordBits[slot * words + index]);
        const inEvent = slot >= first.records.length - 128;
        if (inEvent && !same) changed++;
        if (!inEvent && !same) unexpected++;
        if (inEvent && record.lifetime > 0 && record.event !== 2) unexpected++;
    });
    const lit = first.color.filter((value, index) => index % 4 === 3 && value > 0).length;
    log(
        `ParticleEmitterBindings seeds: fresh graphs bitwise ${sameFrame(first, second)}; lit px ${lit}; other seed differs ${!sameFrame(first, otherSeed)}; ` +
            `burst re-seed changed ${changed}/128 event slots, other slots changed ${unexpected}`,
    );
    expectEq(lit > 300, true, "control: the layer shows particles");
    expectEq(sameFrame(first, second), true, "two fresh graphs give the same records and layer bit for bit");
    expectEq(sameFrame(first, otherSeed), false, "another seed gives other particles");
    expectEq(changed > 100 && unexpected === 0, true, "a burst's own seed changes only that burst's particles");
});

gpuTest("ParticleEmitterBindings.timeEvaluationIsHistoryFree", async ({ device }) => {
    const scene = await preparedScene(device);
    const time = 3.1;
    const properties = { ...kSurfaceEmitter, time, burstTimes: [2.5], burstCount: 64, softDepthFade: 0.1 };
    const directBefore = await renderFrame(device, scene, properties);
    // One graph renders t - 2, t - 1 and then t through setTime, like a clip played forwards.
    const graph = emitterGraph(device, scene, { ...properties, time: time - 2 });
    const pass = graph.getPass("P") as unknown as ParticleEmitterBindings;
    for (const earlier of [time - 2, time - 1]) {
        pass.setTime(earlier);
        graph.execute(device.renderContext);
    }
    pass.setTime(time);
    graph.execute(device.renderContext);
    const sequenced = await readFrame(device, graph);
    const directAfter = await renderFrame(device, scene, properties);
    const earlierFrame = await renderFrame(device, scene, { ...properties, time: time - 1 });
    // Equal to either direct render (see coldVsConsecutive on drivers that re-optimise a pipeline after creation).
    const equal = sameFrame(sequenced, directBefore) || sameFrame(sequenced, directAfter);
    const moved = !sameFrame(sequenced, earlierFrame);
    log(`ParticleEmitterBindings history-free time: t after t-2, t-1 = t direct ${equal}; t-1 differs ${moved}`);
    expectEq(equal && moved, true, "time t evaluates to the same bits with or without earlier frames, and other times differ");
});

gpuTest("ParticleEmitterBindings.coldVsConsecutive", async ({ device }) => {
    const scene = emitterScene(device);
    const properties = { ...kSurfaceEmitter, burstTimes: [2.0], burstCount: 64, softDepthFade: 0.1 };
    const outputs = ["C.dst", ...kLayerOutputs];
    const results = await coldVsConsecutive(device, scene, () => emitterGraph(device, scene, properties), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results) {
        log(
            `ParticleEmitterBindings cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    // The emitter keeps no history, so even without a cut the consecutive shot equals the cold one.
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("ParticleEmitterBindings.depthOcclusionAndSoftFade", async ({ device }) => {
    const scene = await preparedScene(device);
    let allMatch = true;
    const lines: string[] = [];
    for (const softDepthFade of [0, 0.15]) {
        const properties = { ...kSurfaceEmitter, softDepthFade, opacity: 0.5 };
        const { sprite } = settingsOf(properties);
        const frame = await renderFrame(device, scene, properties);
        const view = particleView(scene, kSize, kSize);
        const reference = cpuCoverage(frame.records, sprite, view, sceneDepths(view, frame.posW));
        let off = 0;
        let lit = 0;
        let worst = 0;
        for (let pixel = 0; pixel < kPixelCount; pixel++) {
            const error = Math.abs(frame.color[pixel * 4 + 3]! - reference.alpha[pixel]!);
            if (reference.alpha[pixel]! > 0) lit++;
            if (error > kCoverageTolerance) off++;
            else worst = Math.max(worst, error);
        }
        allMatch &&= lit > 300 && reference.hidden > 50 && off <= kOffShare * kPixelCount;
        lines.push(
            `fade ${softDepthFade}: lit ${lit}, hidden samples ${reference.hidden}, off ${off}, max error ${worst.toExponential(2)}`,
        );
    }
    log(`ParticleEmitterBindings depth: ${lines.join("; ")}`);
    expectEq(allMatch, true, "layer coverage = CPU splat with the (soft) depth test; the occluder hides part of the particles");
});

gpuTest("ParticleEmitterBindings.zeroCountOrOpacityIsIdentity", async ({ device }) => {
    const scene = await preparedScene(device);
    let identical = true;
    const results: string[] = [];
    for (const [name, update] of [
        ["no particles", { rate: 0, burstTimes: [], burstCount: 0 }],
        ["opacity 0", { opacity: 0 }],
    ] as const) {
        const frame = await renderFrame(device, scene, { ...kSurfaceEmitter, ...update });
        const composite = await read(device, frame.graph.getOutput("C.dst")!);
        const source = await read(device, frame.graph.getOutput("G.diffuseOpacity")!);
        const empty = frame.color.every((value) => value === 0);
        const noDepth = frame.depth.every((value, index) => index % 4 !== 0 || value === Math.fround(kNoParticleDepth));
        const same = bitwiseEqual(composite, source);
        identical &&= empty && noDepth && same;
        results.push(`${name}: empty ${empty}, no depth ${noDepth}, composite = src ${same}`);
    }
    log(`ParticleEmitterBindings identity: ${results.join("; ")}`);
    expectEq(identical, true, "no particles or opacity 0: empty layer, DepthComposite output = scene colour bit for bit");
});

gpuTest("ParticleEmitterBindings.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new ParticleEmitterBindings(device, new Properties({ ...kSurfaceEmitter } as never));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { time: -0.1 },
        { time: Number.NaN },
        { seed: -1 },
        { shape: "Mesh" },
        { shape: 1 },
        { instance: -2 },
        { shape: "MeshSurface", instance: -1 },
        { axis: [0, 0, 0] },
        { rate: 10000, lifetime: 100 },
        { burstTimes: [1, 2], burstSeeds: [3] },
        { burstTimes: [1, 2, 3, 4, 5, 6, 7, 8, 9] },
        { colour: [2, 1, 1] },
        { fadeIn: 0.7, fadeOut: 0.7 },
        { maxSpriteRadius: 100 },
        { gravity: "down" },
        { emitterRate: 5 },
        // A valid change in the same update must not be applied either.
        { opacity: 0.3, drag: -1 },
    ];
    let rejectedAll = true;
    let unchanged = true;
    for (const update of invalidUpdates) {
        rejectedAll &&= throws(() => pass.setProperties(new Properties(update as never)));
        unchanged &&= JSON.stringify(pass.getProperties().toJSON()) === before;
    }
    const timeRejected = throws(() => pass.setTime(-1));
    pass.setProperties(pass.getProperties());
    const roundTrip = JSON.stringify(pass.getProperties().toJSON()) === before;
    // A binding to an instance the scene does not have is reported when the frame is evaluated.
    const scene = await preparedScene(device);
    const graph = emitterGraph(device, scene, { ...kSurfaceEmitter, instance: 40 });
    const badInstance = throws(() => graph.execute(device.renderContext));
    log(
        `ParticleEmitterBindings atomic: rejected all ${rejectedAll}, unchanged ${unchanged}, setTime(-1) rejected ${timeRejected}, ` +
            `round trip ${roundTrip}, out-of-range instance rejected ${badInstance}`,
    );
    expectEq(rejectedAll && unchanged && timeRejected, true, "every invalid update throws and leaves the settings unchanged");
    expectEq(roundTrip, true, "getProperties round-trips through setProperties");
    expectEq(badInstance, true, "an emitter bound to a missing instance throws at execute");
    expectEq(particleSlotCount(pass.emitter), particleSlotCount(settingsOf(kSurfaceEmitter).emitter), "slot count unchanged");
});

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}
