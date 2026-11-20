/**
 * GraphicSmokeFire GPU tests on the stylize test scene (floor + two boxes). Particles come from the emitter-binding hook
 * (its records are tested in particle-emitter-bindings.gpu.test.ts); here the expected layer is a float64 CPU raster of
 * the puff model (GraphicSmokeFireModel.ts) driven by the GPU records: projection, scalloped silhouette, sphere-impostor
 * depth, the per-pixel nearest-puff choice (lowest slot on ties), the scene depth test and the flat fills. Stated
 * bounds: colour and coverage within 1e-4 on at least 99.5% of the pixels (pixels where float32 puts a sample on the
 * other side of a silhouette, band or depth tie); depth within 1e-4 relative on the same pixels.
 * Determinism: no history, so fresh graphs, other render orders and other shots give the same bits.
 */
import { Properties, type Buffer, type Device, type RenderGraph, type Scene } from "@web-falcor/falcor";
import {
    GraphicSmokeFire,
    PropertyReader,
    decodeParticleRecords,
    kDefaultFireEmitter,
    kDefaultGraphicPuff,
    kNoParticleDepth,
    particleToPixel,
    particleView,
    particleViewDepth,
    puffCoverage,
    puffDepth,
    puffFill,
    puffFillColour,
    puffShape,
    readGraphicPuffSettings,
    readParticleEmitterSettings,
    scallopBoundary,
    type GraphicPuffSettings,
    type ParticleRecordData,
    type ParticleView,
    type Vector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, makeScene, read, type PassDecl } from "./stylize-helpers.js";

const kPixelCount = kSize * kSize;
const kTolerance = 1e-4;
const kOffShare = 0.005;
// Mirrors kMinimumPuffRadius in GraphicSmokeFire.cs.slang.
const kMinimumPuffRadius = 0.75;
const kSky: Vector3 = [0.3, 0.35, 0.45];
const kLayerOutputs = ["F.color", "F.depth"];

/** A fire rising beside box B, partly behind it, with a burst of extra puffs; continuous time (no drawing hold). */
const kFire: Readonly<Record<string, unknown>> = {
    position: [-0.7, 0.2, -1.6],
    seed: 9,
    rate: 25,
    burstTimes: [2.0],
    burstCount: 10,
    time: 2.6,
    sizeStart: 0.25,
    sizeEnd: 0.6,
    drawingRate: 0,
};

function puffOf(properties: Readonly<Record<string, unknown>>): GraphicPuffSettings {
    const reader = new PropertyReader("GraphicSmokeFire", new Properties(properties as never));
    readParticleEmitterSettings(reader, kDefaultFireEmitter);
    const puff = readGraphicPuffSettings(reader, kDefaultGraphicPuff);
    reader.rejectUnknown();
    return puff;
}

/** G-buffer + the pass "F" + DepthComposite "C" (premultiplied: the puffs are opaque drawn shapes). */
function fireGraph(device: Device, scene: Scene, properties: Readonly<Record<string, unknown>>, connectPosW = true): RenderGraph {
    const passes: PassDecl[] = [
        ["GraphicSmokeFire", "F", { ...properties }],
        ["DepthComposite", "C", { alphaMode: "premultiplied" }],
    ];
    const edges: [string, string][] = [
        ["G.diffuseOpacity", "C.src"],
        ["G.posW", "C.posW"],
        ["F.color", "C.layer"],
        ["F.depth", "C.layerDepth"],
    ];
    if (connectPosW) edges.push(["G.posW", "F.posW"]);
    return buildGraph(device, scene, passes, edges, [...kLayerOutputs, "C.dst", "G.diffuseOpacity"], kSize, kSize);
}

async function preparedScene(device: Device): Promise<Scene> {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    scene.camera.resetHistory();
    return scene;
}

interface Frame {
    readonly color: Float32Array;
    readonly depth: Float32Array;
    readonly posW: Float32Array;
    readonly records: ParticleRecordData[];
    readonly graph: RenderGraph;
}

async function readRecordBits(device: Device, buffer: Buffer): Promise<Uint32Array> {
    const raw = await device.renderContext.readBuffer(buffer);
    return new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const pass = graph.getPass("F") as unknown as GraphicSmokeFire;
    return {
        color: await read(device, graph.getOutput("F.color")!),
        depth: await read(device, graph.getOutput("F.depth")!),
        posW: await read(device, graph.getOutput("G.posW")!),
        records: decodeParticleRecords(await readRecordBits(device, pass.records!), pass.slotCount),
        graph,
    };
}

async function renderFrame(
    device: Device,
    scene: Scene,
    properties: Readonly<Record<string, unknown>>,
    connectPosW = true,
): Promise<Frame> {
    const graph = fireGraph(device, scene, properties, connectPosW);
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

function sameFrame(a: Frame, b: Frame): boolean {
    return bitwiseEqual(a.color, b.color) && bitwiseEqual(a.depth, b.depth);
}

/** A puff projected on the CPU (mirrors projectPuff), or null when culled. */
interface CpuPuff {
    readonly slot: number;
    readonly center: [number, number];
    readonly centerDepth: number;
    readonly radius: number;
    readonly worldRadius: number;
    readonly lobes: number;
    readonly phase: number;
    readonly life: number;
}

function projectPuff(settings: GraphicPuffSettings, view: ParticleView, record: ParticleRecordData, slot: number): CpuPuff | null {
    if (!(record.lifetime > 0)) return null;
    const shape = puffShape(settings, record.identity, record.age, record.lifetime);
    const centerDepth = particleViewDepth(view, record.position);
    if (centerDepth - shape.worldRadius < settings.near) return null;
    const center = particleToPixel(view, record.position);
    const radius = Math.min(Math.max((shape.worldRadius * view.focalPixels) / centerDepth, kMinimumPuffRadius), settings.maxRadius);
    const margin = radius + 1;
    if (center[0] < -margin || center[1] < -margin || center[0] > view.width + margin || center[1] > view.height + margin) return null;
    return { slot, center, centerDepth, radius, worldRadius: shape.worldRadius, lobes: shape.lobes, phase: shape.phase, life: shape.life };
}

/** CPU layer: nearest puff per pixel (lowest slot on ties), scene depth test, fills (rgba, depth per pixel). */
function cpuLayer(settings: GraphicPuffSettings, view: ParticleView, records: ParticleRecordData[], scene: Float64Array) {
    const best = new Float64Array(kPixelCount).fill(Infinity);
    const winner = new Int32Array(kPixelCount).fill(-1);
    const colour = new Float64Array(kPixelCount * 4);
    let hidden = 0;
    const puffs = records.map((record, slot) => projectPuff(settings, view, record, slot)).filter((puff): puff is CpuPuff => puff !== null);
    for (const puff of puffs) {
        const reach = puff.radius + 0.5;
        for (let y = Math.max(Math.floor(puff.center[1] - reach), 0); y <= Math.min(Math.floor(puff.center[1] + reach), kSize - 1); y++) {
            for (
                let x = Math.max(Math.floor(puff.center[0] - reach), 0);
                x <= Math.min(Math.floor(puff.center[0] + reach), kSize - 1);
                x++
            ) {
                const dx = x + 0.5 - puff.center[0];
                const dy = y + 0.5 - puff.center[1];
                const distance = Math.hypot(dx, dy);
                const boundary = scallopBoundary(puff.radius, settings.scallop, puff.lobes, puff.phase, Math.atan2(dy, dx));
                const coverage = puffCoverage(boundary, distance);
                if (coverage <= 0) continue;
                const depth = Math.fround(puffDepth(puff.centerDepth, puff.worldRadius, distance / boundary));
                const pixel = y * kSize + x;
                if (!(depth < scene[pixel]!)) {
                    hidden++;
                    continue;
                }
                if (depth < best[pixel]! || (depth === best[pixel]! && puff.slot < winner[pixel]!)) {
                    best[pixel] = depth;
                    winner[pixel] = puff.slot;
                    const fill = puffFillColour(settings, puffFill(settings, puff.life, boundary, distance));
                    const alpha = coverage * settings.opacity;
                    colour.set([fill[0] * alpha, fill[1] * alpha, fill[2] * alpha, alpha], pixel * 4);
                }
            }
        }
    }
    return { colour, depth: best, hidden, puffs: puffs.length };
}

function sceneDepths(view: ParticleView, posW: Float32Array | null): Float64Array {
    const depths = new Float64Array(kPixelCount).fill(kNoParticleDepth);
    if (!posW) return depths;
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        if (posW[pixel * 4 + 3] === 0) continue;
        depths[pixel] = particleViewDepth(view, [posW[pixel * 4]!, posW[pixel * 4 + 1]!, posW[pixel * 4 + 2]!]);
    }
    return depths;
}

/** Compares a frame with the CPU layer; returns counts for the log and the assertions. */
function compareWithCpu(frame: Frame, scene: Scene, properties: Readonly<Record<string, unknown>>, connectPosW = true) {
    const settings = puffOf(properties);
    const view = particleView(scene, kSize, kSize);
    const expected = cpuLayer(settings, view, frame.records, sceneDepths(view, connectPosW ? frame.posW : null));
    let off = 0;
    let lit = 0;
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        const channels = [0, 1, 2, 3].map((channel) => Math.abs(frame.color[pixel * 4 + channel]! - expected.colour[pixel * 4 + channel]!));
        const cpuDepth = expected.depth[pixel]!;
        const gpuDepth = frame.depth[pixel * 4]!;
        const depthOk = Number.isFinite(cpuDepth)
            ? Math.abs(gpuDepth - cpuDepth) <= kTolerance * cpuDepth
            : gpuDepth === Math.fround(kNoParticleDepth);
        if (expected.colour[pixel * 4 + 3]! > 0) lit++;
        if (Math.max(...channels) > kTolerance || !depthOk) off++;
    }
    return { off, lit, hidden: expected.hidden, puffs: expected.puffs };
}

gpuTest("GraphicSmokeFire.silhouettesFillsAndOcclusionMatchCpu", async ({ device }) => {
    const scene = await preparedScene(device);
    const frame = await renderFrame(device, scene, kFire);
    const result = compareWithCpu(frame, scene, kFire);
    log(`GraphicSmokeFire layer: puffs ${result.puffs}, lit px ${result.lit}, hidden samples ${result.hidden}, off ${result.off}`);
    expectEq(result.puffs > 20 && result.lit > 500, true, "control: many puffs on screen");
    expectEq(result.hidden > 50, true, "control: box B hides part of the fire");
    expectEq(
        result.off <= kOffShare * kPixelCount,
        true,
        "layer colour, coverage and depth = CPU raster (nearest puff wins, scene depth test)",
    );
});

gpuTest("GraphicSmokeFire.scallopedSilhouetteHasItsLobes", async ({ device }) => {
    const scene = await preparedScene(device);
    // One large puff in front of the sky: 7 lobes, cusps at 35% of the radius.
    const single = {
        ...kFire,
        rate: 0,
        burstTimes: [1.0],
        burstCount: 1,
        speed: 0,
        gravity: [0, 0, 0],
        wind: [0, 0, 0],
        turbulence: 0,
        position: [0.2, 1.8, 0.6],
        boxHalfExtent: [0, 0, 0],
        time: 1.5,
        lobesMin: 7,
        lobesMax: 7,
        scallop: 0.35,
        sizeStart: 1.4,
        sizeEnd: 1.4,
        sizeVariation: 0,
    };
    const frame = await renderFrame(device, scene, single, false);
    const result = compareWithCpu(frame, scene, single, false);
    // Boundary radius per angle from the GPU coverage: the outermost pixel along each ray with coverage >= 0.5.
    const view = particleView(scene, kSize, kSize);
    const center = particleToPixel(view, frame.records.find((record) => record.lifetime > 0)!.position);
    const angles = 720;
    const profile = Array.from({ length: angles }, (_, index) => {
        const theta = (2 * Math.PI * index) / angles;
        let boundary = 0;
        for (let radius = 0; radius < kSize; radius += 0.25) {
            const x = Math.floor(center[0] + radius * Math.cos(theta));
            const y = Math.floor(center[1] + radius * Math.sin(theta));
            if (x < 0 || y < 0 || x >= kSize || y >= kSize) break;
            if (frame.color[(y * kSize + x) * 4 + 3]! >= 0.5) boundary = radius;
        }
        return boundary;
    });
    // Lobes = upward crossings of the mean by the profile smoothed over +/-10 degrees (pixel steps make spurious maxima).
    const smoothed = profile.map((_, index) => {
        let sum = 0;
        for (let offset = -20; offset <= 20; offset++) sum += profile[(index + offset + angles) % angles]!;
        return sum / 41;
    });
    const mean = smoothed.reduce((total, value) => total + value, 0) / angles;
    const maxima = smoothed.filter((value, index) => value >= mean && smoothed[(index + angles - 1) % angles]! < mean).length;
    const ratio = Math.min(...profile) / Math.max(...profile);
    log(
        `GraphicSmokeFire silhouette: off ${result.off}, lobes found ${maxima}, min/max boundary ${ratio.toFixed(3)} (expected ${(1 - 0.35).toFixed(3)})`,
    );
    expectEq(result.off <= kOffShare * kPixelCount, true, "single puff = CPU raster");
    expectEq(maxima, 7, "the silhouette has seven lobes");
    expectEq(Math.abs(ratio - 0.65) < 0.06, true, "cusps reach in to 1 - scallop of the radius");
});

gpuTest("GraphicSmokeFire.drawingsHoldOnTwos", async ({ device }) => {
    const scene = await preparedScene(device);
    const onTwos = { ...kFire, drawingRate: 12 };
    // 2.51 s and 2.58 s show drawing 30 (2.5 s); 2.59 s shows drawing 31.
    const first = await renderFrame(device, scene, { ...onTwos, time: 2.51 });
    const held = await renderFrame(device, scene, { ...onTwos, time: 2.58 });
    const next = await renderFrame(device, scene, { ...onTwos, time: 2.59 });
    const continuousA = await renderFrame(device, scene, { ...kFire, time: 2.51 });
    const continuousB = await renderFrame(device, scene, { ...kFire, time: 2.58 });
    log(
        `GraphicSmokeFire drawings: held ${sameFrame(first, held)}, next drawing differs ${!sameFrame(held, next)}, ` +
            `continuous differs ${!sameFrame(continuousA, continuousB)}`,
    );
    expectEq(sameFrame(first, held), true, "times within one drawing give the same layer bit for bit");
    expectEq(sameFrame(held, next), false, "the next drawing differs");
    expectEq(sameFrame(continuousA, continuousB), false, "control: without drawing hold the layer moves");
});

gpuTest("GraphicSmokeFire.seededDeterminismAndHistoryFreeTime", async ({ device }) => {
    const scene = await preparedScene(device);
    const time = kFire["time"] as number;
    const first = await renderFrame(device, scene, kFire);
    const second = await renderFrame(device, scene, kFire);
    const otherSeed = await renderFrame(device, scene, { ...kFire, seed: 10 });
    const graph = fireGraph(device, scene, { ...kFire, time: time - 1 });
    const pass = graph.getPass("F") as unknown as GraphicSmokeFire;
    for (const earlier of [time - 1, time - 0.5]) {
        pass.setTime(earlier);
        graph.execute(device.renderContext);
    }
    pass.setTime(time);
    graph.execute(device.renderContext);
    const sequenced = await readFrame(device, graph);
    const historyFree = sameFrame(sequenced, first) || sameFrame(sequenced, second);
    log(
        `GraphicSmokeFire seeds: fresh graphs bitwise ${sameFrame(first, second)}; other seed differs ${!sameFrame(first, otherSeed)}; ` +
            `t after earlier times = t direct ${historyFree}`,
    );
    expectEq(sameFrame(first, second), true, "two fresh graphs give the same layer bit for bit (order-independent nearest puff)");
    expectEq(sameFrame(first, otherSeed), false, "another seed gives other puffs");
    expectEq(historyFree, true, "time t evaluates to the same bits with or without earlier frames");
});

gpuTest("GraphicSmokeFire.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device, kSky);
    const properties = { ...kFire, drawingRate: 12 };
    const outputs = ["C.dst", ...kLayerOutputs];
    const results = await coldVsConsecutive(device, scene, () => fireGraph(device, scene, properties), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results) {
        log(
            `GraphicSmokeFire cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("GraphicSmokeFire.zeroCountOrOpacityIsIdentity", async ({ device }) => {
    const scene = await preparedScene(device);
    let identical = true;
    const results: string[] = [];
    for (const [name, update] of [
        ["no particles", { rate: 0, burstCount: 0 }],
        ["opacity 0", { opacity: 0 }],
    ] as const) {
        const frame = await renderFrame(device, scene, { ...kFire, ...update });
        const composite = await read(device, frame.graph.getOutput("C.dst")!);
        const source = await read(device, frame.graph.getOutput("G.diffuseOpacity")!);
        const empty = frame.color.every((value) => value === 0);
        const noDepth = frame.depth.every((value, index) => index % 4 !== 0 || value === Math.fround(kNoParticleDepth));
        const same = bitwiseEqual(composite, source);
        identical &&= empty && noDepth && same;
        results.push(`${name}: empty ${empty}, no depth ${noDepth}, composite = src ${same}`);
    }
    log(`GraphicSmokeFire identity: ${results.join("; ")}`);
    expectEq(identical, true, "no particles or opacity 0: empty layer, DepthComposite output = scene colour bit for bit");
});

gpuTest("GraphicSmokeFire.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new GraphicSmokeFire(device, new Properties({ ...kFire } as never));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { lobesMin: 2 },
        { lobesMin: 10, lobesMax: 8 },
        { scallop: -0.1 },
        { outlineColour: [0, 0] },
        { drawingRate: 100 },
        { maxRadius: 0 },
        { shape: "Cone" },
        { glyph: "boom" },
        // A valid change in the same update must not be applied either.
        { spin: 2, opacity: 2 },
    ];
    let rejectedAll = true;
    let unchanged = true;
    for (const update of invalidUpdates) {
        rejectedAll &&= throws(() => pass.setProperties(new Properties(update as never)));
        unchanged &&= JSON.stringify(pass.getProperties().toJSON()) === before;
    }
    pass.setProperties(pass.getProperties());
    const roundTrip = JSON.stringify(pass.getProperties().toJSON()) === before;
    log(`GraphicSmokeFire atomic: rejected all ${rejectedAll}, unchanged ${unchanged}, round trip ${roundTrip}`);
    expectEq(rejectedAll && unchanged, true, "every invalid update throws and leaves the settings unchanged");
    expectEq(roundTrip, true, "getProperties round-trips through setProperties");
});

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}
