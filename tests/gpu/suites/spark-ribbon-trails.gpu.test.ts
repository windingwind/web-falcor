/**
 * SparkRibbonTrails GPU tests on the stylize test scene (floor + two boxes). Particles come from the emitter-binding
 * hook (its records are tested in particle-emitter-bindings.gpu.test.ts); here the expected layer is a float64 CPU
 * raster of the trail model (SparkRibbonTrailsModel.ts) driven by the GPU records: trajectory samples from
 * particleMotion, the same segment ownership and exposure weights, the collision search findCollisionAge against the
 * scene depth read back from G.posW, embers, and the depth test. Stated bounds:
 *  - layer coverage within 2e-4 of the CPU raster on at least 99.5% of the pixels (pixels where a float32 sample or a
 *    collision lands on the other side of a pixel or depth boundary);
 *  - a spark's total coverage within 3% of a still spark's for every shutter (exposure integration; the caps of a
 *    curved trail and the half-open segment ownership at bends account for the rest).
 * Determinism: no history, so fresh graphs, other render orders and other shots give the same bits.
 */
import { Properties, type Buffer, type Device, type RenderGraph, type Scene } from "@web-falcor/falcor";
import {
    PropertyReader,
    SparkRibbonTrails,
    decodeParticleRecords,
    emberFade,
    findCollisionAge,
    kDefaultSparkEmitter,
    kDefaultSparkTrail,
    kMinimumTrailRadius,
    kNoParticleDepth,
    kSplatFixedPointScale,
    kStillTrailPixels,
    particleMotion,
    particleToPixel,
    particleView,
    particleViewDepth,
    readParticleEmitterSettings,
    readSparkTrailSettings,
    trailNormalisation,
    type ParticleEmitterSettings,
    type ParticleRecordData,
    type ParticleView,
    type SparkTrailSettings,
    type Vector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, makeScene, read, type PassDecl } from "./stylize-helpers.js";

const kPixelCount = kSize * kSize;
const kCoverageTolerance = 2e-4;
const kOffShare = 0.005;
const kExposureTolerance = 0.03;
const kSky: Vector3 = [0.3, 0.35, 0.45];
const kLayerOutputs = ["S.color", "S.depth"];
// Mirrors kMinimumSegmentPixels in SparkRibbonTrails.cs.slang.
const kMinimumSegmentPixels = 1e-3;

/**
 * A burst of 120 sparks fired upwards from behind box B (as seen from the camera), observed 0.2 s after the burst with a
 * 0.04 s exposure: curved trails rising out from behind box B, partly hidden by it. No collision. The sparks are 8 cm wide so their ribbons are
 * about a pixel wide at this distance (real sparks are sub-pixel and drawn at the minimum radius).
 */
const kFountain: Readonly<Record<string, unknown>> = {
    shape: "Point",
    position: [-0.1, 1.3, -1.9],
    axis: [0.3, 1, 0.2],
    spreadAngle: 55,
    speed: 4,
    speedVariation: 0.3,
    rate: 0,
    burstTimes: [1.0],
    burstCount: 120,
    lifetime: 2,
    lifetimeVariation: 0,
    gravity: [0, -9.81, 0],
    drag: 0.4,
    seed: 3,
    time: 1.2,
    shutter: 0.04,
    trailSamples: 12,
    width: 0.08,
    collide: false,
    softDepthFade: 0,
};

/**
 * Sparks fired down onto the floor in front of the boxes: they hit it 0.25-0.35 s after the burst, so 0.32 s after it
 * some trails end at the floor, the earlier impacts glow as embers and the slowest sparks are still in the air.
 */
const kImpact: Readonly<Record<string, unknown>> = {
    ...kFountain,
    position: [0, 1.1, 1],
    axis: [0.2, -1, 0.1],
    spreadAngle: 25,
    speed: 2.5,
    time: 1.32,
    collide: true,
    collisionSteps: 48,
    collisionThickness: 0.3,
    emberLifetime: 1,
    emberSize: 0.06,
    emberLift: 0.02,
};

function settingsOf(properties: Readonly<Record<string, unknown>>): { emitter: ParticleEmitterSettings; trail: SparkTrailSettings } {
    const reader = new PropertyReader("SparkRibbonTrails", new Properties(properties as never));
    const emitter = readParticleEmitterSettings(reader, kDefaultSparkEmitter);
    const trail = readSparkTrailSettings(reader, kDefaultSparkTrail);
    reader.rejectUnknown();
    return { emitter, trail };
}

/** G-buffer + the pass "S" + DepthComposite "C" (additive). `connectPosW` false leaves the pass without scene depth. */
function sparkGraph(device: Device, scene: Scene, properties: Readonly<Record<string, unknown>>, connectPosW = true): RenderGraph {
    const passes: PassDecl[] = [
        ["SparkRibbonTrails", "S", { ...properties }],
        ["DepthComposite", "C", { alphaMode: "additive" }],
    ];
    const edges: [string, string][] = [
        ["G.diffuseOpacity", "C.src"],
        ["G.posW", "C.posW"],
        ["S.color", "C.layer"],
        ["S.depth", "C.layerDepth"],
    ];
    if (connectPosW) edges.push(["G.posW", "S.posW"]);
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
    readonly recordBits: Uint32Array;
    readonly records: ParticleRecordData[];
    readonly graph: RenderGraph;
}

async function readRecordBits(device: Device, buffer: Buffer): Promise<Uint32Array> {
    const raw = await device.renderContext.readBuffer(buffer);
    return new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const pass = graph.getPass("S") as unknown as SparkRibbonTrails;
    const recordBits = await readRecordBits(device, pass.records!);
    return {
        color: await read(device, graph.getOutput("S.color")!),
        depth: await read(device, graph.getOutput("S.depth")!),
        posW: await read(device, graph.getOutput("G.posW")!),
        recordBits,
        records: decodeParticleRecords(recordBits, pass.slotCount),
        graph,
    };
}

async function renderFrame(
    device: Device,
    scene: Scene,
    properties: Readonly<Record<string, unknown>>,
    connectPosW = true,
): Promise<Frame> {
    const graph = sparkGraph(device, scene, properties, connectPosW);
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

function sameFrame(a: Frame, b: Frame): boolean {
    return bitwiseEqual(a.color, b.color) && bitwiseEqual(a.depth, b.depth);
}

/** Scene view depth per pixel from G.posW (kNoParticleDepth on the sky), or all kNoParticleDepth without scene depth. */
function sceneDepths(view: ParticleView, posW: Float32Array | null): Float64Array {
    const depths = new Float64Array(kPixelCount).fill(kNoParticleDepth);
    if (!posW) return depths;
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        if (posW[pixel * 4 + 3] === 0) continue;
        depths[pixel] = particleViewDepth(view, [posW[pixel * 4]!, posW[pixel * 4 + 1]!, posW[pixel * 4 + 2]!]);
    }
    return depths;
}

/** CPU raster of the trail model (mirrors SparkRibbonTrails.cs.slang in float64). */
class TrailRaster {
    readonly coverage = new Float64Array(kPixelCount);
    readonly impacts: Vector3[] = [];
    hidden = 0;

    constructor(
        private readonly mEmitter: ParticleEmitterSettings,
        private readonly mTrail: SparkTrailSettings,
        private readonly mView: ParticleView,
        private readonly mScene: Float64Array,
        private readonly mCollide: boolean,
    ) {}

    spark(record: ParticleRecordData): void {
        if (!(record.lifetime > 0)) return;
        const trail = this.mTrail;
        const impact = this.mCollide
            ? findCollisionAge(record.age, trail.collisionSteps, trail.collisionThickness, (age) => this.depthBehind(record, age))
            : null;
        const start = Math.max(record.age - trail.shutter, 0);
        const end = impact === null ? record.age : Math.min(record.age, impact);
        if (end > start || (trail.shutter <= 0 && impact === null)) this.trail(record, start, end);
        if (impact !== null) {
            this.impacts.push(this.position(record, impact));
            this.ember(record, impact, record.age - impact);
        }
    }

    private position(record: ParticleRecordData, age: number): Vector3 {
        return particleMotion(
            this.mEmitter,
            { position: record.birthPosition, velocity: record.birthVelocity, triangle: -1 },
            record.identity,
            age,
        ).position;
    }

    private depthBehind(record: ParticleRecordData, age: number): number {
        const position = this.position(record, age);
        const depth = particleViewDepth(this.mView, position);
        if (depth < this.mTrail.near) return -kNoParticleDepth;
        const [x, y] = particleToPixel(this.mView, position);
        if (x < 0 || y < 0 || x >= kSize || y >= kSize) return -kNoParticleDepth;
        const surface = this.mScene[Math.floor(y) * kSize + Math.floor(x)]!;
        return surface >= kNoParticleDepth ? -kNoParticleDepth : depth - surface;
    }

    private radius(diameter: number, depth: number): { radius: number; sizeRatio: number } {
        const projected = (0.5 * diameter * this.mView.focalPixels) / depth;
        const radius = Math.min(Math.max(projected, kMinimumTrailRadius), this.mTrail.maxRadius);
        return { radius, sizeRatio: Math.min(1, (projected * projected) / (radius * radius)) };
    }

    private trail(record: ParticleRecordData, start: number, end: number): void {
        const trail = this.mTrail;
        const samples = trail.trailSamples;
        const ages = Array.from({ length: samples }, (_, index) => start + ((end - start) * index) / (samples - 1));
        const positions = ages.map((age) => this.position(record, age));
        const depths = positions.map((position) => particleViewDepth(this.mView, position));
        if (depths.some((depth) => depth < trail.near)) return;
        const pixels = positions.map((position) => particleToPixel(this.mView, position));
        let totalLength = 0;
        for (let index = 1; index < samples; index++)
            totalLength += Math.hypot(pixels[index]![0] - pixels[index - 1]![0], pixels[index]![1] - pixels[index - 1]![1]);
        const head = samples - 1;
        const { radius, sizeRatio } = this.radius(trail.width, depths[head]!);
        const peak = trail.opacity * sizeRatio;
        const exposedShare = trail.shutter > 0 ? (end - start) / trail.shutter : 1;
        if (totalLength < kStillTrailPixels) {
            this.segment(pixels[head]!, pixels[head]!, depths[head]!, depths[head]!, radius, peak * exposedShare, true, true);
            return;
        }
        const normalisation = trailNormalisation(radius, totalLength);
        for (let index = 0; index < head; index++) {
            const a = pixels[index]!;
            const b = pixels[index + 1]!;
            const segmentLength = Math.max(Math.hypot(b[0] - a[0], b[1] - a[1]), kMinimumSegmentPixels);
            const timeShare = trail.shutter > 0 ? (ages[index + 1]! - ages[index]!) / trail.shutter : 0;
            const density = ((peak * timeShare) / segmentLength) * totalLength * normalisation;
            this.segment(a, b, depths[index]!, depths[index + 1]!, radius, density, index === 0, index + 1 === head);
        }
    }

    private ember(record: ParticleRecordData, impactAge: number, emberAge: number): void {
        const fade = emberFade(emberAge, this.mTrail.emberLifetime);
        if (fade <= 0) return;
        const impact = this.position(record, impactAge);
        const toCamera = [0, 1, 2].map((axis) => this.mView.cameraPosition[axis]! - impact[axis]!);
        const distance = Math.hypot(...toCamera);
        const lifted = [0, 1, 2].map((axis) => impact[axis]! + (toCamera[axis]! / distance) * this.mTrail.emberLift) as Vector3;
        const depth = particleViewDepth(this.mView, lifted);
        if (depth < this.mTrail.near) return;
        const { radius, sizeRatio } = this.radius(this.mTrail.emberSize, depth);
        const center = particleToPixel(this.mView, lifted);
        this.segment(center, center, depth, depth, radius, this.mTrail.opacity * sizeRatio, true, true);
    }

    /** A segment (a disc when start = end) with half-open ownership, like splatSegment / splatDisc. */
    private segment(
        start: [number, number],
        end: [number, number],
        startDepth: number,
        endDepth: number,
        radius: number,
        density: number,
        first: boolean,
        last: boolean,
    ): void {
        const segment = [end[0] - start[0], end[1] - start[1]];
        const lengthSquared = segment[0]! ** 2 + segment[1]! ** 2;
        const x0 = Math.max(Math.floor(Math.min(start[0], end[0]) - radius), 0);
        const y0 = Math.max(Math.floor(Math.min(start[1], end[1]) - radius), 0);
        const x1 = Math.min(Math.floor(Math.max(start[0], end[0]) + radius), kSize - 1);
        const y1 = Math.min(Math.floor(Math.max(start[1], end[1]) + radius), kSize - 1);
        for (let y = y0; y <= y1; y++) {
            for (let x = x0; x <= x1; x++) {
                const cx = x + 0.5 - start[0];
                const cy = y + 0.5 - start[1];
                const along = lengthSquared > 0 ? (cx * segment[0]! + cy * segment[1]!) / lengthSquared : 0;
                if ((along < 0 && !first) || (along >= 1 && !last)) continue;
                const clamped = Math.min(Math.max(along, 0), 1);
                const normalised = Math.hypot(cx - segment[0]! * clamped, cy - segment[1]! * clamped) / radius;
                if (normalised >= 1) continue;
                const depth = startDepth + (endDepth - startDepth) * clamped;
                const surface = this.mScene[y * kSize + x]!;
                const fade = this.mTrail.softDepthFade;
                const visibility = fade > 0 ? Math.min(Math.max((surface - depth) / fade, 0), 1) : depth < surface ? 1 : 0;
                if (visibility < 1) this.hidden++;
                const falloff = 1 - normalised * normalised;
                const fixed = Math.floor(density * falloff * falloff * visibility * kSplatFixedPointScale + 0.5);
                if (fixed > 0) this.coverage[y * kSize + x]! += fixed / kSplatFixedPointScale;
            }
        }
    }
}

/** Rasterises the GPU records on the CPU and compares coverage with the GPU layer. */
function compareWithRaster(frame: Frame, scene: Scene, properties: Readonly<Record<string, unknown>>, connectPosW: boolean) {
    const { emitter, trail } = settingsOf(properties);
    const view = particleView(scene, kSize, kSize);
    const raster = new TrailRaster(emitter, trail, view, sceneDepths(view, connectPosW ? frame.posW : null), trail.collide && connectPosW);
    for (const record of frame.records) raster.spark(record);
    let off = 0;
    let lit = 0;
    let worst = 0;
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        const expected = Math.min(raster.coverage[pixel]!, 1);
        const error = Math.abs(frame.color[pixel * 4 + 3]! - expected);
        if (expected > 0) lit++;
        if (error > kCoverageTolerance) off++;
        else worst = Math.max(worst, error);
    }
    return { off, lit, worst, hidden: raster.hidden, impacts: raster.impacts };
}

gpuTest("SparkRibbonTrails.trailCoverageAndOcclusionMatchCpu", async ({ device }) => {
    const scene = await preparedScene(device);
    let allMatch = true;
    const lines: string[] = [];
    for (const softDepthFade of [0, 0.1]) {
        const properties = { ...kFountain, softDepthFade };
        const frame = await renderFrame(device, scene, properties);
        const result = compareWithRaster(frame, scene, properties, true);
        allMatch &&= result.lit > 100 && result.hidden > 50 && result.off <= kOffShare * kPixelCount;
        lines.push(
            `fade ${softDepthFade}: lit ${result.lit}, hidden samples ${result.hidden}, off ${result.off}, max error ${result.worst.toExponential(2)}`,
        );
    }
    log(`SparkRibbonTrails trails: ${lines.join("; ")}`);
    expectEq(allMatch, true, "trail coverage = CPU raster of the analytic trajectories, with the (soft) depth test hiding part of them");
});

gpuTest("SparkRibbonTrails.exposureConservesCoverage", async ({ device }) => {
    const scene = await preparedScene(device);
    // One spark in front of the sky, without scene depth, fully on screen for every shutter.
    // 12 cm wide, about 2.3 px radius: wide enough that pixel sampling of the profile is accurate to a percent.
    const single = {
        ...kFountain,
        burstCount: 1,
        spreadAngle: 0,
        axis: [1, 0.4, 0],
        speed: 3,
        position: [-0.3, 1.2, 0.8],
        width: 0.12,
        time: 1.12,
    };
    const totals: number[] = [];
    for (const shutter of [0, 0.02, 0.05, 0.08]) {
        const frame = await renderFrame(device, scene, { ...single, shutter }, false);
        let total = 0;
        let edge = 0;
        for (let pixel = 0; pixel < kPixelCount; pixel++) {
            const alpha = frame.color[pixel * 4 + 3]!;
            total += alpha;
            const x = pixel % kSize;
            const y = Math.floor(pixel / kSize);
            if (alpha > 0 && (x === 0 || y === 0 || x === kSize - 1 || y === kSize - 1)) edge++;
        }
        expectEq(edge, 0, `trail inside the frame at shutter ${shutter}`);
        totals.push(total);
    }
    const ratios = totals.map((total) => total / totals[0]!);
    log(
        `SparkRibbonTrails exposure: total coverage ${totals.map((total) => total.toFixed(3))}; ratio to still ${ratios.map((ratio) => ratio.toFixed(4))}`,
    );
    expectEq(totals[0]! > 1, true, "control: the still spark is visible");
    expectEq(
        ratios.every((ratio) => Math.abs(ratio - 1) < kExposureTolerance),
        true,
        "a moving spark deposits the coverage of a still spark over the exposure",
    );
});

gpuTest("SparkRibbonTrails.depthCollisionLeavesEmbers", async ({ device }) => {
    const scene = await preparedScene(device);
    const colliding = await renderFrame(device, scene, kImpact);
    const result = compareWithRaster(colliding, scene, kImpact, true);
    // The test runs against the depth of the pixel centre, so impacts are on the floor within a pixel's depth step.
    const onFloor = result.impacts.filter((impact) => Math.abs(impact[1]) < 0.05).length;
    const passing = await renderFrame(device, scene, { ...kImpact, collide: false });
    const passingResult = compareWithRaster(passing, scene, { ...kImpact, collide: false }, true);
    const coverage = (frame: Frame): number => frame.color.reduce((sum, value, index) => (index % 4 === 3 ? sum + value : sum), 0);
    log(
        `SparkRibbonTrails collision: impacts ${result.impacts.length} (on the floor ${onFloor}), lit ${result.lit}, off ${result.off}, ` +
            `max error ${result.worst.toExponential(2)}; without collision off ${passingResult.off}; ` +
            `coverage with collision ${coverage(colliding).toFixed(2)}, without ${coverage(passing).toFixed(2)}`,
    );
    const burstCount = kImpact["burstCount"] as number;
    expectEq(
        result.impacts.length >= 0.3 * burstCount && result.impacts.length < burstCount,
        true,
        "part of the sparks have hit the floor",
    );
    expectEq(onFloor, result.impacts.length, "impact points lie on the floor (y = 0)");
    expectEq(result.off <= kOffShare * kPixelCount, true, "trails cut at the impact and embers = CPU raster");
    expectEq(passingResult.off <= kOffShare * kPixelCount, true, "without collision the trails pass behind the floor (CPU raster)");
    expectEq(
        coverage(colliding) > 1.1 * coverage(passing),
        true,
        "the embers add coverage that sparks passing behind the floor do not have",
    );
});

gpuTest("SparkRibbonTrails.seededDeterminism", async ({ device }) => {
    const scene = await preparedScene(device);
    const first = await renderFrame(device, scene, kImpact);
    const second = await renderFrame(device, scene, kImpact);
    const otherSeed = await renderFrame(device, scene, { ...kImpact, seed: 4 });
    const lit = first.color.filter((value, index) => index % 4 === 3 && value > 0).length;
    log(
        `SparkRibbonTrails seeds: fresh graphs bitwise ${sameFrame(first, second)}; lit px ${lit}; other seed differs ${!sameFrame(first, otherSeed)}`,
    );
    expectEq(lit > 150, true, "control: the layer shows sparks");
    expectEq(sameFrame(first, second), true, "two fresh graphs give the same layer bit for bit");
    expectEq(sameFrame(first, otherSeed), false, "another seed gives other sparks");
});

gpuTest("SparkRibbonTrails.timeEvaluationIsHistoryFree", async ({ device }) => {
    const scene = await preparedScene(device);
    const time = 1.45;
    const properties = { ...kImpact, time };
    const directBefore = await renderFrame(device, scene, properties);
    const graph = sparkGraph(device, scene, { ...properties, time: time - 0.3 });
    const pass = graph.getPass("S") as unknown as SparkRibbonTrails;
    for (const earlier of [time - 0.3, time - 0.15]) {
        pass.setTime(earlier);
        graph.execute(device.renderContext);
    }
    pass.setTime(time);
    graph.execute(device.renderContext);
    const sequenced = await readFrame(device, graph);
    const directAfter = await renderFrame(device, scene, properties);
    const earlierFrame = await renderFrame(device, scene, { ...properties, time: time - 0.15 });
    const equal = sameFrame(sequenced, directBefore) || sameFrame(sequenced, directAfter);
    const moved = !sameFrame(sequenced, earlierFrame);
    log(`SparkRibbonTrails history-free time: t after earlier frames = t direct ${equal}; earlier time differs ${moved}`);
    expectEq(equal && moved, true, "time t evaluates to the same bits with or without earlier frames (embers included)");
});

gpuTest("SparkRibbonTrails.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device, kSky);
    const outputs = ["C.dst", ...kLayerOutputs];
    const results = await coldVsConsecutive(device, scene, () => sparkGraph(device, scene, kImpact), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results) {
        log(
            `SparkRibbonTrails cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("SparkRibbonTrails.zeroCountOrOpacityIsIdentity", async ({ device }) => {
    const scene = await preparedScene(device);
    let identical = true;
    const results: string[] = [];
    for (const [name, update] of [
        ["no particles", { burstCount: 0 }],
        ["opacity 0", { opacity: 0 }],
    ] as const) {
        const frame = await renderFrame(device, scene, { ...kImpact, ...update });
        const composite = await read(device, frame.graph.getOutput("C.dst")!);
        const source = await read(device, frame.graph.getOutput("G.diffuseOpacity")!);
        const empty = frame.color.every((value) => value === 0);
        const noDepth = frame.depth.every((value, index) => index % 4 !== 0 || value === Math.fround(kNoParticleDepth));
        const same = bitwiseEqual(composite, source);
        identical &&= empty && noDepth && same;
        results.push(`${name}: empty ${empty}, no depth ${noDepth}, composite = src ${same}`);
    }
    log(`SparkRibbonTrails identity: ${results.join("; ")}`);
    expectEq(identical, true, "no particles or opacity 0: empty layer, DepthComposite output = scene colour bit for bit");
});

gpuTest("SparkRibbonTrails.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new SparkRibbonTrails(device, new Properties({ ...kImpact } as never));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { time: -1 },
        { trailSamples: 65 },
        { trailSamples: 2.5 },
        { shutter: -0.01 },
        { width: 2 },
        { collide: "yes" },
        { collisionSteps: 1 },
        { hotColour: [1, 1] },
        { emberColour: [0, 0, 2] },
        { shape: "Sphere" },
        { sparkCount: 3 },
        // A valid change in the same update must not be applied either.
        { intensity: 2, emberLifetime: -1 },
    ];
    let rejectedAll = true;
    let unchanged = true;
    for (const update of invalidUpdates) {
        rejectedAll &&= throws(() => pass.setProperties(new Properties(update as never)));
        unchanged &&= JSON.stringify(pass.getProperties().toJSON()) === before;
    }
    pass.setProperties(pass.getProperties());
    const roundTrip = JSON.stringify(pass.getProperties().toJSON()) === before;
    log(`SparkRibbonTrails atomic: rejected all ${rejectedAll}, unchanged ${unchanged}, round trip ${roundTrip}`);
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
