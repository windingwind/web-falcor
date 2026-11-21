/**
 * EventCamera tests on synthetic frames uploaded as the pass's src input, one frame and one explicit frame time per
 * execute like a sensor-simulation loop. Expected events come from the CPU reference in EventCameraModel.ts
 * (stepEventPixel, eventThresholds) applied to the same float32 input values. Brightness steps are chosen half a
 * threshold away from any crossing, so float32 shader rounding cannot change an exact event count; only the mismatch
 * test, whose per-pixel thresholds are continuous, allows a handful of pixels right at a crossing to differ.
 */
import { Properties, RenderGraph, type Device, type Texture } from "@web-falcor/falcor";
import {
    EventCamera,
    PropertyReader,
    eventLogIntensity,
    eventThresholds,
    kDefaultEventCamera,
    kNoEventTime,
    readEventCameraSettings,
    stepEventPixel,
    type EventCameraSettings,
    type EventPixelState,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, log, makeScene, read } from "./stylize-helpers.js";

// 64 pixels per row keeps every readback row (RG32Float: 512 bytes, RGBA8: 256 bytes) free of alignment padding.
const kWidth = 64;
const kHeight = 48;
const kPixelCount = kWidth * kHeight;
const kOutputs = ["events", "polarity", "lastEventTime", "visual"] as const;
// Base level of the step tests: dark enough that the eps offset matters, bright enough for large OFF steps.
const kBaseLevel = 0.05;
// Exact counts without mismatch: every test step lies in the middle between two threshold multiples.
const kExact: Readonly<Record<string, unknown>> = { thresholdMismatch: 0 };

/** Linear grey frame, alpha 1. */
interface Frame {
    readonly data: Float32Array;
}

/** All four outputs of one frame. */
interface EventReadback {
    /** Interleaved (ON, OFF) counts per pixel. */
    readonly events: Float32Array;
    readonly polarity: Float32Array;
    readonly lastEventTime: Float32Array;
    /** RGBA8 bytes per pixel. */
    readonly visual: Uint8Array;
}

/** The pass in a one-pass graph; frames are uploaded once and rebound only when they change. */
class EventFixture {
    readonly graph: RenderGraph;
    readonly pass: EventCamera;
    private readonly mTextures = new Map<Frame, Texture>();
    private mBound: Texture | null = null;

    constructor(
        private readonly mDevice: Device,
        properties: Record<string, unknown>,
        private mWidth = kWidth,
        private mHeight = kHeight,
    ) {
        this.pass = new EventCamera(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, "EventCameraTest");
        this.graph.onResize(mWidth, mHeight);
        this.graph.addPass(this.pass, "E");
        for (const output of kOutputs) this.graph.markOutput(`E.${output}`);
    }

    /** Changes the frame size (the pass resets its history on the next frame). */
    resize(width: number, height: number): void {
        this.mWidth = width;
        this.mHeight = height;
        this.graph.onResize(width, height);
    }

    /** Executes one frame at `time` seconds and reads every output back. */
    async render(frame: Frame, time: number): Promise<EventReadback> {
        let texture = this.mTextures.get(frame);
        if (!texture) {
            texture = rgbaTexture(this.mDevice, this.mWidth, this.mHeight, frame.data);
            this.mTextures.set(frame, texture);
        }
        if (texture !== this.mBound) {
            this.graph.setInput("E.src", texture);
            this.mBound = texture;
        }
        this.pass.setTime(time);
        this.graph.execute(this.mDevice.renderContext);
        const output = (name: string): Texture => this.graph.getOutput(`E.${name}`)!;
        const visualBytes = await this.mDevice.renderContext.readTextureSubresource(output("visual"));
        return {
            events: await read(this.mDevice, output("events")),
            polarity: await read(this.mDevice, output("polarity")),
            lastEventTime: await read(this.mDevice, output("lastEventTime")),
            visual: visualBytes.slice(),
        };
    }

    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
        this.mDevice.renderContext.submit();
        for (const texture of this.mTextures.values()) texture.destroy();
        this.mTextures.clear();
    }
}

/** CPU reference of a whole sensor: stepEventPixel on every pixel with the pass's thresholds. */
class EventSensorReference {
    private mStates: (EventPixelState | null)[];

    constructor(
        private readonly mSettings: EventCameraSettings,
        private readonly mWidth = kWidth,
        private readonly mHeight = kHeight,
    ) {
        this.mStates = new Array<EventPixelState | null>(mWidth * mHeight).fill(null);
    }

    /** One frame; returns interleaved (ON, OFF) counts. */
    step(frame: Frame, time: number): Float64Array {
        const counts = new Float64Array(this.mWidth * this.mHeight * 2);
        // The shader compares float32 times.
        const frameTime = Math.fround(time);
        for (let y = 0; y < this.mHeight; y++) {
            for (let x = 0; x < this.mWidth; x++) {
                const index = y * this.mWidth + x;
                const [red, green, blue] = frame.data.subarray(index * 4, index * 4 + 3);
                const level = eventLogIntensity(red!, green!, blue!, this.mSettings.logEpsilon);
                const thresholds = eventThresholds(this.mSettings, x, y);
                const result = stepEventPixel(this.mStates[index]!, level, frameTime, thresholds, this.mSettings.refractoryPeriod);
                this.mStates[index] = result.state;
                counts[index * 2] = result.onCount;
                counts[index * 2 + 1] = result.offCount;
            }
        }
        return counts;
    }
}

/** The settings a property record gives on top of the pass defaults (as the pass reads them). */
function settingsOf(properties: Record<string, unknown>): EventCameraSettings {
    const reader = new PropertyReader("EventCamera", new Properties(properties as never));
    const settings = readEventCameraSettings(reader, kDefaultEventCamera);
    reader.rejectUnknown();
    return settings;
}

/** A grey frame whose pixel (x, y) has linear value `valueAt(x, y)`. */
function makeFrame(valueAt: (x: number, y: number) => number, width = kWidth, height = kHeight): Frame {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const value = valueAt(x, y);
            data.set([value, value, value, 1], (y * width + x) * 4);
        }
    }
    return { data };
}

/** The grey level whose log intensity lies `change` above that of `base` (Rec. 709 weights sum to 1). */
function levelAfterLogChange(base: number, change: number, logEpsilon = kDefaultEventCamera.logEpsilon): number {
    return (logEpsilon + base) * Math.exp(change) - logEpsilon;
}

/** Pixels whose counts differ from the CPU reference. */
function countMismatches(gpu: Float32Array, cpu: Float64Array): number {
    let mismatches = 0;
    for (let index = 0; index < cpu.length; index += 2) {
        if (gpu[index] !== cpu[index] || gpu[index + 1] !== cpu[index + 1]) mismatches++;
    }
    return mismatches;
}

/** Total ON and OFF events of a frame. */
function totalEvents(events: Float32Array): number {
    return events.reduce((sum, count) => sum + count, 0);
}

/** True when every value of `values` equals `expected`. */
function allEqual(values: Float32Array, expected: number): boolean {
    return values.every((value) => value === expected);
}

/** True when the outputs of a frame are those of an initialised sensor: no events, no polarity, no event time. */
function isInitialFrame(readback: EventReadback): boolean {
    return allEqual(readback.events, 0) && allEqual(readback.polarity, 0) && allEqual(readback.lastEventTime, kNoEventTime);
}

/** Every output of two frames is bitwise equal. */
function sameReadback(a: EventReadback, b: EventReadback): boolean {
    return (
        bitwiseEqual(a.events, b.events) &&
        bitwiseEqual(a.polarity, b.polarity) &&
        bitwiseEqual(a.lastEventTime, b.lastEventTime) &&
        a.visual.every((byte, index) => byte === b.visual[index])
    );
}

/** Visualisation class of a pixel from its RGBA8 bytes. */
function visualClass(visual: Uint8Array, index: number): "on" | "off" | "black" | "grey" | "other" {
    const [red, green, blue] = [visual[index * 4]!, visual[index * 4 + 1]!, visual[index * 4 + 2]!];
    if (blue === 255 && red < 64) return "on";
    if (red === 255 && blue < 64) return "off";
    if (red === 0 && green === 0 && blue === 0) return "black";
    if (red === green && green === blue && Math.abs(red - 128) <= 1) return "grey";
    return "other";
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

// Log-intensity steps of the eight 8-pixel column bands, against thresholds C_on = 0.2 and C_off = 0.3: counts
// 0, 1, 2, 4 ON, 0, 1, 2, 3 OFF, each step half a threshold away from the next crossing.
const kBandSteps: readonly number[] = [0.1, 0.3, 0.5, 0.9, -0.15, -0.45, -0.75, -1.05];
const kBandOnCounts: readonly number[] = [0, 1, 2, 4, 0, 0, 0, 0];
const kBandOffCounts: readonly number[] = [0, 0, 0, 0, 0, 1, 2, 3];
const kBandWidth = kWidth / kBandSteps.length;

gpuTest("EventCamera.brightnessStepsGiveCpuEventCounts", async ({ device }) => {
    const properties = { ...kExact, contrastOn: 0.2, contrastOff: 0.3 };
    const fixture = new EventFixture(device, properties);
    const reference = new EventSensorReference(settingsOf(properties));
    try {
        const base = makeFrame(() => kBaseLevel);
        const stepped = makeFrame((x) => levelAfterLogChange(kBaseLevel, kBandSteps[Math.floor(x / kBandWidth)]!));
        const first = await fixture.render(base, 0);
        reference.step(base, 0);
        expectEq(isInitialFrame(first), true, "the first frame initialises the sensor and emits no events");

        const kStepTime = 0.04;
        const second = await fixture.render(stepped, kStepTime);
        const expected = reference.step(stepped, kStepTime);
        expectEq(countMismatches(second.events, expected), 0, "every pixel's ON and OFF counts match the CPU reference");
        let bandsExact = true;
        let polarityExact = true;
        let timesExact = true;
        let visualExact = true;
        for (let y = 0; y < kHeight; y++) {
            for (let x = 0; x < kWidth; x++) {
                const index = y * kWidth + x;
                const band = Math.floor(x / kBandWidth);
                const on = kBandOnCounts[band]!;
                const off = kBandOffCounts[band]!;
                bandsExact &&= second.events[index * 2] === on && second.events[index * 2 + 1] === off;
                const polarity = on > 0 ? 1 : off > 0 ? -1 : 0;
                polarityExact &&= second.polarity[index] === polarity;
                timesExact &&= second.lastEventTime[index] === (polarity !== 0 ? Math.fround(kStepTime) : kNoEventTime);
                visualExact &&= visualClass(second.visual, index) === (on > 0 ? "on" : off > 0 ? "off" : "black");
            }
        }
        expectEq(bandsExact, true, "bands give 0, 1, 2, 4 ON and 0, 1, 2, 3 OFF events (floor(|dL| / C))");
        expectEq(polarityExact, true, "polarity is +1 for ON, -1 for OFF, 0 without events");
        expectEq(timesExact, true, "lastEventTime is the frame time where events fired, -1 elsewhere");
        expectEq(visualExact, true, "the visualisation shows ON blue, OFF red, no event black");

        // Holding the stepped frame: the remainder below one threshold stays pending, so nothing more fires.
        const third = await fixture.render(stepped, 2 * kStepTime);
        expectEq(allEqual(third.events, 0), true, "a held frame emits no further events");
        expectEq(bitwiseEqual(third.polarity, second.polarity), true, "polarity of the last event persists");
        expectEq(bitwiseEqual(third.lastEventTime, second.lastEventTime), true, "the last event time persists");
    } finally {
        fixture.dispose();
    }
});

gpuTest("EventCamera.staticInputEmitsNothingAfterInit", async ({ device }) => {
    const fixture = new EventFixture(device, {
        thresholdMismatch: 0.2,
        contrastOn: 0.05,
        contrastOff: 0.05,
        seed: 4,
        visualBackground: "Grey",
    });
    try {
        // Every tone from black to HDR white, with sharp edges.
        const still = makeFrame((x, y) => ((x * 7 + y * 13) % 17) * 0.25);
        let quiet = true;
        let background = true;
        for (let frame = 0; frame < 5; frame++) {
            const readback = await fixture.render(still, frame / 30);
            quiet &&= isInitialFrame(readback);
            for (let index = 0; index < kPixelCount; index++) background &&= visualClass(readback.visual, index) === "grey";
        }
        expectEq(quiet, true, "a static input emits no events in any frame, including the initialising one");
        expectEq(background, true, "the visualisation stays plain grey");
    } finally {
        fixture.dispose();
    }
});

gpuTest("EventCamera.refractoryPeriodSuppressesKnownFrames", async ({ device }) => {
    // Brightness rises 0.27 log units per frame at 10 frames per second; C = 0.2, refractory period 0.25 s.
    const kRise = 0.27;
    const kFrameInterval = 0.1;
    const frames = Array.from({ length: 8 }, (_, index) => makeFrame(() => levelAfterLogChange(kBaseLevel, kRise * index)));
    const run = async (refractoryPeriod: number): Promise<number[]> => {
        const properties = { ...kExact, contrastOn: 0.2, refractoryPeriod };
        const fixture = new EventFixture(device, properties);
        const reference = new EventSensorReference(settingsOf(properties));
        try {
            const counts: number[] = [];
            let matches = true;
            for (const [index, frame] of frames.entries()) {
                const readback = await fixture.render(frame, index * kFrameInterval);
                matches &&= countMismatches(readback.events, reference.step(frame, index * kFrameInterval)) === 0;
                counts.push(readback.events[0]!);
            }
            expectEq(matches, true, `refractory ${refractoryPeriod} s: every frame matches the CPU reference`);
            return counts;
        } finally {
            fixture.dispose();
        }
    };
    // Without a refractory period a pixel fires every frame. With 0.25 s it fires at 0.1 s, ignores 0.2 and 0.3 s,
    // fires the accumulated change at 0.4 s (L 1.08 - L_ref 0.2 = 0.88: four events), and again at 0.7 s.
    const free = await run(0);
    const refractory = await run(0.25);
    log(`EventCamera ON counts per frame: free ${free.join(" ")}, refractory ${refractory.join(" ")}`);
    expectEq(
        free.slice(1).every((count) => count >= 1),
        true,
        "without a refractory period every rising frame fires",
    );
    expectEq(refractory.join(" "), "0 1 0 0 4 0 0 4", "the 0.25 s refractory period silences the two frames after each event");
});

gpuTest("EventCamera.thresholdMismatchIsSeededPerPixel", async ({ device }) => {
    // A step of 1.1 nominal thresholds fires where the pixel's factor 1 + sigma n is at most 1.1, i.e. n <= 1 at
    // sigma = 0.1: Phi(1) = 84.1% of the pixels. The OFF branch uses an independent normal of the same pair.
    const kSigma = 0.1;
    const kStepRatio = 1.1;
    const kExpectedShare = 0.8413;
    // 3072 pixels: the share's standard error is 0.0066, three of them stay below 0.02.
    const kShareTolerance = 0.02;
    // Pixels whose factor lies within float32 rounding of the crossing may legitimately differ.
    const kAllowedBorderPixels = 3;
    const base = makeFrame(() => kBaseLevel);
    const up = makeFrame(() => levelAfterLogChange(kBaseLevel, 0.2 * kStepRatio));
    const down = makeFrame(() => levelAfterLogChange(kBaseLevel, -0.2 * kStepRatio));
    const renderStep = async (seed: number, target: Frame, startTime: number): Promise<{ gpu: Float32Array; cpu: Float64Array }> => {
        const properties = { thresholdMismatch: kSigma, contrastOn: 0.2, contrastOff: 0.2, seed };
        const fixture = new EventFixture(device, properties);
        const reference = new EventSensorReference(settingsOf(properties));
        try {
            await fixture.render(base, startTime);
            reference.step(base, startTime);
            const readback = await fixture.render(target, startTime + 0.05);
            return { gpu: readback.events, cpu: reference.step(target, startTime + 0.05) };
        } finally {
            fixture.dispose();
        }
    };
    const fired = (events: Float32Array, channel: number): boolean[] =>
        Array.from({ length: kPixelCount }, (_, index) => events[index * 2 + channel]! > 0);
    const share = (pattern: boolean[]): number => pattern.filter(Boolean).length / pattern.length;
    const differing = (a: boolean[], b: boolean[]): number => a.filter((value, index) => value !== b[index]).length;

    const on = await renderStep(7, up, 0);
    const onLater = await renderStep(7, up, 12.5);
    const onOtherSeed = await renderStep(8, up, 0);
    const off = await renderStep(7, down, 0);
    const onMismatches = countMismatches(on.gpu, on.cpu);
    const offMismatches = countMismatches(off.gpu, off.cpu);
    log(
        `EventCamera mismatch: ON share ${share(fired(on.gpu, 0)).toFixed(4)}, OFF share ${share(fired(off.gpu, 1)).toFixed(4)}, border pixels ${onMismatches}/${offMismatches}`,
    );
    expectEq(onMismatches <= kAllowedBorderPixels, true, `ON counts match the CPU thresholds (${onMismatches} border pixels)`);
    expectEq(offMismatches <= kAllowedBorderPixels, true, `OFF counts match the CPU thresholds (${offMismatches} border pixels)`);
    expectEq(Math.abs(share(fired(on.gpu, 0)) - kExpectedShare) < kShareTolerance, true, "the ON share follows Phi(1)");
    expectEq(Math.abs(share(fired(off.gpu, 1)) - kExpectedShare) < kShareTolerance, true, "the OFF share follows Phi(1)");
    expectEq(bitwiseEqual(on.gpu, onLater.gpu), true, "the thresholds are fixed per pixel: another time gives the same events");
    // Independent patterns with p = 0.841 disagree on 2 p (1 - p) = 27% of the pixels.
    expectEq(differing(fired(on.gpu, 0), fired(onOtherSeed.gpu, 0)) > 0.2 * kPixelCount, true, "another seed moves the mismatch");
    expectEq(differing(fired(on.gpu, 0), fired(off.gpu, 1)) > 0.2 * kPixelCount, true, "ON and OFF thresholds are independent");
});

gpuTest("EventCamera.resetsInitialiseWithoutEvents", async ({ device }) => {
    const fixture = new EventFixture(device, { ...kExact });
    try {
        const dark = makeFrame(() => kBaseLevel);
        const bright = makeFrame(() => levelAfterLogChange(kBaseLevel, 1.1));
        const warm = async (time: number): Promise<void> => {
            await fixture.render(dark, time);
            const fired = await fixture.render(bright, time + 0.1);
            expectEq(totalEvents(fired.events) > 0, true, "control: the step fires events");
            await fixture.render(dark, time + 0.2);
        };

        await warm(0);
        fixture.pass.resetHistory();
        expectEq(isInitialFrame(await fixture.render(bright, 0.3)), true, "resetHistory initialises without events");

        await warm(1);
        expectEq(isInitialFrame(await fixture.render(bright, 0.5)), true, "time going backwards initialises without events");

        await warm(2);
        fixture.pass.setProperties(new Properties({ logEpsilon: 0.01 }));
        expectEq(isInitialFrame(await fixture.render(bright, 2.3)), true, "a logEpsilon change initialises without events");
        fixture.pass.setProperties(new Properties({ logEpsilon: kDefaultEventCamera.logEpsilon }));

        await warm(3);
        fixture.pass.dispose(device.renderContext);
        expectEq(fixture.pass.historyBytes, 0, "dispose releases the sensor state");
        expectEq(isInitialFrame(await fixture.render(bright, 3.3)), true, "after dispose the sensor initialises again");
        expectEq(fixture.pass.historyBytes, kPixelCount * 3 * 4 * 2, "three R32Float state attachments, two slots");

        await warm(4);
        const kSmallWidth = 32;
        const kSmallHeight = 16;
        fixture.resize(kSmallWidth, kSmallHeight);
        const small = makeFrame(() => 0.7, kSmallWidth, kSmallHeight);
        expectEq(isInitialFrame(await fixture.render(small, 4.3)), true, "a resize initialises without events");
    } finally {
        fixture.dispose();
    }
});

gpuTest("EventCamera.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device);
    const outputs = kOutputs.map((output) => `E.${output}`);
    const properties = { thresholdMismatch: 0.05, contrastOn: 0.1, contrastOff: 0.1, seed: 3 };
    const makeGraph = (): RenderGraph =>
        buildGraph(device, scene, [["EventCamera", "E", properties]], [["G.diffuseOpacity", "E.src"]], outputs, 64, 64);
    const results = await coldVsConsecutive(device, scene, makeGraph, outputs, ["camera-reset", "prime", "explicit", "none"]);
    for (const result of results) {
        log(`EventCamera cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames}`);
    }
    for (const result of results.filter((entry) => entry.method !== "none")) {
        expectEq(result.equalFrames, result.frames, `cold = consecutive after ${result.method}`);
    }
    expectEq(results.find((entry) => entry.method === "none")!.differs[0], true, "without a cut the cut frame fires events (control)");
});

gpuTest("EventCamera.freshGraphsRepeatBitwise", async ({ device }) => {
    // A bright disc moving 3 pixels per frame over a ramp, at 30 frames per second.
    const frames = Array.from({ length: 8 }, (_, frame) =>
        makeFrame((x, y) => ((x - 12 - 3 * frame) ** 2 + (y - 24) ** 2 <= 64 ? 2 : 0.02 + x / kWidth)),
    );
    const properties = { thresholdMismatch: 0.08, refractoryPeriod: 0.05, seed: 11 };
    const first = new EventFixture(device, properties);
    const second = new EventFixture(device, properties);
    try {
        let identical = true;
        let events = 0;
        for (const [index, frame] of frames.entries()) {
            const a = await first.render(frame, index / 30);
            const b = await second.render(frame, index / 30);
            identical &&= sameReadback(a, b);
            events += totalEvents(a.events);
        }
        expectEq(events > 0, true, "control: the moving disc fires events");
        expectEq(identical, true, "two fresh graphs give the same 8-frame event sequence bit for bit, every output");
    } finally {
        first.dispose();
        second.dispose();
    }
});

gpuTest("EventCamera.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new EventCamera(device, new Properties({ contrastOn: 0.3, seed: 17, visualBackground: "Grey", time: 1.5 }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { time: -0.1 },
        { time: Number.NaN },
        { contrastOn: 0 },
        { contrastOff: 6 },
        { thresholdMismatch: -0.1 },
        { thresholdMismatch: 0.75 },
        { refractoryPeriod: -1 },
        { logEpsilon: 0 },
        { seed: -1 },
        { seed: 2 ** 32 },
        { seed: 0.5 },
        { visualBackground: "White" },
        { visualBackground: 1 },
        { leakRate: 0.1 },
        // A valid change in the same update must not be applied either.
        { contrastOff: 0.25, refractoryPeriod: "1ms" },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    expectEq(
        throws(() => pass.setTime(-1)),
        true,
        "setTime rejects negative times",
    );
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "state unchanged after setTime(-1)");
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips through setProperties");
    const defaults = new EventCamera(device, new Properties({}));
    expectEq(JSON.stringify(defaults.settings), JSON.stringify(kDefaultEventCamera), "an empty update keeps the defaults");
});
