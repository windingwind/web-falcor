/**
 * PaintCanvasAdvection tests on synthetic frames: colour, motion vectors (G-buffer convention, previous minus current
 * position in UV units) and control flow (forward UV per frame) are uploaded as the pass inputs, one frame per execute
 * like a presentation loop. Expectations come from PaintCanvasReference (the float64 CPU reference of the canvas), from
 * exact pixel shifts of a painted pattern, and from the closed-form convergence (1 - injectionRate)^k. The frame is
 * 128 x 64 so that whole-pixel motions are exact binary fractions in UV units and translations can be checked bitwise.
 */
import { Properties, RenderGraph, type Device, type Texture } from "@web-falcor/falcor";
import {
    PaintCanvasAdvection,
    PaintCanvasReference,
    PropertyReader,
    kDefaultPaintCanvasAdvection,
    readPaintCanvasAdvectionSettings,
    resetGraphHistory,
    type PaintCanvasAdvectionSettings,
    type PaintFrame,
    type PaintInputs,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

const kWidth = 128;
const kHeight = 64;
// float32 shader arithmetic (bilinear weights, bristle noise positions) against the float64 reference over 10 frames.
const kReferenceTolerance = 5e-4;
// The closed-form convergence is a handful of float32 multiply-adds per frame.
const kConvergenceTolerance = 1e-5;
// Pure transport: the canvas only moves (no re-injection, no bristles).
const kTransportOnly: Readonly<Record<string, unknown>> = {
    injectionRate: 0,
    motionInjection: 0,
    disocclusionInjection: 0,
    strokeJitter: 0,
};

/** The pass in a one-pass graph; frames are uploaded once and rebound only when they change. */
class PaintFixture {
    readonly graph: RenderGraph;
    readonly pass: PaintCanvasAdvection;
    private readonly mTextures = new Map<PaintFrame, Texture>();
    private readonly mBound = new Map<string, Texture>();

    constructor(
        private readonly mDevice: Device,
        properties: Record<string, unknown>,
        width = kWidth,
        height = kHeight,
    ) {
        this.pass = new PaintCanvasAdvection(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, "PaintCanvasAdvectionTest");
        this.graph.onResize(width, height);
        this.graph.addPass(this.pass, "Paint");
        this.graph.markOutput("Paint.dst");
    }

    /** Executes one frame and reads dst back. */
    async render(inputs: PaintInputs): Promise<Float32Array> {
        this.bind("src", inputs.source);
        if (inputs.motion) this.bind("mvec", inputs.motion);
        if (inputs.flow) this.bind("flow", inputs.flow);
        this.graph.execute(this.mDevice.renderContext);
        return read(this.mDevice, this.graph.getOutput("Paint.dst")!);
    }

    /** Renders every frame in order and returns the outputs. */
    async renderAll(frames: readonly PaintInputs[]): Promise<Float32Array[]> {
        const outputs: Float32Array[] = [];
        for (const frame of frames) outputs.push(await this.render(frame));
        return outputs;
    }

    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
        this.mDevice.renderContext.submit();
        for (const texture of this.mTextures.values()) texture.destroy();
        this.mTextures.clear();
    }

    private bind(field: string, frame: PaintFrame): void {
        let texture = this.mTextures.get(frame);
        if (!texture) {
            texture = rgbaTexture(this.mDevice, frame.width, frame.height, frame.data);
            this.mTextures.set(frame, texture);
        }
        if (this.mBound.get(field) !== texture) {
            this.graph.setInput(`Paint.${field}`, texture);
            this.mBound.set(field, texture);
        }
    }
}

/** The settings a property record gives on top of the pass defaults (as the pass reads them). */
function settingsOf(properties: Record<string, unknown>): PaintCanvasAdvectionSettings {
    const reader = new PropertyReader("PaintCanvasAdvection", new Properties(properties as never));
    const settings = readPaintCanvasAdvectionSettings(reader, kDefaultPaintCanvasAdvection);
    reader.rejectUnknown();
    return settings;
}

/** A frame whose pixel (x, y) is the rgba `valueAt(x, y)`. */
function makeFrame(valueAt: (x: number, y: number) => readonly number[], width = kWidth, height = kHeight): PaintFrame {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) data.set(valueAt(x, y), (y * width + x) * 4);
    return { width, height, data };
}

/** A colourful pattern that differs along both axes, so a shift in either direction shows. */
function patternColour(x: number, y: number): readonly number[] {
    return [x / kWidth, y / kHeight, ((7 * x + 3 * y) % 11) / 11, 1];
}

const kPattern = makeFrame(patternColour);
const kGrey: readonly number[] = [0.5, 0.5, 0.5, 1];
const kGreyFrame = makeFrame(() => kGrey);

/** Motion vectors (previous minus current, UV units) moving every pixel forward by (dx, dy) pixels per frame. */
function uniformMotion(dx: number, dy: number, width = kWidth, height = kHeight): PaintFrame {
    return makeFrame(() => [-dx / width, -dy / height, 0, 0], width, height);
}

/** A dark disc moving `step` pixels right per frame over a horizontal ramp, with motion vectors on the disc only. */
function movingDiscFrames(count: number, step: number): PaintInputs[] {
    const kRadius = 10;
    return Array.from({ length: count }, (_, frame) => {
        const centerX = 30 + frame * step;
        const inside = (x: number, y: number): boolean => (x - centerX) ** 2 + (y - 32) ** 2 <= kRadius ** 2;
        return {
            source: makeFrame((x, y) => (inside(x, y) ? [0.05, 0.1, 0.3, 1] : [(x + 0.5) / kWidth, 0.6, 0.4, 1])),
            motion: makeFrame((x, y) => (inside(x, y) ? [-step / kWidth, 0, 0, 0] : [0, 0, 0, 0])),
        };
    });
}

/** A 16 x 8 control field turning about the frame centre (forward UV per frame), resampled by the pass. */
function swirlFlow(): PaintFrame {
    const kFlowWidth = 16;
    const kFlowHeight = 8;
    // One and a half pixels per frame at the field's edge.
    const kEdgeSpeed = 1.5;
    return makeFrame(
        (x, y) => {
            const offsetX = (x + 0.5) / kFlowWidth - 0.5;
            const offsetY = (y + 0.5) / kFlowHeight - 0.5;
            return [(-offsetY * 2 * kEdgeSpeed) / kWidth, (offsetX * 2 * kEdgeSpeed) / kHeight, 0, 0];
        },
        kFlowWidth,
        kFlowHeight,
    );
}

/** Largest absolute rgb difference over every pixel. */
function maxDifference(a: Float32Array, b: Float32Array): number {
    let largest = 0;
    for (let offset = 0; offset < a.length; offset += 4) {
        for (let channel = 0; channel < 3; channel++) largest = Math.max(largest, Math.abs(a[offset + channel]! - b[offset + channel]!));
    }
    return largest;
}

/** Number of pixels whose rgb differ. */
function changedPixels(a: Float32Array, b: Float32Array): number {
    let count = 0;
    for (let offset = 0; offset < a.length; offset += 4) {
        if (a[offset] !== b[offset] || a[offset + 1] !== b[offset + 1] || a[offset + 2] !== b[offset + 2]) count++;
    }
    return count;
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

gpuTest("PaintCanvasAdvection.constantMotionTranslatesThePaintedPattern", async ({ device }) => {
    // Forward motion of 4 pixels right and 2 pixels up per frame (mvec = (-4 / 128, +2 / 64) in UV units).
    const kStepX = 4;
    const kStepY = -2;
    const motion = uniformMotion(kStepX, kStepY);
    const fixture = new PaintFixture(device, { ...kTransportOnly });
    const reference = new PaintCanvasReference(kWidth, kHeight, settingsOf({ ...kTransportOnly }));
    try {
        await fixture.render({ source: kPattern, motion });
        reference.step({ source: kPattern, motion });
        let exact = true;
        let worst = 0;
        for (let frame = 1; frame <= 5; frame++) {
            // The source is now plain grey: everything that is not grey was carried by the canvas.
            const output = await fixture.render({ source: kGreyFrame, motion });
            const expected = makeFrame((x, y) => {
                const fromX = x - kStepX * frame;
                const fromY = y - kStepY * frame;
                // Reinject boundary: what came from outside the frame is repainted from the (grey) source.
                return fromX >= 0 && fromY < kHeight ? patternColour(fromX, fromY) : kGrey;
            });
            exact &&= bitwiseEqual(output, expected.data);
            worst = Math.max(worst, maxDifference(output, reference.step({ source: kGreyFrame, motion }).data));
        }
        expectEq(exact, true, "the pattern moves 4 px right and 2 px up per frame, bit for bit, and the border is repainted");
        expectEq(worst, 0, "every frame equals the CPU reference exactly");
    } finally {
        fixture.dispose();
    }
});

gpuTest("PaintCanvasAdvection.controlFlowMovesPaintLikeMotionVectors", async ({ device }) => {
    // Forward UV per frame on a coarse 8 x 4 field; with flowWeight 2 it moves paint 6 px left per frame, like mvec +3 px.
    const flow = makeFrame(() => [-3 / kWidth, 0, 0, 0], 8, 4);
    const byMotion = new PaintFixture(device, { ...kTransportOnly, boundary: "Clamp" });
    const byFlow = new PaintFixture(device, { ...kTransportOnly, boundary: "Clamp", flowWeight: 2 });
    try {
        const motion = uniformMotion(-6, 0);
        await byMotion.render({ source: kPattern, motion });
        await byFlow.render({ source: kPattern, flow });
        const moved = await byMotion.render({ source: kGreyFrame, motion });
        const flowed = await byFlow.render({ source: kGreyFrame, flow });
        expectEq(bitwiseEqual(flowed, moved), true, "the control field and the motion vectors give the same canvas, bit for bit");
        // Clamp boundary: the right border keeps smearing the last column's paint in.
        const expected = makeFrame((x, y) => patternColour(Math.min(x + 6, kWidth - 1), y));
        expectEq(bitwiseEqual(moved, expected.data), true, "the canvas moved 6 px left and the right edge paint smeared in");
    } finally {
        byMotion.dispose();
        byFlow.dispose();
    }
});

gpuTest("PaintCanvasAdvection.matchesCpuReferenceWithStrokesAndSwirl", async ({ device }) => {
    const properties = { seed: 7, boundary: "Clamp", stepScale: 1.3, flowWeight: 1.5 };
    const fixture = new PaintFixture(device, properties);
    const reference = new PaintCanvasReference(kWidth, kHeight, settingsOf(properties));
    const flow = swirlFlow();
    try {
        let worst = 0;
        for (const frame of movingDiscFrames(10, 2.5)) {
            const inputs = { ...frame, flow };
            const output = await fixture.render(inputs);
            worst = Math.max(worst, maxDifference(output, reference.step(inputs).data));
        }
        expectEq(worst < kReferenceTolerance, true, `every frame matches the CPU canvas reference (largest error ${worst})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("PaintCanvasAdvection.reinjectionConvergesAStaticSceneToTheSource", async ({ device }) => {
    const kRate = 0.2;
    const fixture = new PaintFixture(device, { injectionRate: kRate });
    try {
        const first = await fixture.render({ source: kPattern });
        expectEq(bitwiseEqual(first, kPattern.data), true, "the first frame paints the canvas from the source as it is");
        let worst = 0;
        for (let frame = 1; frame <= 12; frame++) {
            const output = await fixture.render({ source: kGreyFrame });
            for (let offset = 0; offset < output.length; offset += 4) {
                for (let channel = 0; channel < 3; channel++) {
                    const expected = 0.5 + (kPattern.data[offset + channel]! - 0.5) * Math.pow(1 - kRate, frame);
                    worst = Math.max(worst, Math.abs(output[offset + channel]! - expected));
                }
            }
        }
        expectEq(worst < kConvergenceTolerance, true, `the canvas approaches the static source as 0.8^k (error ${worst})`);
        const full = new PaintFixture(device, { injectionRate: 1 });
        try {
            await full.render({ source: kPattern });
            expectEq(bitwiseEqual(await full.render({ source: kGreyFrame }), kGreyFrame.data), true, "injectionRate 1 repaints at once");
        } finally {
            full.dispose();
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("PaintCanvasAdvection.disocclusionRepaintsTheRevealedBackground", async ({ device }) => {
    const frames = movingDiscFrames(8, 4);
    const tracked = new PaintFixture(device, { ...kTransportOnly, disocclusionInjection: 1 });
    const smeared = new PaintFixture(device, { ...kTransportOnly });
    try {
        let exact = true;
        let smear = 0;
        for (const frame of frames) {
            exact &&= bitwiseEqual(await tracked.render(frame), frame.source.data);
            smear = changedPixels(await smeared.render(frame), frame.source.data);
        }
        expectEq(exact, true, "with the speed-mismatch term the canvas carries the disc and repaints what it uncovers, bit for bit");
        expectEq(smear > 200, true, `without it the disc's paint stays behind as a smear (${smear} pixels)`);
    } finally {
        tracked.dispose();
        smeared.dispose();
    }
});

gpuTest("PaintCanvasAdvection.resetClearsTheCanvas", async ({ device }) => {
    // Paint that is kept long and never repainted for disocclusion, so the moving disc leaves a visible smear.
    const fixture = new PaintFixture(device, { seed: 5, injectionRate: 0.05, disocclusionInjection: 0 });
    try {
        const frames = movingDiscFrames(6, 3);
        const last = frames.at(-1)!;
        await fixture.renderAll(frames);
        const painted = await fixture.render(last);
        expectEq(changedPixels(painted, last.source.data) > 100, true, "the canvas holds paint from earlier frames");

        // A cleared canvas paints the next frame from its source exactly (strength 1).
        fixture.pass.resetHistory();
        expectEq(bitwiseEqual(await fixture.render(last), last.source.data), true, "resetHistory clears the canvas");
        await fixture.renderAll(frames);
        resetGraphHistory(fixture.graph);
        expectEq(bitwiseEqual(await fixture.render(last), last.source.data), true, "resetGraphHistory clears the canvas");

        expectEq(fixture.pass.historyBytes, kWidth * kHeight * 16 * 2, "one RGBA32Float canvas attachment, two slots");
        fixture.pass.dispose(device.renderContext);
        expectEq(fixture.pass.historyBytes, 0, "dispose releases the canvas");
        expectEq(bitwiseEqual(await fixture.render(last), last.source.data), true, "after dispose the canvas starts afresh");
    } finally {
        fixture.dispose();
    }

    const kSmallWidth = 64;
    const kSmallHeight = 32;
    const resized = new PaintFixture(device, {});
    try {
        await resized.renderAll([{ source: kPattern }, { source: kGreyFrame }]);
        const small = makeFrame((x, y) => [x / kSmallWidth, y / kSmallHeight, 0.25, 1], kSmallWidth, kSmallHeight);
        resized.graph.onResize(kSmallWidth, kSmallHeight);
        expectEq(bitwiseEqual(await resized.render({ source: small }), small.data), true, "a resize clears the canvas");
        expectEq(resized.pass.historyBytes, kSmallWidth * kSmallHeight * 16 * 2, "the canvas follows the frame size");
    } finally {
        resized.dispose();
    }
});

gpuTest("PaintCanvasAdvection.zeroStrengthAndZeroAdvectionAreIdentities", async ({ device }) => {
    const frames = movingDiscFrames(6, 4).map((frame) => {
        const data = frame.source.data.slice();
        for (let offset = 3; offset < data.length; offset += 4) data[offset] = 0.5;
        return { ...frame, source: { ...frame.source, data } };
    });
    const bypass = new PaintFixture(device, { strength: 0, seed: 3 });
    const reference = new PaintCanvasReference(kWidth, kHeight, settingsOf({ strength: 0, seed: 3 }));
    try {
        let identity = true;
        for (const frame of frames) {
            identity &&= bitwiseEqual(await bypass.render(frame), frame.source.data);
            reference.step(frame);
        }
        expectEq(identity, true, "strength 0 returns src bit for bit, alpha included");
        // The canvas kept advecting underneath: raising strength shows the reference canvas.
        bypass.pass.setProperties(new Properties({ strength: 1 }));
        reference.settings = settingsOf({ seed: 3 });
        const next = frames.at(-1)!;
        const error = maxDifference(await bypass.render(next), reference.step(next).data);
        expectEq(error < kReferenceTolerance, true, `the hidden canvas kept updating (error ${error})`);
    } finally {
        bypass.dispose();
    }

    // stepScale 0: a constant motion field moves nothing, so the result equals a run without motion vectors.
    const motion = uniformMotion(4, 2);
    const frozen = new PaintFixture(device, { stepScale: 0, injectionRate: 0.3 });
    const still = new PaintFixture(device, { stepScale: 0, injectionRate: 0.3 });
    const stateless = new PaintFixture(device, { injectionRate: 1, strokeJitter: 1 });
    try {
        let same = true;
        let repainted = true;
        for (const source of [kPattern, kGreyFrame, kPattern]) {
            same &&= bitwiseEqual(await frozen.render({ source, motion }), await still.render({ source }));
            repainted &&= bitwiseEqual(await stateless.render({ source, motion }), source.data);
        }
        expectEq(same, true, "stepScale 0 ignores the motion field (bitwise)");
        expectEq(repainted, true, "injectionRate 1 renders every frame as the source (bitwise)");
    } finally {
        frozen.dispose();
        still.dispose();
        stateless.dispose();
    }
});

gpuTest("PaintCanvasAdvection.strokeNoiseFollowsTheSeed", async ({ device }) => {
    // Horizontal motion over the pattern: the bristle noise varies by row, so rows advect by different lengths.
    const motion = uniformMotion(3, 0);
    const frames: PaintInputs[] = [{ source: kPattern, motion }, ...Array.from({ length: 4 }, () => ({ source: kGreyFrame, motion }))];
    const render = async (properties: Record<string, unknown>): Promise<Float32Array> => {
        const fixture = new PaintFixture(device, { ...kTransportOnly, ...properties });
        try {
            return (await fixture.renderAll(frames)).at(-1)!;
        } finally {
            fixture.dispose();
        }
    };
    const seedA = await render({ seed: 1, strokeJitter: 0.6 });
    const seedARepeat = await render({ seed: 1, strokeJitter: 0.6 });
    const seedB = await render({ seed: 2, strokeJitter: 0.6 });
    expectEq(bitwiseEqual(seedA, seedARepeat), true, "the same seed repeats the strokes bit for bit");
    const moved = changedPixels(seedA, seedB);
    expectEq(moved > 0.3 * kWidth * kHeight, true, `another seed moves the strokes (${moved} pixels differ)`);
    const plainA = await render({ seed: 1, strokeJitter: 0 });
    const plainB = await render({ seed: 2, strokeJitter: 0 });
    expectEq(bitwiseEqual(plainA, plainB), true, "without stroke jitter the seed has no effect");
    expectEq(changedPixels(seedA, plainA) > 0.3 * kWidth * kHeight, true, "the strokes change the smear");
});

gpuTest("PaintCanvasAdvection.freshGraphsRepeatBitwise", async ({ device }) => {
    const flow = swirlFlow();
    const frames = movingDiscFrames(8, 3).map((frame) => ({ ...frame, flow }));
    const first = new PaintFixture(device, { seed: 9 });
    const second = new PaintFixture(device, { seed: 9 });
    try {
        const a = await first.renderAll(frames);
        const b = await second.renderAll(frames);
        expectEq(
            a.every((output, index) => bitwiseEqual(output, b[index]!)),
            true,
            "two fresh graphs render the same 8-frame sequence bit for bit",
        );
    } finally {
        first.dispose();
        second.dispose();
    }
});

gpuTest("PaintCanvasAdvection.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new PaintCanvasAdvection(device, new Properties({ stepScale: 0.5, boundary: "Clamp", seed: 17 }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { strength: 1.5 },
        { stepScale: -0.1 },
        { stepScale: 5 },
        { flowWeight: Number.NaN },
        { injectionRate: 2 },
        { motionInjection: -1 },
        { disocclusionInjection: "high" },
        { boundary: "Wrap" },
        { boundary: 0 },
        { strokeJitter: 1.2 },
        { strokeWidth: 0.5 },
        { seed: -1 },
        { seed: 2 ** 32 },
        { seed: 0.5 },
        { reset: true },
        // A valid change in the same update must not be applied either.
        { injectionRate: 0.3, strokeWidth: 100 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips through setProperties");
    const defaults = new PaintCanvasAdvection(device, new Properties({}));
    expectEq(JSON.stringify(defaults.settings), JSON.stringify(kDefaultPaintCanvasAdvection), "an empty update keeps the defaults");
});
