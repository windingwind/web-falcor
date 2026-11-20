/**
 * CharcoalErasure tests on synthetic frames uploaded as the pass's src input, one frame per execute like a presentation
 * loop. Expectations come from CharcoalCanvasReference (the float64 CPU reference of the canvas) and from the closed-form
 * ghost curve (1 - erasureEfficiency) (1 - ghostDecay)^k. Ghost tests draw black charcoal on white paper without grain,
 * so the output is 1 - density and densities can be read directly.
 */
import { Properties, RenderGraph, type Device, type Texture } from "@web-falcor/falcor";
import {
    CharcoalCanvasReference,
    CharcoalErasure,
    PropertyReader,
    kDefaultCharcoalErasure,
    readCharcoalErasureSettings,
    resetGraphHistory,
    type CharcoalErasureSettings,
    type CharcoalFrame,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

const kWidth = 96;
const kHeight = 64;
// float32 shader arithmetic against the float64 reference, accumulated over a few redraws of the canvas.
const kReferenceTolerance = 2e-4;
// The closed-form ghost curve is a handful of float32 multiplies.
const kGhostTolerance = 1e-5;
// Black charcoal on white paper, even tone: the output is 1 - density.
const kPlainSheet: Readonly<Record<string, unknown>> = {
    grainStrength: 0,
    paperColour: [1, 1, 1],
    charcoalColour: [0, 0, 0],
};

/** The pass in a one-pass graph; frames are uploaded once and rebound only when they change. */
class CharcoalFixture {
    readonly graph: RenderGraph;
    readonly pass: CharcoalErasure;
    private readonly mTextures = new Map<CharcoalFrame, Texture>();
    private mBound: Texture | null = null;

    constructor(
        private readonly mDevice: Device,
        properties: Record<string, unknown>,
        width = kWidth,
        height = kHeight,
    ) {
        this.pass = new CharcoalErasure(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, "CharcoalErasureTest");
        this.graph.onResize(width, height);
        this.graph.addPass(this.pass, "Charcoal");
        this.graph.markOutput("Charcoal.dst");
    }

    /** Executes one frame and reads dst back. */
    async render(frame: CharcoalFrame): Promise<Float32Array> {
        let texture = this.mTextures.get(frame);
        if (!texture) {
            texture = rgbaTexture(this.mDevice, frame.width, frame.height, frame.data);
            this.mTextures.set(frame, texture);
        }
        if (texture !== this.mBound) {
            this.graph.setInput("Charcoal.src", texture);
            this.mBound = texture;
        }
        this.graph.execute(this.mDevice.renderContext);
        return read(this.mDevice, this.graph.getOutput("Charcoal.dst")!);
    }

    /** Renders every frame in order and returns the outputs. */
    async renderAll(frames: readonly CharcoalFrame[]): Promise<Float32Array[]> {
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
}

/** The settings a property record gives on top of the pass defaults (as the pass reads them). */
function settingsOf(properties: Record<string, unknown>): CharcoalErasureSettings {
    const reader = new PropertyReader("CharcoalErasure", new Properties(properties as never));
    const settings = readCharcoalErasureSettings(reader, kDefaultCharcoalErasure);
    reader.rejectUnknown();
    return settings;
}

/** The first frame of a fresh pass (a clean sheet), with the pass released afterwards. */
async function renderFresh(
    device: Device,
    properties: Record<string, unknown>,
    frame: CharcoalFrame,
    width = kWidth,
    height = kHeight,
): Promise<Float32Array> {
    const fixture = new CharcoalFixture(device, properties, width, height);
    try {
        return await fixture.render(frame);
    } finally {
        fixture.dispose();
    }
}

/** A frame whose pixel (x, y) is `colorAt(x, y)`, alpha 1. */
function makeFrame(colorAt: (x: number, y: number) => number, width = kWidth, height = kHeight): CharcoalFrame {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const value = colorAt(x, y);
            data.set([value, value, value, 1], (y * width + x) * 4);
        }
    }
    return { width, height, data };
}

/** White frame with a black square of `size` pixels, top-left corner at (left, top). */
function squareFrame(left: number, top: number, size: number): CharcoalFrame {
    return makeFrame((x, y) => (x >= left && x < left + size && y >= top && y < top + size ? 0 : 1));
}

/** A dark disc moving `step` pixels per frame over a horizontal grey ramp (every tone from black to white). */
function movingDiscFrames(count: number, step: number): CharcoalFrame[] {
    const kRadius = 9;
    return Array.from({ length: count }, (_, frame) => {
        const centerX = 16 + frame * step;
        return makeFrame((x, y) => {
            const inside = (x - centerX) ** 2 + (y - 32) ** 2 <= kRadius ** 2;
            return inside ? 0.01 : (x + 0.5) / kWidth;
        });
    });
}

/** Largest absolute difference over every channel. */
function maxDifference(a: Float32Array, b: Float32Array): number {
    let largest = 0;
    for (let index = 0; index < a.length; index++) largest = Math.max(largest, Math.abs(a[index]! - b[index]!));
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

/** Charcoal density at (x, y) of a plain-sheet output. */
function density(output: Float32Array, x: number, y: number): number {
    return 1 - output[(y * kWidth + x) * 4]!;
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

gpuTest("CharcoalErasure.matchesCpuReferenceWhileShapeMoves", async ({ device }) => {
    const properties = { seed: 7, smudge: 0.5, ghostDecay: 0.1 };
    const fixture = new CharcoalFixture(device, properties);
    const reference = new CharcoalCanvasReference(kWidth, kHeight, settingsOf(properties));
    try {
        let worst = 0;
        for (const frame of movingDiscFrames(10, 3)) {
            const output = await fixture.render(frame);
            worst = Math.max(worst, maxDifference(output, reference.step(frame).data));
        }
        expectEq(worst < kReferenceTolerance, true, `every frame matches the CPU canvas reference (largest error ${worst})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("CharcoalErasure.ghostDecaysAlongTheCurveAndNewShapeIsSolid", async ({ device }) => {
    const kEfficiency = 0.6;
    const kDecay = 0.1;
    // A 20-pixel square: smudging needs 10 redraws to reach its centre from the edge, so k <= 8 reads a pure ghost.
    const fixture = new CharcoalFixture(device, { ...kPlainSheet, erasureEfficiency: kEfficiency, ghostDecay: kDecay, smudge: 0.25 });
    try {
        await fixture.render(squareFrame(8, 20, 20));
        const moved = squareFrame(60, 20, 20);
        let worstGhost = 0;
        let solid = true;
        for (let k = 0; k <= 8; k++) {
            const output = await fixture.render(moved);
            const expected = (1 - kEfficiency) * Math.pow(1 - kDecay, k);
            worstGhost = Math.max(worstGhost, Math.abs(density(output, 18, 30) - expected));
            for (let y = 20; y < 40; y++) for (let x = 60; x < 80; x++) solid &&= density(output, x, y) === 1;
        }
        expectEq(worstGhost < kGhostTolerance, true, `ghost density follows 0.4 * 0.9^k for k = 0..8 (error ${worstGhost})`);
        expectEq(solid, true, "the square at its new place is solid charcoal in every frame");
    } finally {
        fixture.dispose();
    }
});

gpuTest("CharcoalErasure.movingShapeLeavesAFadingWake", async ({ device }) => {
    const properties = { ...kPlainSheet, erasureEfficiency: 0.5, ghostDecay: 0.2, smudge: 0 };
    const fixture = new CharcoalFixture(device, properties);
    const reference = new CharcoalCanvasReference(kWidth, kHeight, settingsOf(properties));
    try {
        // An 8-pixel square moving 8 pixels per frame: each frame uncovers one square-sized patch of the wake.
        const frames = Array.from({ length: 8 }, (_, frame) => squareFrame(4 + 8 * frame, 28, 8));
        let output: Float32Array = new Float32Array(0);
        let worst = 0;
        for (const frame of frames) {
            output = await fixture.render(frame);
            worst = Math.max(worst, maxDifference(output, reference.step(frame).data));
        }
        // After the last frame the square covers x 60..67; the patch uncovered k frames ago holds 0.5 * 0.8^k.
        let wakeError = 0;
        for (let age = 0; age < 7; age++) {
            const x = 52 - 8 * age + 4;
            wakeError = Math.max(wakeError, Math.abs(density(output, x, 32) - 0.5 * Math.pow(0.8, age)));
        }
        let ahead = true;
        for (let x = 68; x < kWidth; x++) ahead &&= density(output, x, 32) === 0;
        expectEq(worst < kGhostTolerance, true, `every frame matches the CPU reference (error ${worst})`);
        expectEq(wakeError < kGhostTolerance, true, `the wake fades with its age behind the square (error ${wakeError})`);
        expectEq(ahead, true, "no ghost ahead of the square");
    } finally {
        fixture.dispose();
    }
});

gpuTest("CharcoalErasure.staticSceneConvergesAndStoppedShapeFades", async ({ device }) => {
    const still = new CharcoalFixture(device, { seed: 3 });
    const stopped = new CharcoalFixture(device, { ...kPlainSheet, erasureEfficiency: 0.5, ghostDecay: 0.5, smudge: 0.25 });
    try {
        const disc = movingDiscFrames(1, 0)[0]!;
        const first = await still.render(disc);
        let stable = true;
        for (let frame = 1; frame < 5; frame++) stable &&= bitwiseEqual(await still.render(disc), first);
        expectEq(stable, true, "a static frame renders the same canvas from the first frame on (bitwise)");

        await stopped.render(squareFrame(10, 20, 20));
        const rest = squareFrame(50, 20, 20);
        const settled = await renderFresh(device, { ...kPlainSheet }, rest);
        const residuals: number[] = [];
        for (let frame = 0; frame < 14; frame++) residuals.push(maxDifference(await stopped.render(rest), settled));
        const decreasing = residuals.every((value, index) => index === 0 || value <= residuals[index - 1]!);
        expectEq(decreasing, true, `the ghost of a stopped shape only fades (${residuals.map((value) => value.toFixed(5)).join(", ")})`);
        expectEq(residuals.at(-1)! < 1e-4, true, `the canvas converges to the plain drawing (${residuals.at(-1)})`);
    } finally {
        still.dispose();
        stopped.dispose();
    }
});

gpuTest("CharcoalErasure.resetStartsACleanSheet", async ({ device }) => {
    const fixture = new CharcoalFixture(device, { seed: 5 });
    try {
        const frames = movingDiscFrames(6, 4);
        const last = frames.at(-1)!;
        const clean = await renderFresh(device, { seed: 5 }, last);
        await fixture.renderAll(frames);
        const ghosted = await fixture.render(last);
        expectEq(changedPixels(ghosted, clean) > 100, true, "the moving disc left ghosts on the canvas");

        fixture.pass.resetHistory();
        expectEq(bitwiseEqual(await fixture.render(last), clean), true, "resetHistory gives a clean sheet (bitwise)");
        await fixture.renderAll(frames);
        resetGraphHistory(fixture.graph);
        expectEq(bitwiseEqual(await fixture.render(last), clean), true, "resetGraphHistory gives a clean sheet (bitwise)");

        expectEq(fixture.pass.historyBytes, kWidth * kHeight * 2 * 4 * 2, "two R32Float canvas attachments, two slots");
        fixture.pass.dispose(device.renderContext);
        expectEq(fixture.pass.historyBytes, 0, "dispose releases the canvas");
        expectEq(bitwiseEqual(await fixture.render(last), clean), true, "after dispose the pass starts a clean sheet");

        const smallWidth = 48;
        const smallHeight = 32;
        const small = makeFrame((x) => (x < 24 ? 0.05 : 0.6), smallWidth, smallHeight);
        const smallClean = await renderFresh(device, { seed: 5 }, small, smallWidth, smallHeight);
        fixture.graph.onResize(smallWidth, smallHeight);
        expectEq(bitwiseEqual(await fixture.render(small), smallClean), true, "a resize starts a clean sheet");
        expectEq(fixture.pass.historyBytes, smallWidth * smallHeight * 2 * 4 * 2, "the canvas follows the frame size");
    } finally {
        fixture.dispose();
    }
});

gpuTest("CharcoalErasure.grainFollowsTheSeed", async ({ device }) => {
    // Mid grey: the tooth decides where light pressure catches.
    const grey = makeFrame(() => 0.2);
    const render = (properties: Record<string, unknown>): Promise<Float32Array> => renderFresh(device, properties, grey);
    const seedA = await render({ seed: 1, grainStrength: 0.9 });
    const seedARepeat = await render({ seed: 1, grainStrength: 0.9 });
    const seedB = await render({ seed: 2, grainStrength: 0.9 });
    const expected = new CharcoalCanvasReference(kWidth, kHeight, settingsOf({ seed: 1, grainStrength: 0.9 })).step(grey);
    expectEq(bitwiseEqual(seedA, seedARepeat), true, "the same seed repeats the grain bit for bit");
    expectEq(changedPixels(seedA, seedB) > 0.5 * kWidth * kHeight, true, "another seed moves the grain");
    const error = maxDifference(seedA, expected.data);
    expectEq(error < kReferenceTolerance, true, `the grain matches the CPU paper tooth (error ${error})`);

    let darkest = Infinity;
    let lightest = -Infinity;
    for (let offset = 0; offset < seedA.length; offset += 4) {
        darkest = Math.min(darkest, seedA[offset]!);
        lightest = Math.max(lightest, seedA[offset]!);
    }
    expectEq(lightest - darkest > 0.2, true, `the tooth shows as grain (red spans ${darkest} to ${lightest})`);
    const evenA = await render({ seed: 1, grainStrength: 0 });
    const evenB = await render({ seed: 2, grainStrength: 0 });
    expectEq(bitwiseEqual(evenA, evenB), true, "without grain the seed has no effect");
});

gpuTest("CharcoalErasure.freshGraphsRepeatBitwise", async ({ device }) => {
    const frames = movingDiscFrames(8, 3);
    const first = new CharcoalFixture(device, { seed: 9 });
    const second = new CharcoalFixture(device, { seed: 9 });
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

gpuTest("CharcoalErasure.zeroStrengthAndCleanErasureAreIdentities", async ({ device }) => {
    const frames = movingDiscFrames(6, 4).map((frame) => {
        const data = frame.data.slice();
        for (let offset = 3; offset < data.length; offset += 4) data[offset] = 0.5;
        return { ...frame, data };
    });
    const bypass = new CharcoalFixture(device, { strength: 0 });
    const reference = new CharcoalCanvasReference(kWidth, kHeight, settingsOf({ strength: 0 }));
    const cleanErasure = new CharcoalFixture(device, { erasureEfficiency: 1, seed: 4 });
    try {
        let identity = true;
        for (const frame of frames) {
            identity &&= bitwiseEqual(await bypass.render(frame), frame.data);
            reference.step(frame);
        }
        expectEq(identity, true, "strength 0 returns src bit for bit, alpha included");
        // The canvas kept drawing underneath: raising strength shows the ghosts the hidden frames left.
        bypass.pass.setProperties(new Properties({ strength: 1 }));
        reference.settings = settingsOf({});
        const next = frames.at(-1)!;
        const error = maxDifference(await bypass.render(next), reference.step(next).data);
        expectEq(error < kReferenceTolerance, true, `the hidden canvas kept updating (error ${error})`);

        let stateless = true;
        for (const frame of frames) {
            const clean = await renderFresh(device, { erasureEfficiency: 1, seed: 4 }, frame);
            stateless &&= bitwiseEqual(await cleanErasure.render(frame), clean);
        }
        expectEq(stateless, true, "erasureEfficiency 1 leaves no ghosts: every frame is the stateless drawing (bitwise)");
    } finally {
        bypass.dispose();
        cleanErasure.dispose();
    }
});

gpuTest("CharcoalErasure.redrawCadenceHoldsTheDrawing", async ({ device }) => {
    const properties = { redrawInterval: 3, seed: 2 };
    const fixture = new CharcoalFixture(device, properties);
    const reference = new CharcoalCanvasReference(kWidth, kHeight, settingsOf(properties));
    try {
        const frames = movingDiscFrames(7, 4);
        const outputs = await fixture.renderAll(frames);
        const expected = frames.map((frame) => reference.step(frame).data);
        expectEq(bitwiseEqual(outputs[1]!, outputs[0]!) && bitwiseEqual(outputs[2]!, outputs[0]!), true, "frames 1 and 2 hold frame 0");
        expectEq(bitwiseEqual(outputs[4]!, outputs[3]!) && bitwiseEqual(outputs[5]!, outputs[3]!), true, "frames 4 and 5 hold frame 3");
        expectEq(changedPixels(outputs[3]!, outputs[0]!) > 100, true, "frame 3 redraws the moved disc");
        const error = Math.max(...outputs.map((output, index) => maxDifference(output, expected[index]!)));
        expectEq(error < kReferenceTolerance, true, `the held sequence matches the CPU reference (error ${error})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("CharcoalErasure.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new CharcoalErasure(device, new Properties({ erasureEfficiency: 0.4, pressureCurve: "Gamma", seed: 17 }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { strength: 1.5 },
        { pressure: -0.1 },
        { pressureCurve: "Cubic" },
        { pressureCurve: 1 },
        { contrast: 0 },
        { grainScale: 0.5 },
        { grainStrength: Number.NaN },
        { erasureEfficiency: 2 },
        { ghostDecay: -0.5 },
        { smudge: "soft" },
        { redrawInterval: 0 },
        { redrawInterval: 1.5 },
        { seed: -1 },
        { seed: 2 ** 32 },
        { paperColour: [1, 1] },
        { charcoalColour: [0, 0, 2] },
        { reset: true },
        // A valid change in the same update must not be applied either.
        { ghostDecay: 0.2, smudge: 3 },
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
    const defaults = new CharcoalErasure(device, new Properties({}));
    expectEq(JSON.stringify(defaults.settings), JSON.stringify(kDefaultCharcoalErasure), "an empty update keeps the defaults");
});
