/**
 * TransformVideoFeedback on synthetic frames whose expected output is computed on the CPU:
 * identity and first frame after reset, per-frame parity for every edge rule and composite, a bright square that
 * travels along the predicted zoom/rotation path, keyed foreground, luminance-preserving hue rotation, bounded gain,
 * cold-versus-replay determinism, resize and disposal, live parameter changes and atomic property validation.
 */

import { Properties, type Device, type PropertyValue } from "@web-falcor/falcor";
import { FeedbackComposite, FeedbackEdge, TransformVideoFeedback } from "@web-falcor/render-passes";
import { expectEq, gpuTest, saveArtifact } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";
import {
    SinglePassHarness,
    applyFeedbackColor,
    compositeFeedback,
    displayBytes,
    feedbackSourcePosition,
    forwardFeedbackPosition,
    makeFrame,
    maxAbsDifference,
    pixelTransform,
    rec709Luminance,
    rejects,
    sampleFrameBilinear,
    texelAt,
    throwsError,
    type Frame,
    type Rgb,
    type Rgba,
    type Vec2,
} from "./feedback-helpers.js";

const kPassId = "Feedback";
// A 4:3 frame, so rotation errors from non-square pixels would show.
const kWidth = 64;
const kHeight = 48;
// Bytes of one RGBA32Float texel; the history holds the previous output plus the current write slot.
const kTexelBytes = 16;
const kHistorySlots = 2;
// GPU sin/cos and float32 positions differ from the float64 reference by far less than this on smooth fixtures,
// while a wrong edge rule, composite or transform direction differs by more than 0.05.
const kParityTolerance = 1e-3;
// Bilinear resampling moves a blob's centroid by a small fraction of a pixel per step.
const kCentroidTolerancePixels = 0.5;

/** Every recipe value that the CPU reference needs, as plain data. */
interface FeedbackRecipe {
    amount: number;
    compositeMode: FeedbackComposite;
    edgeMode: FeedbackEdge;
    zoom: number;
    rotation: number;
    translation: Vec2;
    pivot: Vec2;
    gain: number;
    hueRotation: number;
    saturation: number;
    feedbackCeiling: number;
}

/** A strong recipe that pulls samples from outside the frame, so the edge rule matters. */
const kStrongRecipe: FeedbackRecipe = {
    amount: 0.7,
    compositeMode: FeedbackComposite.Mix,
    edgeMode: FeedbackEdge.Black,
    zoom: 0.8,
    rotation: 0.3,
    translation: [0.1, -0.05],
    pivot: [0.4, 0.6],
    gain: 0.9,
    hueRotation: 0.5,
    saturation: 0.8,
    feedbackCeiling: 4,
};

/** Recipe as pass properties (enums by name), plus any `extra` properties such as a key. */
function recipeProperties(recipe: FeedbackRecipe, extra: Record<string, PropertyValue> = {}): Properties {
    return new Properties({
        ...extra,
        ...recipe,
        compositeMode: FeedbackComposite[recipe.compositeMode]!,
        edgeMode: FeedbackEdge[recipe.edgeMode]!,
        translation: [...recipe.translation],
        pivot: [...recipe.pivot],
    });
}

/** CPU expectation of one unkeyed frame: the live frame composited over the transformed, recolored previous output. */
function referenceStep(previous: Frame, live: Frame, recipe: FeedbackRecipe): Frame {
    const transform = pixelTransform(recipe, recipe.pivot, live.width, live.height);
    const color = { gain: recipe.gain, hueRotation: recipe.hueRotation, saturation: recipe.saturation, ceiling: recipe.feedbackCeiling };
    return makeFrame(live.width, live.height, (x, y) => {
        const liveTexel = texelAt(live, x, y);
        const fetched = sampleFrameBilinear(previous, feedbackSourcePosition(transform, [x + 0.5, y + 0.5]), recipe.edgeMode);
        const feedback = applyFeedbackColor(color, [fetched[0], fetched[1], fetched[2]]);
        const composite = compositeFeedback(recipe.compositeMode, [liveTexel[0], liveTexel[1], liveTexel[2]], feedback, recipe.amount);
        return [...composite, liveTexel[3]];
    });
}

/** Smooth color ramps with varying alpha; `phase` shifts the ramps so consecutive live frames differ. */
function rampFrame(width: number, height: number, phase = 0): Frame {
    return makeFrame(width, height, (x, y) => [
        0.5 + 0.4 * Math.sin(0.15 * x + phase),
        (y + 0.5) / height,
        0.3 + 0.2 * Math.cos(0.1 * (x + y) - phase),
        0.25 + 0.25 * (x % 4),
    ]);
}

/** A frame that is `inside` within the rectangle [left, right) x [top, bottom) and `outside` elsewhere. */
function rectangleFrame(width: number, height: number, rectangle: [number, number, number, number], inside: Rgba, outside: Rgba): Frame {
    const [left, top, right, bottom] = rectangle;
    return makeFrame(width, height, (x, y) => (x >= left && x < right && y >= top && y < bottom ? inside : outside));
}

/** Intensity-weighted centroid of the red channel, in pixel units (texel centres at half-integers). */
function redCentroid(frame: Frame): Vec2 {
    let total = 0;
    let sumX = 0;
    let sumY = 0;
    for (let y = 0; y < frame.height; y++) {
        for (let x = 0; x < frame.width; x++) {
            const red = texelAt(frame, x, y)[0];
            total += red;
            sumX += red * (x + 0.5);
            sumY += red * (y + 0.5);
        }
    }
    return [sumX / total, sumY / total];
}

/** Share of texels where two frames differ in any channel. */
function differingShare(a: Frame, b: Frame): number {
    let differing = 0;
    for (let texel = 0; texel < a.width * a.height; texel++) {
        for (let channel = 0; channel < 4; channel++) {
            if (a.data[texel * 4 + channel] !== b.data[texel * 4 + channel]) {
                differing++;
                break;
            }
        }
    }
    return differing / (a.width * a.height);
}

/** A fresh pass in its own one-pass graph. */
function newHarness(
    device: Device,
    properties: Properties,
    width = kWidth,
    height = kHeight,
): { pass: TransformVideoFeedback; harness: SinglePassHarness } {
    const pass = new TransformVideoFeedback(device, properties);
    return { pass, harness: new SinglePassHarness(device, pass, kPassId, width, height) };
}

gpuTest("TransformVideoFeedback.identityAndFirstFrameAfterReset", async ({ device }) => {
    const { pass, harness } = newHarness(device, new Properties({ amount: 0 }));
    for (let frameIndex = 0; frameIndex < 3; frameIndex++) {
        const live = rampFrame(kWidth, kHeight, frameIndex);
        const output = await harness.render(live);
        expectEq(bitwiseEqual(output.data, live.data), true, `amount 0 copies src exactly (frame ${frameIndex})`);
    }

    pass.setProperties(new Properties({ amount: 0.85 }));
    const live = rampFrame(kWidth, kHeight, 3);
    const withFeedback = await harness.render(live);
    expectEq(bitwiseEqual(withFeedback.data, live.data), false, "feedback changes the frame once amount > 0");
    let alphaPreserved = true;
    for (let texel = 0; texel < kWidth * kHeight; texel++) alphaPreserved &&= withFeedback.data[texel * 4 + 3] === live.data[texel * 4 + 3];
    expectEq(alphaPreserved, true, "alpha is the live alpha");

    pass.resetHistory();
    const afterReset = await harness.render(live);
    expectEq(bitwiseEqual(afterReset.data, live.data), true, "first frame after resetHistory() is src exactly");
});

gpuTest("TransformVideoFeedback.matchesCpuReferenceForEveryEdgeAndComposite", async ({ device }) => {
    const { pass, harness } = newHarness(device, new Properties({}));
    const firstLive = rampFrame(kWidth, kHeight, 0);
    const secondLive = rampFrame(kWidth, kHeight, 1.3);
    const edges = [FeedbackEdge.Black, FeedbackEdge.Clamp, FeedbackEdge.Mirror, FeedbackEdge.Wrap];
    const composites = [FeedbackComposite.Mix, FeedbackComposite.Add, FeedbackComposite.Max];
    const errors: string[] = [];
    const referenceDifferences: number[] = [];
    let previousReference: Frame | null = null;
    for (const edgeMode of edges) {
        for (const compositeMode of composites) {
            const recipe: FeedbackRecipe = { ...kStrongRecipe, edgeMode, compositeMode };
            pass.setProperties(recipeProperties(recipe));
            pass.resetHistory();
            const first = await harness.render(firstLive);
            const second = await harness.render(secondLive);
            const expected = referenceStep(first, secondLive, recipe);
            const error = maxAbsDifference(second, expected);
            errors.push(`${FeedbackEdge[edgeMode]}/${FeedbackComposite[compositeMode]} ${error.toExponential(1)}`);
            expectEq(error < kParityTolerance, true, `${FeedbackEdge[edgeMode]}/${FeedbackComposite[compositeMode]} matches the CPU step`);
            if (previousReference) referenceDifferences.push(maxAbsDifference(expected, previousReference));
            previousReference = expected;
        }
    }
    log(`TransformVideoFeedback parity max error: ${errors.join(", ")}`);
    // Sensitivity: every mode combination produces a visibly different frame from its predecessor.
    expectEq(Math.min(...referenceDifferences) > 0.05, true, "each edge/composite combination changes the result");
});

gpuTest("TransformVideoFeedback.brightSquareFollowsPredictedPath", async ({ device }) => {
    const width = 96;
    const height = 72;
    const iterations = 6;
    const recipe: FeedbackRecipe = {
        amount: 1,
        compositeMode: FeedbackComposite.Mix,
        edgeMode: FeedbackEdge.Black,
        zoom: 0.95,
        rotation: 0.25,
        translation: [0.01, 0],
        pivot: [0.45, 0.55],
        gain: 1,
        hueRotation: 0,
        saturation: 1,
        feedbackCeiling: 16,
    };
    const { harness } = newHarness(device, recipeProperties(recipe), width, height);
    // A 3x3 HDR square seeds the history on the first frame; afterwards the live frame is black and amount 1 shows
    // only the feedback, so the square's position after N frames is N forward steps of the transform.
    const squareLeft = 68;
    const squareTop = 28;
    const squareSize = 3;
    const seed = rectangleFrame(
        width,
        height,
        [squareLeft, squareTop, squareLeft + squareSize, squareTop + squareSize],
        [8, 8, 8, 1],
        [0, 0, 0, 1],
    );
    const black = makeFrame(width, height, () => [0, 0, 0, 1]);
    let output = await harness.render(seed);
    const transform = pixelTransform(recipe, recipe.pivot, width, height);
    let expected: Vec2 = [squareLeft + squareSize / 2, squareTop + squareSize / 2];
    const path: string[] = [];
    for (let iteration = 1; iteration <= iterations; iteration++) {
        output = await harness.render(black);
        expected = forwardFeedbackPosition(transform, expected);
        const centroid = redCentroid(output);
        const distance = Math.hypot(centroid[0] - expected[0], centroid[1] - expected[1]);
        path.push(
            `${iteration}: (${centroid[0].toFixed(2)}, ${centroid[1].toFixed(2)}) vs (${expected[0].toFixed(2)}, ${expected[1].toFixed(2)})`,
        );
        expectEq(distance < kCentroidTolerancePixels, true, `square centroid on the predicted path after ${iteration} frames`);
    }
    log(`TransformVideoFeedback square path: ${path.join("; ")}`);
    const start: Vec2 = [squareLeft + squareSize / 2, squareTop + squareSize / 2];
    const travelled = Math.hypot(expected[0] - start[0], expected[1] - start[1]);
    expectEq(travelled > 10, true, "the path is long enough to distinguish rotation direction and zoom");
});

gpuTest("TransformVideoFeedback.keyedForegroundStaysLive", async ({ device }) => {
    const strong = { ...kStrongRecipe, amount: 1 };
    const keyRectangle: [number, number, number, number] = [20, 10, 40, 30];
    const insideKey = (x: number, y: number) => x >= keyRectangle[0] && x < keyRectangle[2] && y >= keyRectangle[1] && y < keyRectangle[3];

    /** Renders four moving live frames and checks the keyed region is live, bit for bit, and the rest is feedback. */
    const checkKey = async (
        label: string,
        properties: Properties,
        liveAt: (frameIndex: number) => Frame,
        mask?: Frame,
        maskIsScalar = false,
    ) => {
        const { harness } = newHarness(device, properties);
        let live = liveAt(0);
        let output = await harness.render(live, mask, maskIsScalar);
        for (let frameIndex = 1; frameIndex < 4; frameIndex++) {
            live = liveAt(frameIndex);
            output = await harness.render(live, mask, maskIsScalar);
        }
        let keyedExact = true;
        let unkeyedChanged = 0;
        let unkeyedCount = 0;
        for (let y = 0; y < kHeight; y++) {
            for (let x = 0; x < kWidth; x++) {
                const same = texelAt(output, x, y).every((value, channel) => Object.is(value, texelAt(live, x, y)[channel]));
                if (insideKey(x, y)) keyedExact &&= same;
                else {
                    unkeyedCount++;
                    if (!same) unkeyedChanged++;
                }
            }
        }
        log(`TransformVideoFeedback key ${label}: keyed exact ${keyedExact}, unkeyed changed ${unkeyedChanged}/${unkeyedCount}`);
        expectEq(keyedExact, true, `${label}: keyed foreground equals src exactly`);
        expectEq(unkeyedChanged / unkeyedCount > 0.5, true, `${label}: background shows the feedback`);
    };

    const coverage = rectangleFrame(kWidth, kHeight, keyRectangle, [1, 0, 0, 1], [0, 0, 0, 1]);
    await checkKey("Mask", recipeProperties(strong, { keyMode: "Mask" }), (index) => rampFrame(kWidth, kHeight, index), coverage);

    // SubsetRaster codes: 1 = subset visible (foreground), 2 = subset hidden behind other geometry (background).
    const kSubsetVisible = 1;
    const kSubsetHidden = 2;
    const subsetCodes = makeFrame(kWidth, kHeight, (x, y) => [insideKey(x, y) ? kSubsetVisible : y >= 36 ? kSubsetHidden : 0, 0, 0, 0]);
    await checkKey(
        "SubsetMask",
        recipeProperties(strong, { keyMode: "SubsetMask" }),
        (index) => rampFrame(kWidth, kHeight, index),
        subsetCodes,
        true,
    );

    // Luma key: the rectangle is brighter than the threshold, the ramp around it is darker.
    const keyThreshold = 2;
    const brightSubject = (index: number) => {
        const ramp = rampFrame(kWidth, kHeight, index);
        return makeFrame(kWidth, kHeight, (x, y) => (insideKey(x, y) ? [4, 3, 2 + 0.1 * index, 1] : texelAt(ramp, x, y)));
    };
    await checkKey("Luminance", recipeProperties(strong, { keyMode: "Luminance", keyThreshold }), brightSubject);

    const { harness } = newHarness(device, new Properties({ keyMode: "Mask" }));
    expectEq(await rejects(() => harness.render(rampFrame(kWidth, kHeight))), true, "a mask key without a connected mask throws");
});

gpuTest("TransformVideoFeedback.hueRotationKeepsLuminance", async ({ device }) => {
    const stepsPerTurn = 9;
    const original: Rgb = [0.6, 0.45, 0.3];
    const recipe: FeedbackRecipe = {
        amount: 1,
        compositeMode: FeedbackComposite.Mix,
        edgeMode: FeedbackEdge.Clamp,
        zoom: 1,
        rotation: 0,
        translation: [0, 0],
        pivot: [0.5, 0.5],
        gain: 1,
        hueRotation: (2 * Math.PI) / stepsPerTurn,
        saturation: 1,
        feedbackCeiling: 16,
    };
    const { pass, harness } = newHarness(device, recipeProperties(recipe));
    const uniform = makeFrame(kWidth, kHeight, () => [...original, 1]);
    const black = makeFrame(kWidth, kHeight, () => [0, 0, 0, 1]);
    await harness.render(uniform);
    const originalLuminance = rec709Luminance(original);
    let largestLuminanceError = 0;
    let firstStep: Rgba | null = null;
    let output: Frame = uniform;
    for (let step = 1; step <= stepsPerTurn; step++) {
        output = await harness.render(black);
        const centre = texelAt(output, kWidth / 2, kHeight / 2);
        firstStep ??= centre;
        largestLuminanceError = Math.max(largestLuminanceError, Math.abs(rec709Luminance(centre) - originalLuminance));
    }
    const fullTurn = texelAt(output, kWidth / 2, kHeight / 2);
    const firstStepShift = Math.max(...original.map((value, channel) => Math.abs(firstStep![channel]! - value)));
    const fullTurnError = Math.max(...original.map((value, channel) => Math.abs(fullTurn[channel]! - value)));
    log(
        `TransformVideoFeedback hue: luminance error ${largestLuminanceError.toExponential(2)}, first step shift ${firstStepShift.toFixed(3)}, full-turn error ${fullTurnError.toExponential(2)}`,
    );
    expectEq(largestLuminanceError < 1e-5, true, "every hue step keeps Rec.709 luminance");
    expectEq(firstStepShift > 0.05, true, "one step visibly turns the hue");
    expectEq(fullTurnError < 1e-4, true, "nine steps of 2*pi/9 return to the original color");

    pass.setProperties(new Properties({ hueRotation: 0, saturation: 0 }));
    pass.resetHistory();
    await harness.render(uniform);
    const grey = texelAt(await harness.render(black), 0, 0);
    expectEq(Math.max(Math.abs(grey[0] - grey[1]), Math.abs(grey[1] - grey[2])) < 1e-6, true, "saturation 0 gives grey");
    expectEq(Math.abs(rec709Luminance(grey) - originalLuminance) < 1e-5, true, "desaturation keeps luminance");
});

gpuTest("TransformVideoFeedback.gainAboveOneStaysBounded", async ({ device }) => {
    const ceiling = 4;
    const live = rampFrame(kWidth, kHeight);
    const liveMaximum = Math.max(...live.data);
    for (const compositeMode of [FeedbackComposite.Add, FeedbackComposite.Mix]) {
        const recipe: FeedbackRecipe = {
            ...kStrongRecipe,
            amount: 1,
            compositeMode,
            zoom: 1.05,
            gain: 2,
            saturation: 2,
            feedbackCeiling: ceiling,
        };
        const { harness } = newHarness(device, recipeProperties(recipe));
        let output = live;
        for (let frameIndex = 0; frameIndex < 30; frameIndex++) output = await harness.render(live);
        const bound = compositeMode === FeedbackComposite.Add ? liveMaximum + ceiling : Math.max(liveMaximum, ceiling);
        const largest = Math.max(...output.data);
        log(`TransformVideoFeedback bounded ${FeedbackComposite[compositeMode]}: max ${largest.toFixed(3)} <= ${bound.toFixed(3)}`);
        expectEq(output.data.every(Number.isFinite), true, `${FeedbackComposite[compositeMode]}: all values finite`);
        expectEq(largest <= bound, true, `${FeedbackComposite[compositeMode]}: values stay within live + amount * ceiling`);
    }
});

gpuTest("TransformVideoFeedback.coldVersusReplayIsBitwise", async ({ device }) => {
    const recipe: FeedbackRecipe = { ...kStrongRecipe, edgeMode: FeedbackEdge.Mirror, hueRotation: 0.2 };
    const shot = [0, 1, 2, 3, 4].map((frameIndex) => rampFrame(kWidth, kHeight, 0.4 * frameIndex));
    const renderShot = async (harness: SinglePassHarness) => {
        const outputs: Frame[] = [];
        for (const live of shot) outputs.push(await harness.render(live));
        return outputs;
    };
    const renderCold = async () => renderShot(newHarness(device, recipeProperties(recipe)).harness);
    /** A different shot with different settings, leaving history behind. */
    const renderEarlierShot = async (pass: TransformVideoFeedback, harness: SinglePassHarness) => {
        pass.setProperties(new Properties({ zoom: 1.2, rotation: -0.4, edgeMode: "Wrap", hueRotation: 1 }));
        for (let frameIndex = 0; frameIndex < 4; frameIndex++) await harness.render(rampFrame(kWidth, kHeight, 7 + frameIndex));
        pass.setProperties(recipeProperties(recipe));
    };

    const coldBefore = await renderCold();
    const replayed = newHarness(device, recipeProperties(recipe));
    await renderEarlierShot(replayed.pass, replayed.harness);
    replayed.pass.resetHistory();
    const replay = await renderShot(replayed.harness);
    const leaked = newHarness(device, recipeProperties(recipe));
    await renderEarlierShot(leaked.pass, leaked.harness);
    const withoutReset = await renderShot(leaked.harness);
    // Rendered again after the reused graphs: a driver may swap in re-optimised machine code between the first and a
    // later render (see fx-helpers coldVsConsecutive); leaked history would differ from both cold renders.
    const coldAfter = await renderCold();

    const equalFrames = replay.filter(
        (frame, index) => bitwiseEqual(frame.data, coldBefore[index]!.data) || bitwiseEqual(frame.data, coldAfter[index]!.data),
    ).length;
    const coldDrift = coldBefore.filter((frame, index) => !bitwiseEqual(frame.data, coldAfter[index]!.data)).length;
    log(`TransformVideoFeedback cold vs replay: ${equalFrames}/${shot.length} bitwise equal, cold drift ${coldDrift}`);
    expectEq(equalFrames, shot.length, "replay after resetHistory() equals a cold render bit for bit");
    expectEq(bitwiseEqual(withoutReset[0]!.data, coldBefore[0]!.data), false, "without a reset the earlier shot leaks (control)");
});

gpuTest("TransformVideoFeedback.resizeAndDisposeResetHistory", async ({ device }) => {
    const { pass, harness } = newHarness(device, recipeProperties(kStrongRecipe));
    for (let frameIndex = 0; frameIndex < 3; frameIndex++) await harness.render(rampFrame(kWidth, kHeight, frameIndex));
    expectEq(pass.historyBytes, kWidth * kHeight * kTexelBytes * kHistorySlots, "history holds two full-size RGBA32F slots");

    const smallWidth = 40;
    const smallHeight = 30;
    harness.resize(smallWidth, smallHeight);
    const small = rampFrame(smallWidth, smallHeight, 5);
    const firstSmall = await harness.render(small);
    expectEq(bitwiseEqual(firstSmall.data, small.data), true, "first frame after a resize is src exactly");
    expectEq(pass.historyBytes, smallWidth * smallHeight * kTexelBytes * kHistorySlots, "history reallocated at the new size");
    const secondSmall = await harness.render(small);
    expectEq(bitwiseEqual(secondSmall.data, small.data), false, "feedback resumes on the next frame");

    pass.dispose(device.renderContext);
    expectEq(pass.historyBytes, 0, "dispose releases the history");
    const afterDispose = await harness.render(small);
    expectEq(bitwiseEqual(afterDispose.data, small.data), true, "first frame after dispose is src exactly");
});

gpuTest("TransformVideoFeedback.liveParameterChangeAppliesNextFrame", async ({ device }) => {
    const before: FeedbackRecipe = { ...kStrongRecipe, edgeMode: FeedbackEdge.Clamp, rotation: 0.1 };
    const after: FeedbackRecipe = { ...before, rotation: -0.3, zoom: 1.1, hueRotation: -0.6 };
    const { pass, harness } = newHarness(device, recipeProperties(before));
    let previous: Frame = rampFrame(kWidth, kHeight);
    for (let frameIndex = 0; frameIndex < 3; frameIndex++) previous = await harness.render(rampFrame(kWidth, kHeight, frameIndex));
    pass.setProperties(new Properties({ rotation: after.rotation, zoom: after.zoom, hueRotation: after.hueRotation }));
    const live = rampFrame(kWidth, kHeight, 3);
    const changed = await harness.render(live);
    const errorToNew = maxAbsDifference(changed, referenceStep(previous, live, after));
    const distanceToOld = maxAbsDifference(changed, referenceStep(previous, live, before));
    log(
        `TransformVideoFeedback live change: error to new settings ${errorToNew.toExponential(2)}, distance to old ${distanceToOld.toFixed(3)}`,
    );
    expectEq(errorToNew < kParityTolerance, true, "the frame after setProperties uses the new settings");
    expectEq(distanceToOld > 0.05, true, "and no longer the old ones");
});

gpuTest("TransformVideoFeedback.rejectsInvalidPropertiesAtomically", async ({ device }) => {
    const pass = new TransformVideoFeedback(device, recipeProperties(kStrongRecipe));
    const snapshot = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, PropertyValue>[] = [
        { zoom: 0 },
        { zoom: 3 },
        { amount: 1.5 },
        { rotation: Number.NaN },
        { translation: [0.1] },
        { pivot: [0.5, "centre"] },
        { edgeMode: "Repeat" },
        { compositeMode: 1 },
        { keyMode: "Depth" },
        { feedbackCeiling: -1 },
        { zoon: 1 },
        // A valid rotation next to an invalid saturation: neither may be applied.
        { rotation: 0.05, saturation: -1 },
    ];
    for (const update of invalidUpdates) {
        const rejected = throwsError(() => pass.setProperties(new Properties(update)));
        expectEq(rejected, true, `rejects ${JSON.stringify(update)}`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), snapshot, `state unchanged after ${JSON.stringify(update)}`);
    }
    expectEq(
        throwsError(() => new TransformVideoFeedback(device, new Properties({ gain: 3 }))),
        true,
        "construction validates too",
    );
    const roundTrip = new TransformVideoFeedback(device, pass.getProperties());
    expectEq(JSON.stringify(roundTrip.getProperties().toJSON()), snapshot, "getProperties round-trips through setProperties");
});

gpuTest("TransformVideoFeedback.keyedTunnelArtifact", async ({ device }) => {
    const width = 160;
    const height = 120;
    const frames = 40;
    const properties = new Properties({
        zoom: 0.94,
        rotation: 0.06,
        hueRotation: 0.15,
        gain: 0.98,
        amount: 0.9,
        keyMode: "Luminance",
        keyThreshold: 1.5,
    });
    const { harness } = newHarness(device, properties, width, height);
    const subjectRadius = 10;
    let live: Frame = rampFrame(width, height);
    let output: Frame = live;
    for (let frameIndex = 0; frameIndex < frames; frameIndex++) {
        // A bright disc orbits the centre over a dim backdrop; the luma key keeps it crisp on top of its own trail.
        const angle = 0.2 * frameIndex;
        const centre: Vec2 = [width / 2 + 40 * Math.cos(angle), height / 2 + 30 * Math.sin(angle)];
        live = makeFrame(width, height, (x, y) => {
            const inside = Math.hypot(x + 0.5 - centre[0], y + 0.5 - centre[1]) < subjectRadius;
            return inside ? [3, 2, 0.6, 1] : [0.05 + 0.1 * (x / width), 0.04, 0.08 + 0.1 * (y / height), 1];
        });
        output = await harness.render(live);
    }
    await saveArtifact("transform-video-feedback-keyed-tunnel", displayBytes(output), width, height, false);
    let subjectExact = true;
    for (let texel = 0; texel < width * height; texel++) {
        if (rec709Luminance(live.data.subarray(texel * 4, texel * 4 + 3)) >= 1.5) {
            for (let channel = 0; channel < 4; channel++)
                subjectExact &&= output.data[texel * 4 + channel] === live.data[texel * 4 + channel];
        }
    }
    expectEq(subjectExact, true, "the keyed subject is live on the last frame");
    expectEq(differingShare(output, live) > 0.3, true, "the trail covers a large part of the backdrop");
});
