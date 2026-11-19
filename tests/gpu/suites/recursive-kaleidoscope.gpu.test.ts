/**
 * RecursiveKaleidoscope on synthetic frames whose expected output is computed on the CPU:
 * disabled = exact source, mirror symmetry on a non-square frame (also while feedback evolves), parity with the CPU
 * fold for every edge rule and for one feedback step, stateless random access in explicit time, cold-versus-replay
 * determinism with feedback, feedback toggle and resize resets, live parameter changes and atomic property validation.
 */

import { Properties, type Device, type PropertyValue } from "@web-falcor/falcor";
import { FeedbackComposite, FeedbackEdge, RecursiveKaleidoscope } from "@web-falcor/render-passes";
import { expectEq, gpuTest, saveArtifact } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";
import {
    SinglePassHarness,
    applyFeedbackColor,
    compositeFeedback,
    displayBytes,
    feedbackSourcePosition,
    foldIntoWedge,
    makeFrame,
    maxAbsDifference,
    pixelTransform,
    sampleFrameBilinear,
    texelAt,
    throwsError,
    type Frame,
    type PixelFold,
    type Vec2,
} from "./feedback-helpers.js";

const kPassId = "Kaleidoscope";
// A 4:3 frame: folding in UV instead of pixel units would break the diagonal mirrors.
const kWidth = 64;
const kHeight = 48;
// Bytes of one RGBA32Float texel; the history holds the previous output plus the current write slot.
const kTexelBytes = 16;
const kHistorySlots = 2;
// Symmetric pixels fold to the same point up to float32 rounding of atan2/cos/sin; on the smooth fixture that is far
// below this, while an asymmetric output differs by more than 0.1.
const kSymmetryTolerance = 1e-3;
// WGSL allows atan2 an error of 4096 ULP, i.e. a few milliradians at the frame corners; on the smooth fixture that
// stays below this, while a wrong fold, edge rule or composite differs by more than 0.05.
const kParityTolerance = 5e-3;

/** Smooth color and alpha ramps without any symmetry; `phase` shifts them so consecutive live frames differ. */
function rampFrame(width: number, height: number, phase = 0): Frame {
    return makeFrame(width, height, (x, y) => [
        0.5 + 0.4 * Math.sin(0.15 * x + phase),
        0.2 + 0.7 * ((y + 0.5) / height),
        0.3 + 0.2 * Math.cos(0.1 * (x + 2 * y) - phase),
        0.6 + 0.3 * Math.sin(0.12 * x) * Math.cos(0.09 * y),
    ]);
}

/** A fresh pass in its own one-pass graph. */
function newHarness(
    device: Device,
    properties: Record<string, PropertyValue>,
    width = kWidth,
    height = kHeight,
): { pass: RecursiveKaleidoscope; harness: SinglePassHarness } {
    const pass = new RecursiveKaleidoscope(device, new Properties(properties));
    return { pass, harness: new SinglePassHarness(device, pass, kPassId, width, height) };
}

/** The fold the pass uploads, from its UV centre and explicit-time angle. */
function pixelFold(segments: number, rotation: number, center: Vec2, width: number, height: number): PixelFold {
    return { center: [center[0] * width, center[1] * height], rotation, segments };
}

/** CPU expectation of a stateless frame (and of the first frame after a reset): src sampled at the folded position. */
function referenceFold(live: Frame, fold: PixelFold, edge: FeedbackEdge): Frame {
    return makeFrame(live.width, live.height, (x, y) => sampleFrameBilinear(live, foldIntoWedge(fold, [x + 0.5, y + 0.5]), edge));
}

/**
 * Symmetries of the square grid about a centre on a pixel corner, as maps of the offset from the centre. Positive
 * angles turn counter-clockwise on screen (pixel y points down).
 */
const kSquareSymmetries: Record<string, (offset: Vec2) => Vec2> = {
    turn90: ([x, y]) => [y, -x],
    turn180: ([x, y]) => [-x, -y],
    turn270: ([x, y]) => [-y, x],
    mirrorHorizontalLine: ([x, y]) => [x, -y],
    mirrorVerticalLine: ([x, y]) => [-x, y],
    mirrorDiagonal: ([x, y]) => [-y, -x],
    mirrorAntiDiagonal: ([x, y]) => [y, x],
};

/** Largest difference between each texel and its image under `symmetry` about `center` (pixel corner), where both lie in the frame. */
function symmetryError(frame: Frame, center: Vec2, symmetry: (offset: Vec2) => Vec2): number {
    let largest = 0;
    for (let y = 0; y < frame.height; y++) {
        for (let x = 0; x < frame.width; x++) {
            const image = symmetry([x + 0.5 - center[0], y + 0.5 - center[1]]);
            const imageX = center[0] + image[0] - 0.5;
            const imageY = center[1] + image[1] - 0.5;
            if (imageX < 0 || imageY < 0 || imageX >= frame.width || imageY >= frame.height) continue;
            const a = texelAt(frame, x, y);
            const b = texelAt(frame, imageX, imageY);
            for (let channel = 0; channel < 4; channel++) largest = Math.max(largest, Math.abs(a[channel]! - b[channel]!));
        }
    }
    return largest;
}

gpuTest("RecursiveKaleidoscope.disabledIsExactSource", async ({ device }) => {
    const { pass, harness } = newHarness(device, { enabled: false, feedback: true, segments: 6 });
    for (let frameIndex = 0; frameIndex < 3; frameIndex++) {
        const live = rampFrame(kWidth, kHeight, frameIndex);
        const output = await harness.render(live);
        expectEq(bitwiseEqual(output.data, live.data), true, `disabled copies src exactly (frame ${frameIndex})`);
    }
    expectEq(pass.historyBytes, 0, "a disabled pass holds no history");
    pass.setProperties(new Properties({ enabled: true }));
    const live = rampFrame(kWidth, kHeight, 3);
    const folded = await harness.render(live);
    expectEq(bitwiseEqual(folded.data, live.data), false, "enabling folds the frame");
    expectEq(pass.historyBytes, kWidth * kHeight * kTexelBytes * kHistorySlots, "feedback allocates two full-size slots");
});

gpuTest("RecursiveKaleidoscope.mirrorSymmetryOnNonSquareFrame", async ({ device }) => {
    // Centre on the pixel corner (32, 24), so every square-grid symmetry maps texel centres onto texel centres.
    const center: Vec2 = [kWidth / 2, kHeight / 2];
    const source = rampFrame(kWidth, kHeight);
    const sourceAsymmetry = symmetryError(source, center, kSquareSymmetries["mirrorVerticalLine"]!);

    // Four segments with the first mirror line along +x give all square-grid symmetries. Drifting, turning feedback
    // breaks symmetry inside the recursion; folding last must restore it on every frame.
    const { harness } = newHarness(device, {
        segments: 4,
        rotation: 0,
        feedback: true,
        feedbackAmount: 0.6,
        feedbackRotation: 0.2,
        feedbackTranslation: [0.03, 0.01],
        feedbackHueRotation: 0.3,
    });
    let output = source;
    for (let frameIndex = 0; frameIndex < 5; frameIndex++) output = await harness.render(rampFrame(kWidth, kHeight, 0.3 * frameIndex));
    const errors = Object.entries(kSquareSymmetries).map(([name, symmetry]) => [name, symmetryError(output, center, symmetry)] as const);
    log(
        `RecursiveKaleidoscope 4-fold symmetry error: ${errors.map(([name, error]) => `${name} ${error.toExponential(1)}`).join(", ")}; source ${sourceAsymmetry.toFixed(3)}`,
    );
    expectEq(sourceAsymmetry > 0.1, true, "the source itself is not symmetric (control)");
    for (const [name, error] of errors) expectEq(error < kSymmetryTolerance, true, `output is invariant under ${name}`);

    // One segment is a single mirror line; turned to vertical it gives inkblot (left/right) symmetry only.
    const inkblot = newHarness(device, { segments: 1, rotation: Math.PI / 2, feedback: false });
    const inkblotOutput = await inkblot.harness.render(source);
    const leftRightError = symmetryError(inkblotOutput, center, kSquareSymmetries["mirrorVerticalLine"]!);
    const topBottomError = symmetryError(inkblotOutput, center, kSquareSymmetries["mirrorHorizontalLine"]!);
    log(`RecursiveKaleidoscope inkblot: left/right ${leftRightError.toExponential(1)}, top/bottom ${topBottomError.toFixed(3)}`);
    expectEq(leftRightError < kSymmetryTolerance, true, "one vertical mirror line: left/right symmetric");
    expectEq(topBottomError > 0.1, true, "and not top/bottom symmetric");
});

gpuTest("RecursiveKaleidoscope.matchesCpuFoldForEveryEdgeAndFeedbackStep", async ({ device }) => {
    const segments = 6;
    const rotation = 0.4;
    const angularSpeed = 0.3;
    const time = 1.5;
    const center: Vec2 = [0.45, 0.55];
    const fold = pixelFold(segments, rotation + angularSpeed * time, center, kWidth, kHeight);
    const live = rampFrame(kWidth, kHeight);
    const { pass, harness } = newHarness(device, { segments, rotation, angularSpeed, time, center: [...center], feedback: false });
    const errors: string[] = [];
    for (const edgeMode of [FeedbackEdge.Black, FeedbackEdge.Clamp, FeedbackEdge.Mirror, FeedbackEdge.Wrap]) {
        pass.setProperties(new Properties({ edgeMode: FeedbackEdge[edgeMode]! }));
        const error = maxAbsDifference(await harness.render(live), referenceFold(live, fold, edgeMode));
        errors.push(`${FeedbackEdge[edgeMode]} ${error.toExponential(1)}`);
        expectEq(error < kParityTolerance, true, `${FeedbackEdge[edgeMode]}: fold matches the CPU reference (color and alpha)`);
    }
    log(`RecursiveKaleidoscope fold parity: ${errors.join(", ")}`);

    // One feedback step: the live frame and the previous output are both evaluated at the folded position.
    const feedbackTransform = { zoom: 0.9, rotation: 0.25, translation: [0.02, -0.03] as Vec2 };
    const feedbackColor = { gain: 0.9, hueRotation: 0.4, saturation: 0.8, ceiling: 8 };
    const feedbackAmount = 0.7;
    pass.setProperties(
        new Properties({
            edgeMode: "Mirror",
            feedback: true,
            feedbackAmount,
            feedbackComposite: "Add",
            feedbackZoom: feedbackTransform.zoom,
            feedbackRotation: feedbackTransform.rotation,
            feedbackTranslation: [...feedbackTransform.translation],
            feedbackGain: feedbackColor.gain,
            feedbackHueRotation: feedbackColor.hueRotation,
            feedbackSaturation: feedbackColor.saturation,
            feedbackCeiling: feedbackColor.ceiling,
        }),
    );
    const previous = await harness.render(live);
    const nextLive = rampFrame(kWidth, kHeight, 0.8);
    const next = await harness.render(nextLive);
    const transform = pixelTransform(feedbackTransform, center, kWidth, kHeight);
    const expected = makeFrame(kWidth, kHeight, (x, y) => {
        const folded = foldIntoWedge(fold, [x + 0.5, y + 0.5]);
        const liveSample = sampleFrameBilinear(nextLive, folded, FeedbackEdge.Mirror);
        const previousSample = sampleFrameBilinear(previous, feedbackSourcePosition(transform, folded), FeedbackEdge.Mirror);
        const feedback = applyFeedbackColor(feedbackColor, [previousSample[0], previousSample[1], previousSample[2]]);
        const composite = compositeFeedback(FeedbackComposite.Add, [liveSample[0], liveSample[1], liveSample[2]], feedback, feedbackAmount);
        return [...composite, liveSample[3]];
    });
    const feedbackError = maxAbsDifference(next, expected);
    log(`RecursiveKaleidoscope feedback step parity: ${feedbackError.toExponential(1)}`);
    expectEq(feedbackError < kParityTolerance, true, "a feedback frame matches the CPU step");
});

gpuTest("RecursiveKaleidoscope.statelessWithoutFeedbackIsRandomAccess", async ({ device }) => {
    const properties = { segments: 7, rotation: 0.3, angularSpeed: 1.1, feedback: false, center: [0.4, 0.6] };
    const live = rampFrame(kWidth, kHeight);
    const times = [0.25, 1.5, 3.75];
    const renderAt = async (harness: SinglePassHarness, pass: RecursiveKaleidoscope, time: number) => {
        pass.setProperties(new Properties({ time }));
        return harness.render(live);
    };
    const forward = newHarness(device, properties);
    const inOrder: Frame[] = [];
    for (const time of times) inOrder.push(await renderAt(forward.harness, forward.pass, time));
    const reversed = newHarness(device, properties);
    const outOfOrder = new Map<number, Frame>();
    for (const time of [...times].reverse()) outOfOrder.set(time, await renderAt(reversed.harness, reversed.pass, time));
    const single = newHarness(device, { ...properties, time: times[1]! });
    const direct = await single.harness.render(live);

    const sameInAnyOrder = times.every((time, index) => bitwiseEqual(inOrder[index]!.data, outOfOrder.get(time)!.data));
    log(`RecursiveKaleidoscope random access: reordered equal ${sameInAnyOrder}, history bytes ${forward.pass.historyBytes}`);
    expectEq(sameInAnyOrder, true, "reordered explicit times give bitwise identical frames");
    expectEq(bitwiseEqual(direct.data, inOrder[1]!.data), true, "a fresh pass rendering one time directly matches");
    expectEq(bitwiseEqual(inOrder[0]!.data, inOrder[1]!.data), false, "time turns the fold (control)");
    expectEq(forward.pass.historyBytes, 0, "no history without feedback");
});

gpuTest("RecursiveKaleidoscope.feedbackColdVersusReplayIsBitwise", async ({ device }) => {
    const properties = { segments: 5, angularSpeed: 0.7, feedbackAmount: 0.7, feedbackHueRotation: 0.2, feedbackRotation: 0.05 };
    const frameCount = 5;
    const secondsPerFrame = 1 / 30;
    const renderShot = async (pass: RecursiveKaleidoscope, harness: SinglePassHarness) => {
        const outputs: Frame[] = [];
        for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
            pass.setProperties(new Properties({ time: frameIndex * secondsPerFrame }));
            outputs.push(await harness.render(rampFrame(kWidth, kHeight, 0.25 * frameIndex)));
        }
        return outputs;
    };
    const renderCold = async () => {
        const cold = newHarness(device, properties);
        return renderShot(cold.pass, cold.harness);
    };
    /** A different shot with different settings, leaving history behind. */
    const renderEarlierShot = async (pass: RecursiveKaleidoscope, harness: SinglePassHarness) => {
        pass.setProperties(new Properties({ segments: 9, feedbackZoom: 1.3, feedbackTranslation: [0.1, 0.2] }));
        for (let frameIndex = 0; frameIndex < 4; frameIndex++) await harness.render(rampFrame(kWidth, kHeight, 5 + frameIndex));
        pass.setProperties(new Properties({ segments: 5, feedbackZoom: 0.98, feedbackTranslation: [0, 0] }));
    };

    const coldBefore = await renderCold();
    const replayed = newHarness(device, properties);
    await renderEarlierShot(replayed.pass, replayed.harness);
    replayed.pass.resetHistory();
    const replay = await renderShot(replayed.pass, replayed.harness);
    const leaked = newHarness(device, properties);
    await renderEarlierShot(leaked.pass, leaked.harness);
    const withoutReset = await renderShot(leaked.pass, leaked.harness);
    // Rendered again after the reused graphs: a driver may swap in re-optimised machine code between the first and a
    // later render (see fx-helpers coldVsConsecutive); leaked history would differ from both cold renders.
    const coldAfter = await renderCold();

    const equalFrames = replay.filter(
        (frame, index) => bitwiseEqual(frame.data, coldBefore[index]!.data) || bitwiseEqual(frame.data, coldAfter[index]!.data),
    ).length;
    const coldDrift = coldBefore.filter((frame, index) => !bitwiseEqual(frame.data, coldAfter[index]!.data)).length;
    log(`RecursiveKaleidoscope cold vs replay: ${equalFrames}/${frameCount} bitwise equal, cold drift ${coldDrift}`);
    expectEq(equalFrames, frameCount, "replay after resetHistory() equals a cold render bit for bit");
    expectEq(bitwiseEqual(withoutReset[0]!.data, coldBefore[0]!.data), false, "without a reset the earlier shot leaks (control)");
});

gpuTest("RecursiveKaleidoscope.feedbackToggleAndResizeReset", async ({ device }) => {
    const properties = { segments: 6, feedbackAmount: 0.8, feedbackRotation: 0.2 };
    const live = rampFrame(kWidth, kHeight);
    const stateless = newHarness(device, { ...properties, feedback: false });
    const plainFold = await stateless.harness.render(live);

    const { pass, harness } = newHarness(device, properties);
    const first = await harness.render(live);
    expectEq(bitwiseEqual(first.data, plainFold.data), true, "the first feedback frame is the plain fold of src");
    const second = await harness.render(live);
    expectEq(bitwiseEqual(second.data, plainFold.data), false, "feedback changes the following frame");

    pass.setProperties(new Properties({ feedback: false }));
    const off = await harness.render(live);
    expectEq(bitwiseEqual(off.data, plainFold.data), true, "feedback off renders the plain fold");
    expectEq(pass.historyBytes, 0, "feedback off releases the history");
    pass.setProperties(new Properties({ feedback: true }));
    const backOn = await harness.render(live);
    expectEq(bitwiseEqual(backOn.data, plainFold.data), true, "turning feedback back on starts from a reset, not stale history");

    const smallWidth = 40;
    const smallHeight = 30;
    harness.resize(smallWidth, smallHeight);
    stateless.harness.resize(smallWidth, smallHeight);
    const small = rampFrame(smallWidth, smallHeight);
    const smallPlainFold = await stateless.harness.render(small);
    const firstSmall = await harness.render(small);
    expectEq(bitwiseEqual(firstSmall.data, smallPlainFold.data), true, "the first frame after a resize is the plain fold");
    expectEq(pass.historyBytes, smallWidth * smallHeight * kTexelBytes * kHistorySlots, "history reallocated at the new size");
    pass.dispose(device.renderContext);
    expectEq(pass.historyBytes, 0, "dispose releases the history");
});

gpuTest("RecursiveKaleidoscope.liveParameterChangeAppliesNextFrame", async ({ device }) => {
    const center: Vec2 = [0.5, 0.5];
    const live = rampFrame(kWidth, kHeight);
    const { pass, harness } = newHarness(device, { segments: 6, rotation: 0, feedback: false, edgeMode: "Clamp" });
    const before = await harness.render(live);
    pass.setProperties(new Properties({ segments: 8, rotation: 0.2 }));
    const after = await harness.render(live);
    const errorToNew = maxAbsDifference(after, referenceFold(live, pixelFold(8, 0.2, center, kWidth, kHeight), FeedbackEdge.Clamp));
    const distanceToOld = maxAbsDifference(after, before);
    log(`RecursiveKaleidoscope live change: error to new fold ${errorToNew.toExponential(1)}, distance to old ${distanceToOld.toFixed(3)}`);
    expectEq(errorToNew < kParityTolerance, true, "the frame after setProperties uses the new fold");
    expectEq(distanceToOld > 0.05, true, "and no longer the old one");
});

gpuTest("RecursiveKaleidoscope.rejectsInvalidPropertiesAtomically", async ({ device }) => {
    const pass = new RecursiveKaleidoscope(device, new Properties({ segments: 5, rotation: 0.5 }));
    const snapshot = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, PropertyValue>[] = [
        { segments: 0 },
        { segments: 25 },
        { segments: 2.5 },
        { rotation: Number.NaN },
        { time: -1 },
        { center: [1.5, 0.5] },
        { feedback: "yes" },
        { feedbackComposite: "Screen" },
        { edgeMode: 2 },
        { feedbackZoom: 0.1 },
        { rotate: 0.1 },
        // A valid segment count next to an invalid amount: neither may be applied.
        { segments: 8, feedbackAmount: 2 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throwsError(() => pass.setProperties(new Properties(update))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), snapshot, `state unchanged after ${JSON.stringify(update)}`);
    }
    const roundTrip = new RecursiveKaleidoscope(device, pass.getProperties());
    expectEq(JSON.stringify(roundTrip.getProperties().toJSON()), snapshot, "getProperties round-trips through setProperties");
});

gpuTest("RecursiveKaleidoscope.recursiveBloomArtifact", async ({ device }) => {
    const width = 160;
    const height = 120;
    const frames = 40;
    const framesPerSecond = 30;
    const segments = 8;
    const angularSpeed = 0.5;
    const { harness, pass } = newHarness(
        device,
        { segments, angularSpeed, feedbackAmount: 0.8, feedbackZoom: 1.04, feedbackRotation: 0.05, feedbackHueRotation: 0.12 },
        width,
        height,
    );
    let output: Frame | null = null;
    for (let frameIndex = 0; frameIndex < frames; frameIndex++) {
        const time = frameIndex / framesPerSecond;
        pass.setProperties(new Properties({ time }));
        // Only the source wedge (pi / segments wide, starting at the turning first mirror line) is visible, so the bright
        // blob travels in and out along the wedge's centre line; the growing feedback (zoom > 1) blooms its echoes
        // outwards while their hue turns. The colored ramps give the fold structure everywhere else.
        const wedgeCentreAngle = angularSpeed * time + Math.PI / (2 * segments);
        const blobDistance = height * (0.12 + 0.25 * (0.5 + 0.5 * Math.sin(0.35 * frameIndex)));
        const blob: Vec2 = [width / 2 + blobDistance * Math.cos(wedgeCentreAngle), height / 2 - blobDistance * Math.sin(wedgeCentreAngle)];
        const blobRadiusSquared = 20;
        const backdrop = rampFrame(width, height, 0.1 * frameIndex);
        const live = makeFrame(width, height, (x, y) => {
            const distanceSquared = (x + 0.5 - blob[0]) ** 2 + (y + 0.5 - blob[1]) ** 2;
            const glow = 4 * Math.exp(-distanceSquared / blobRadiusSquared);
            const [red, green, blue, alpha] = texelAt(backdrop, x, y);
            return [0.25 * red + glow, 0.25 * green + 0.7 * glow, 0.25 * blue + 0.2 * glow, alpha];
        });
        output = await harness.render(live);
    }
    await saveArtifact("recursive-kaleidoscope-bloom", displayBytes(output!), width, height, false);
    // With a turning fold the mirror lines leave the grid axes, but eight segments always contain the quarter turns.
    const center: Vec2 = [width / 2, height / 2];
    const quarterTurns = ["turn90", "turn180", "turn270"].map((name) => symmetryError(output!, center, kSquareSymmetries[name]!));
    const largest = Math.max(...quarterTurns);
    log(`RecursiveKaleidoscope bloom: largest quarter-turn symmetry error ${largest.toExponential(1)}`);
    expectEq(output!.data.every(Number.isFinite), true, "all values finite");
    expectEq(largest < kSymmetryTolerance, true, "the evolving pattern keeps its rotational symmetry");
});
