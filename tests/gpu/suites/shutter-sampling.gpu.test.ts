/**
 * MultiClockShutter on the GPU: sub-sample renders of a node-animated quad are accumulated on the CPU. Blur length
 * follows the span of the clock that drives each object, motion vectors follow the reported previous sub-sample, and
 * replaying a frame after a seek reproduces it bit for bit.
 */
import {
    CurveInterpolation,
    HitStopTimeline,
    MultiClockShutter,
    ScalarCurve,
    Scene,
    ShotDiscontinuity,
    ShotTimeline,
    ShutterClockKind,
    ShutterDistribution,
    ShutterPlayback,
    applyShutterSubSample,
    float2,
    float3,
    float4,
    quatf,
    type Camera,
    type Device,
    type RenderGraph,
    type ShutterCameraControl,
    type ShutterPlaybackFrame,
    type ShutterSceneBinding,
} from "@web-falcor/falcor";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

const kWidth = 384;
const kHeight = 192;
// World units per second of the quad's own clock: one unit per 24 fps frame, half a unit per 180-degree shutter.
const kQuadSpeed = 24;
// Wider than every tested blur, so the leading and trailing edges of the blurred quad never overlap.
const kQuadHalfWidth = 0.5;
const kQuadHalfHeight = 0.3;
const kCameraDistance = 3;
const kFrameRate = 24;

// A speed ramp into 4x slow motion: full speed until 0.5 s, a linear slow-down to quarter speed by 0.75 s.
// Source time is the integral of the speed; Hermite tangents equal to the speeds reproduce it exactly.
const kSlowMotionRamp = new ScalarCurve(
    [
        { time: 0, value: 0, outTangent: 1 },
        { time: 0.5, value: 0.5, inTangent: 1, outTangent: 1 },
        { time: 0.75, value: 0.65625, inTangent: 0.25, outTangent: 0.25 },
        { time: 4, value: 1.46875, inTangent: 0.25 },
    ],
    CurveInterpolation.CubicHermite,
);

/** A camera-facing quad on node 0, translated along +x at kQuadSpeed; it is centred in view at `centerTime`. */
function makeQuadScene(device: Device, centerTime: number): Scene {
    const corners = [
        new float3(-kQuadHalfWidth, -kQuadHalfHeight, 0),
        new float3(kQuadHalfWidth, -kQuadHalfHeight, 0),
        new float3(kQuadHalfWidth, kQuadHalfHeight, 0),
        new float3(-kQuadHalfWidth, kQuadHalfHeight, 0),
    ];
    const mesh = {
        nodeID: 0,
        materialID: 0,
        vertices: corners.map((position) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const travel = kQuadSpeed * 4;
    const scene = new Scene(
        device,
        [mesh],
        [{ basic: { baseColor: new float4(0.8, 0.3, 0.1, 1) } }],
        [],
        undefined,
        [],
        [{ parent: -1, t: new float3(0, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) }],
        [
            {
                nodeID: 0,
                path: "translation",
                interp: "LINEAR",
                times: new Float32Array([centerTime - 4, centerTime + 4]),
                values: new Float32Array([-travel, 0, 0, travel, 0, 0]),
            },
        ],
    );
    scene.setIsLooped(false);
    placeCamera(scene.camera, 0);
    scene.camera.setAspectRatio(kWidth / kHeight);
    return scene;
}

function placeCamera(camera: Camera, x: number): void {
    camera.setPosition(new float3(x, 0, kCameraDistance));
    camera.setTarget(new float3(x, 0, 0));
    camera.setUpVector(new float3(0, 1, 0));
}

/** Screen pixels per world unit on the quad's plane: the projection scale H * focal / (distance * film height). */
function pixelsPerUnit(camera: Camera): number {
    return (kHeight * camera.getFocalLength()) / (kCameraDistance * camera.getFrameHeight());
}

/** Pans the camera along +x on whichever clock the binding gives it. */
function panningCamera(speed: number, centerTime: number): ShutterCameraControl {
    return { apply: (camera, time) => placeCamera(camera, speed * (time - centerTime)) };
}

interface AccumulatedFrame {
    /** Weighted sum of the sub-samples' binary coverage. */
    readonly coverage: Float32Array;
    /** Mean horizontal motion vector over covered pixels, in pixels (previous minus current), per sub-sample. */
    readonly motionPixels: readonly number[];
    /** Raw motion-vector readbacks, per sub-sample. */
    readonly motionVectors: readonly Float32Array[];
}

/** Renders every sub-sample of a frame in order and accumulates it with its weight. The caller owns this loop. */
async function accumulateFrame<Name extends string>(
    device: Device,
    scene: Scene,
    graph: RenderGraph,
    frame: ShutterPlaybackFrame<Name>,
    binding: ShutterSceneBinding<NoInfer<Name>>,
): Promise<AccumulatedFrame> {
    const coverage = new Float32Array(kWidth * kHeight);
    const motionPixels: number[] = [];
    const motionVectors: Float32Array[] = [];
    for (const subSample of frame.subSamples) {
        applyShutterSubSample(scene, frame, subSample.index, binding);
        graph.execute(device.renderContext);
        const positions = await read(device, graph.getOutput("G.posW")!);
        const motion = await read(device, graph.getOutput("G.mvec")!);
        const motionComponents = motion.length / (kWidth * kHeight);
        let motionSum = 0;
        let covered = 0;
        for (let pixel = 0; pixel < kWidth * kHeight; pixel++) {
            if (positions[pixel * 4 + 3] === 0) continue;
            coverage[pixel]! += subSample.weight;
            motionSum += motion[pixel * motionComponents]! * kWidth;
            covered++;
        }
        if (covered === 0) throw new Error(`sub-sample ${subSample.index} of frame ${frame.shot.frameIndex} shows no geometry`);
        motionPixels.push(motionSum / covered);
        motionVectors.push(motion);
    }
    return { coverage, motionPixels, motionVectors };
}

/**
 * Blur length from the accumulated coverage: rising steps along each row form the histogram of the quad's leading
 * edge over the sub-samples. sqrt(12 * variance) is the length of the equivalent uniform motion; a sharp edge gives 0.
 */
function leadingEdgeSpreadPixels(coverage: Float32Array): number {
    let mass = 0;
    let sum = 0;
    let sumOfSquares = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 1; x < kWidth; x++) {
            const rise = coverage[y * kWidth + x]! - coverage[y * kWidth + x - 1]!;
            if (rise <= 0) continue;
            mass += rise;
            sum += rise * x;
            sumOfSquares += rise * x * x;
        }
    }
    const mean = sum / mass;
    return Math.sqrt(12 * Math.max(sumOfSquares / mass - mean * mean, 0));
}

/** The same spread computed on the CPU from the sub-sample clock times of a frame. */
function expectedSpreadPixels(times: readonly number[], weights: readonly number[], pixelsPerSecond: number): number {
    const mean = times.reduce((sum, time, index) => sum + weights[index]! * time, 0);
    const variance = times.reduce((sum, time, index) => sum + weights[index]! * (time - mean) ** 2, 0);
    return Math.sqrt(12 * variance) * pixelsPerSecond;
}

/**
 * Allowed blur-length error. Pixel-centre rasterisation quantises every edge position, which adds about 1/12 px^2 of
 * variance (Sheppard's correction): well under 0.1 px of length here. The rest is margin for driver differences.
 */
function blurTolerance(expectedPixels: number): number {
    return 0.35 + 0.02 * expectedPixels;
}

/** Largest per-component difference between two readbacks. */
function maxAbsDifference(a: Float32Array, b: Float32Array): number {
    let largest = 0;
    for (let index = 0; index < a.length; index++) largest = Math.max(largest, Math.abs(a[index]! - b[index]!));
    return largest;
}

/** True when every pixel is either fully covered or empty: nothing moved during the exposure. */
function isSharp(coverage: Float32Array): boolean {
    return coverage.every((value) => value === 0 || value === 1);
}

gpuTest("ShutterSampling.blurLengthFollowsSceneClockSpan", async ({ device }) => {
    const shutter = new MultiClockShutter({
        timeline: new ShotTimeline({ frameRate: kFrameRate, sourceTime: kSlowMotionRamp }),
        shutterAngleDegrees: 180,
        subSampleCount: 16,
        clocks: { scene: { kind: ShutterClockKind.Source }, camera: { kind: ShutterClockKind.Presentation } },
    });
    const spreads: number[] = [];
    // Frame 6 lies in the full-speed part of the ramp, frame 30 in the 4x slow motion.
    for (const frameIndex of [6, 30]) {
        const frame = new ShutterPlayback(shutter).sample(frameIndex);
        const scene = makeQuadScene(device, frame.shot.sourceTime);
        const graph = buildGraph(device, scene, [], [], ["G.posW", "G.mvec"], kWidth, kHeight);
        const scale = pixelsPerUnit(scene.camera);
        const { coverage } = await accumulateFrame(device, scene, graph, frame, { sceneClock: "scene" });
        const measured = leadingEdgeSpreadPixels(coverage);
        const expected = expectedSpreadPixels(
            frame.subSamples.map((subSample) => subSample.clocks.scene.time),
            frame.subSamples.map((subSample) => subSample.weight),
            kQuadSpeed * scale,
        );
        console.log(
            `# frame ${frameIndex}: scene span ${frame.clocks.scene.span.toFixed(6)} s, blur ${measured.toFixed(2)} px, expected ${expected.toFixed(2)} px`,
        );
        expectClose(measured, expected, blurTolerance(expected), `frame ${frameIndex} blur length`);
        spreads.push(measured);
    }
    expectClose(spreads[0]! / spreads[1]!, 4, 0.3, "full speed versus 4x slow-motion blur ratio");
});

gpuTest("ShutterSampling.hitStopHoldsSceneClockWhilePresentationClocksBlur", async ({ device }) => {
    const shutter = new MultiClockShutter({
        timeline: new HitStopTimeline({ frameRate: kFrameRate, frameCount: 48, events: [{ frame: 12, holdFrames: 6 }] }),
        shutterAngleDegrees: 180,
        subSampleCount: 16,
        clocks: {
            character: { kind: ShutterClockKind.Source },
            sparks: { kind: ShutterClockKind.Presentation },
            camera: { kind: ShutterClockKind.Presentation },
        },
    });
    // Frame 15's centred shutter lies inside the 12..18 hold.
    const frame = new ShutterPlayback(shutter).sample(15);
    const presentationTimes = frame.subSamples.map((subSample) => subSample.presentationTime);
    const weights = frame.subSamples.map((subSample) => subSample.weight);

    const character = makeQuadScene(device, frame.shot.sourceTime);
    const characterGraph = buildGraph(device, character, [], [], ["G.posW", "G.mvec"], kWidth, kHeight);
    const held = await accumulateFrame(device, character, characterGraph, frame, { sceneClock: "character" });
    expectEq(frame.clocks.character.span, 0, "held source span");
    expectEq(isSharp(held.coverage), true, "the held character is rendered without blur");
    expectEq(leadingEdgeSpreadPixels(held.coverage), 0, "held character blur length");

    const sparks = makeQuadScene(device, frame.shot.presentationTime);
    const sparksGraph = buildGraph(device, sparks, [], [], ["G.posW", "G.mvec"], kWidth, kHeight);
    const moving = await accumulateFrame(device, sparks, sparksGraph, frame, { sceneClock: "sparks" });
    const sparksExpected = expectedSpreadPixels(presentationTimes, weights, kQuadSpeed * pixelsPerUnit(sparks.camera));
    expectEq(isSharp(moving.coverage), false, "the presentation-clock object blurs during the hold");
    expectClose(leadingEdgeSpreadPixels(moving.coverage), sparksExpected, blurTolerance(sparksExpected), "presentation-clock blur length");

    // A camera on the presentation clock keeps moving, so the held character blurs by the camera motion alone.
    const panned = makeQuadScene(device, frame.shot.sourceTime);
    const pannedGraph = buildGraph(device, panned, [], [], ["G.posW", "G.mvec"], kWidth, kHeight);
    const binding = {
        sceneClock: "character",
        camera: { clock: "camera", control: panningCamera(kQuadSpeed, frame.shot.presentationTime) },
    } as const;
    const pannedFrame = await accumulateFrame(device, panned, pannedGraph, frame, binding);
    const panExpected = expectedSpreadPixels(presentationTimes, weights, kQuadSpeed * pixelsPerUnit(panned.camera));
    expectClose(leadingEdgeSpreadPixels(pannedFrame.coverage), panExpected, blurTolerance(panExpected), "camera-motion blur length");
    console.log(
        `# hold: sparks ${leadingEdgeSpreadPixels(moving.coverage).toFixed(2)} px, camera pan ${leadingEdgeSpreadPixels(pannedFrame.coverage).toFixed(2)} px`,
    );
});

gpuTest("ShutterSampling.motionVectorsFollowPreviousSubSample", async ({ device }) => {
    // Panning against the quad keeps the two clocks' contributions from cancelling: in the 4x slow motion the quad
    // moves at 6 units per presentation second, so the expected motion separates the scene and camera clocks.
    const kPanSpeed = -10;
    const shutter = new MultiClockShutter({
        timeline: new ShotTimeline({ frameRate: kFrameRate, sourceTime: kSlowMotionRamp }),
        shutterAngleDegrees: 180,
        subSampleCount: 4,
        clocks: { scene: { kind: ShutterClockKind.Source }, camera: { kind: ShutterClockKind.Presentation } },
    });
    const playback = new ShutterPlayback(shutter);
    const centerFrame = shutter.sample(30);
    const scene = makeQuadScene(device, centerFrame.shot.sourceTime);
    const graph = buildGraph(device, scene, [], [], ["G.posW", "G.mvec"], kWidth, kHeight);
    const scale = pixelsPerUnit(scene.camera);
    const binding = {
        sceneClock: "scene",
        camera: { clock: "camera", control: panningCamera(kPanSpeed, centerFrame.shot.presentationTime) },
    } as const;

    // Fresh start (no motion into the first sample), continuous frames (their first sample spans the closed
    // shutter since the previous frame's last sample), then a seek back that restarts again.
    for (const frameIndex of [29, 30, 31, 25]) {
        const frame = playback.sample(frameIndex);
        const { motionPixels } = await accumulateFrame(device, scene, graph, frame, binding);
        frame.subSamples.forEach((subSample, index) => {
            // Previous minus current screen position: the quad moved by its clock, the camera panned by its own.
            const expected = (-kQuadSpeed * subSample.clocks.scene.deltaTime + kPanSpeed * subSample.clocks.camera.deltaTime) * scale;
            expectClose(
                motionPixels[index]!,
                expected,
                0.02 + 0.005 * Math.abs(expected),
                `frame ${frameIndex} sub-sample ${index} motion`,
            );
        });
        const motionText = motionPixels.map((value) => value.toFixed(3)).join(", ");
        console.log(`# frame ${frameIndex} (${ShotDiscontinuity[frame.discontinuity]}): motion px ${motionText}`);
    }
});

gpuTest("ShutterSampling.replayAfterSeekReproducesAccumulation", async ({ device }) => {
    const shutter = new MultiClockShutter({
        timeline: new ShotTimeline({ frameRate: kFrameRate, sourceTime: kSlowMotionRamp }),
        shutterAngleDegrees: 270,
        subSampleCount: 8,
        distribution: ShutterDistribution.Stratified,
        jitterSeed: 0x5eed,
        clocks: { scene: { kind: ShutterClockKind.Source }, camera: { kind: ShutterClockKind.Presentation } },
    });
    const scene = makeQuadScene(device, shutter.sample(20).shot.sourceTime);
    const graph = buildGraph(device, scene, [], [], ["G.posW", "G.mvec"], kWidth, kHeight);
    const binding = { sceneClock: "scene", camera: { clock: "camera", control: panningCamera(4, 20 / kFrameRate) } } as const;

    const inOrder = new ShutterPlayback(shutter);
    let continuous: AccumulatedFrame | null = null;
    for (const frameIndex of [18, 19, 20]) continuous = await accumulateFrame(device, scene, graph, inOrder.sample(frameIndex), binding);
    const fresh = await accumulateFrame(device, scene, graph, new ShutterPlayback(shutter).sample(20), binding);
    await accumulateFrame(device, scene, graph, inOrder.sample(23), binding);
    const seek = await accumulateFrame(device, scene, graph, inOrder.sample(20), binding);

    expectEq(isSharp(continuous!.coverage), false, "the replayed frame is motion blurred");
    expectEq(bitwiseEqual(fresh.coverage, continuous!.coverage), true, "fresh start reproduces the in-order accumulation");
    expectEq(bitwiseEqual(seek.coverage, continuous!.coverage), true, "seek reproduces the in-order accumulation");
    // After the restarted first sample, the previous pose chains exactly as in order. Motion vectors are floats from
    // the same inputs; a driver may swap in a re-optimised pipeline that differs in the last bit (see fx-helpers),
    // so they are compared to 1e-6 of the screen (under 0.001 px), far below any leaked previous pose.
    const kMotionTolerance = 1e-6;
    let bitwiseMotion = true;
    const compareMotion = (actual: Float32Array, expected: Float32Array, what: string): void => {
        bitwiseMotion &&= bitwiseEqual(actual, expected);
        expectClose(maxAbsDifference(actual, expected), 0, kMotionTolerance, what);
    };
    for (let index = 1; index < 8; index++) {
        compareMotion(fresh.motionVectors[index]!, continuous!.motionVectors[index]!, `fresh sub-sample ${index} motion`);
        compareMotion(seek.motionVectors[index]!, continuous!.motionVectors[index]!, `seek sub-sample ${index} motion`);
    }
    compareMotion(seek.motionVectors[0]!, fresh.motionVectors[0]!, "every restart has the same first-sample motion");
    console.log(`# replay: coverage bitwise, motion vectors ${bitwiseMotion ? "bitwise" : "within tolerance"}`);
});
