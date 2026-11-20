/**
 * The stack/3.1 frame hooks of the V2R item driver (v2r/frame-controls.ts, v2r/item-camera.ts, v2r/shutter-frames.ts):
 * an opt-in per-frame frameIndex that lets datamosh clips leave their I-frame, event camera shake on the explicit item
 * camera, and multi-clock shutter sub-samples with box accumulation. Each hook is checked to leave a frame bit-identical
 * when it is not used, which is what lets stack/3 items replay unchanged on stack/3.1.
 */
import { RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectArrayClose, expectEq } from "../harness/registry.js";
import { buildGraph, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read } from "./stylize-helpers.js";
import { parseFrameIndex, sampleFrame } from "../../../v2r/frame-controls.js";
import {
    applyItemCamera,
    applyShakenItemCamera,
    createCameraShake,
    interpolateItemCamera,
    type ItemCamera,
    type ItemCameraKey,
} from "../../../v2r/item-camera.js";
import {
    ItemShutterClock,
    ItemShutterPosition,
    ReadbackAccumulator,
    createItemShutter,
    renderShutterSubSamples,
    sampleItemShutter,
    type ItemShutterRequest,
} from "../../../v2r/shutter-frames.js";

const kSize = 64;
const kFrameRate = 24;
// The default view of makeScene, as an item camera with a 45 degree horizontal fov.
const kItemCamera: ItemCamera = { origin: [2.6, 2.4, 3.4], target: [0, 0.4, -0.3], up: [0, 1, 0], fov: 45 };
// World units the item camera slides along x per frame: a few pixels of screen motion at kSize.
const kPanPerFrame = 0.3;
// One shake event at 0.5 s presentation time, decaying over ~0.5 s (CameraShake ends it after ~4.6 decays).
const kShake = { events: [{ time: 0.5, strength: 1, decaySeconds: 0.12, frequency: 12 }], seed: 7 };
// A frame before the shake event starts.
const kQuietTime = 0.25;
// A frame inside the shake event.
const kShakenTime = 0.55;
// Accumulated sub-samples are summed in double precision and stored as float32: allow float32 rounding of the mean.
const kMeanTolerance = 1e-6;

/** The item camera panned `frames` frames along x (origin and target move together). */
function pannedCamera(frames: number): ItemCamera {
    const shift = kPanPerFrame * frames;
    return { ...kItemCamera, origin: [2.6 + shift, 2.4, 3.4], target: [shift, 0.4, -0.3] };
}

/** Camera keys of a pan over frames [first, last] at kFrameRate. */
function panKeys(first: number, last: number): ItemCameraKey[] {
    const keys: ItemCameraKey[] = [];
    for (let frame = first; frame <= last; frame++) keys.push({ time: frame / kFrameRate, camera: pannedCamera(frame) });
    return keys;
}

/** A lit view of the test scene: GBufferRaster "G" and unshadowed DeferredLighting "L". */
function litGraph(device: Device, scene: Scene): RenderGraph {
    return buildGraph(
        device,
        scene,
        [["DeferredLighting", "L", { shadowMode: "None", envLighting: false, envBackground: false }]],
        [
            ["G.vbuffer", "L.vbuffer"],
            ["G.viewW", "L.viewW"],
        ],
        ["L.color"],
        kSize,
        kSize,
    );
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

function cameraPose(scene: Scene): number[] {
    const camera = scene.camera;
    const vectors = [camera.getPosition(), camera.getTarget(), camera.getUpVector()];
    return [...vectors.flatMap((vector) => [vector.x, vector.y, vector.z]), camera.getFocalLength()];
}

gpuTest("V2RFrameHooks.frameIndexIsOptIn", ({ device }) => {
    const graph = new RenderGraph(device, "V2RFrameIndex");
    graph.addPass(createPass(device, "BlockMotionDatamosh", { frameIndex: 7 }), "Datamosh");
    graph.addPass(createPass(device, "ImpactFrames", { frameIndex: 7 }), "Impact");
    graph.addPass(createPass(device, "MotionSpeedLines", { frameIndex: 7 }), "SpeedLines");
    const frameIndices = (): number[] =>
        ["Datamosh", "Impact", "SpeedLines"].map((name) => Number(graph.getPass(name)!.getProperties().get("frameIndex", Number.NaN)));
    sampleFrame(graph, 0.5);
    expectEq(frameIndices().join(), "7,7,7", "without a frame index every pass keeps its graph value (stack/3)");
    sampleFrame(graph, 0.5, 3);
    expectEq(frameIndices().join(), "3,3,3", "a frame index reaches every frame-addressed pass");
    expectEq(parseFrameIndex(undefined), undefined, "absent stays absent");
    expectEq(parseFrameIndex(0xffffffff), 0xffffffff, "uint32 maximum is accepted");
    for (const invalid of [-1, 1.5, 2 ** 32, "3", Number.NaN]) {
        expectEq(
            throws(() => parseFrameIndex(invalid)),
            true,
            `frameIndex ${String(invalid)} is rejected`,
        );
    }
});

gpuTest("V2RFrameHooks.frameIndexTurnsDatamoshClipIntoPFrames", async ({ device }) => {
    // A datamosh clip as the driver renders it: the camera pans, sampleFrame runs before every execute. Without a frame
    // index every frame repeats frame 0, a seek, so each is an I-frame equal to its input (the stack/3 gap).
    const scene = makeScene(device);
    await warmUp(device, scene);
    const renderClip = async (withFrameIndex: boolean): Promise<{ output: Float32Array; source: Float32Array }> => {
        const graph = buildGraph(
            device,
            scene,
            [["BlockMotionDatamosh", "D", { blockSize: 8 }]],
            [
                ["G.posW", "D.src"],
                ["G.mvec", "D.mvec"],
            ],
            ["D.dst"],
            kSize,
            kSize,
        );
        applyItemCamera(scene.camera, pannedCamera(0), 1);
        scene.camera.resetHistory();
        const frameCount = 4;
        for (let frame = 0; frame < frameCount; frame++) {
            applyItemCamera(scene.camera, pannedCamera(frame), 1);
            sampleFrame(graph, frame / kFrameRate, withFrameIndex ? frame : undefined);
            graph.execute(device.renderContext);
        }
        return { output: await read(device, graph.getOutput("D.dst")!), source: await read(device, graph.getOutput("G.posW")!) };
    };
    const withoutIndex = await renderClip(false);
    expectEq(bitwiseEqual(withoutIndex.output, withoutIndex.source), true, "without frameIndex the last frame equals its input");
    const withIndex = await renderClip(true);
    expectEq(bitwiseEqual(withIndex.output, withIndex.source), false, "with frameIndex the last frame is a moshed P-frame");
});

gpuTest("V2RFrameHooks.cameraTrackInterpolatesAndClamps", () => {
    const keys = panKeys(0, 2);
    const halfway = interpolateItemCamera(keys, 0.5 / kFrameRate);
    expectArrayClose(halfway.origin, pannedCamera(0.5).origin, 1e-12, "origin halfway between the first two keys");
    expectArrayClose(halfway.target, pannedCamera(0.5).target, 1e-12, "target halfway between the first two keys");
    expectEq(interpolateItemCamera(keys, -1), keys[0]!.camera, "before the first key the first camera holds");
    expectEq(interpolateItemCamera(keys, 10), keys[2]!.camera, "after the last key the last camera holds");
    expectEq(
        throws(() => interpolateItemCamera([keys[1]!, keys[0]!], 0)),
        true,
        "unordered keys are rejected",
    );
});

gpuTest("V2RFrameHooks.shakeIsExactOutsideEventsAndDoesNotAccumulate", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const shake = createCameraShake(kShake);
    applyItemCamera(scene.camera, kItemCamera, 1);
    const plain = cameraPose(scene);
    applyShakenItemCamera(scene.camera, kItemCamera, 1, shake, kQuietTime);
    expectEq(cameraPose(scene).join(), plain.join(), "before the event the shaken camera is exactly the item camera");
    applyShakenItemCamera(scene.camera, kItemCamera, 1, shake, kShakenTime);
    const shaken = cameraPose(scene);
    expectEq(shaken.join() === plain.join(), false, "during the event the camera moves");
    applyShakenItemCamera(scene.camera, kItemCamera, 1, shake, kShakenTime);
    expectEq(cameraPose(scene).join(), shaken.join(), "repeating a time repeats the pose (no accumulation)");

    const graph = litGraph(device, scene);
    const renderAt = async (time: number): Promise<Float32Array> => {
        applyShakenItemCamera(scene.camera, kItemCamera, 1, shake, time);
        graph.execute(device.renderContext);
        return read(device, graph.getOutput("L.color")!);
    };
    applyItemCamera(scene.camera, kItemCamera, 1);
    graph.execute(device.renderContext);
    const unshakenImage = await read(device, graph.getOutput("L.color")!);
    expectEq(bitwiseEqual(await renderAt(kQuietTime), unshakenImage), true, "a quiet frame renders bit-identically");
    expectEq(bitwiseEqual(await renderAt(kShakenTime), unshakenImage), false, "a shaken frame renders differently");
});

/** A shutter request over a pan on frames [-1, 13], with the scene clock at a quarter of presentation speed. */
function rampRequest(overrides: Partial<ItemShutterRequest> = {}): ItemShutterRequest {
    const quarterSpeed = 0.25;
    return {
        frameRate: kFrameRate,
        shutterAngleDegrees: 180,
        subSampleCount: 4,
        position: ItemShutterPosition.Center,
        sourceTimes: [
            { presentation: -1 / kFrameRate, source: (-1 / kFrameRate) * quarterSpeed },
            { presentation: 13 / kFrameRate, source: (13 / kFrameRate) * quarterSpeed },
        ],
        cameras: panKeys(-1, 13),
        ...overrides,
    };
}

gpuTest("V2RFrameHooks.shutterClocksSeparateSceneAndCamera", () => {
    const request = rampRequest();
    const frame = sampleItemShutter(createItemShutter(request), 12);
    expectEq(frame.subSamples.length, 4, "four sub-samples");
    const frameDuration = 1 / kFrameRate;
    expectArrayClose(
        [frame.clocks.camera.span, frame.clocks.scene.span],
        [frameDuration / 2, frameDuration / 8],
        1e-12,
        "a 180 degree shutter integrates half a frame of camera time and a quarter of that of scene time",
    );
    const singleClock = rampRequest({ sceneClock: ItemShutterClock.Presentation });
    const singleFrame = sampleItemShutter(createItemShutter(singleClock), 12);
    expectArrayClose(
        singleFrame.subSamples.map((subSample) => subSample.clocks.scene.time),
        singleFrame.subSamples.map((subSample) => subSample.clocks.camera.time),
        0,
        "the single-clock control puts the scene on presentation time",
    );
    const instantaneous = rampRequest({ shutterAngleDegrees: 0, subSampleCount: 8 });
    const instantFrame = sampleItemShutter(createItemShutter(instantaneous), 12);
    expectEq(instantFrame.subSamples.length, 1, "a 0 degree shutter renders one sample whatever the count");
    expectEq(instantFrame.subSamples[0]!.clocks.camera.time, 12 / kFrameRate, "at the frame time");
    expectEq(
        throws(() => sampleItemShutter(createItemShutter(request), 13)),
        true,
        "a frame whose open shutter runs past the last key is rejected instead of clamped",
    );
    expectEq(
        throws(() => createItemShutter(rampRequest({ position: "middle" as ItemShutterPosition }))),
        true,
        "an unknown position is rejected",
    );
});

gpuTest("V2RFrameHooks.readbackAccumulatorDecodesPaddedFormats", () => {
    // 1 x 2 RGBA8 image with rows padded to 8 bytes; the padding bytes must be ignored.
    const padded = new Uint8Array([255, 0, 51, 255, 9, 9, 9, 9, 0, 255, 102, 255, 9, 9, 9, 9]);
    const accumulator = new ReadbackAccumulator();
    accumulator.add("Out", { width: 1, height: 2, format: "rgba8unorm", bytes: padded }, 0.5);
    accumulator.add("Out", { width: 1, height: 2, format: "rgba8unorm", bytes: padded }, 0.5);
    const result = accumulator.result("Out");
    expectEq(result.format, "rgba32float", "accumulated images are RGBA32F");
    expectArrayClose(result.data, [1, 0, 0.2, 1, 0, 1, 0.4, 1], 1e-7, "unorm values scaled to [0, 1], padding skipped");
    expectEq(
        throws(() => accumulator.add("Srgb", { width: 1, height: 1, format: "rgba8unorm-srgb", bytes: new Uint8Array(4) }, 1)),
        true,
        "sRGB-encoded readbacks are rejected",
    );
});

gpuTest("V2RFrameHooks.zeroAngleShutterMatchesPlainFrame", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const graph = litGraph(device, scene);
    applyItemCamera(scene.camera, pannedCamera(6), 1);
    sampleFrame(graph, 6 / kFrameRate, 6);
    graph.execute(device.renderContext);
    const plain = await read(device, graph.getOutput("L.color")!);
    const request = rampRequest({ shutterAngleDegrees: 0, sceneClock: ItemShutterClock.Presentation });
    const rendered = await renderShutterSubSamples({
        renderContext: device.renderContext,
        graph,
        scene,
        withScene: true,
        request,
        frameIndex: 6,
        aspect: 1,
        cut: false,
        readbacks: ["L.color"],
    });
    expectEq(bitwiseEqual(rendered.images.get("L.color")!.data, plain), true, "a 0 degree shutter is the plain frame bit for bit");
});

gpuTest("V2RFrameHooks.shutterAveragesSubSampleRenders", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const graph = litGraph(device, scene);
    const request = rampRequest();
    const frame = sampleItemShutter(createItemShutter(request), 6);
    const expected = new Float64Array(kSize * kSize * 4);
    for (const subSample of frame.subSamples) {
        applyItemCamera(scene.camera, interpolateItemCamera(request.cameras, subSample.clocks.camera.time), 1);
        graph.execute(device.renderContext);
        const image = await read(device, graph.getOutput("L.color")!);
        image.forEach((value, index) => (expected[index]! += subSample.weight * value));
    }
    const rendered = await renderShutterSubSamples({
        renderContext: device.renderContext,
        graph,
        scene,
        withScene: true,
        request,
        frameIndex: 6,
        aspect: 1,
        cut: false,
        readbacks: ["L.color"],
    });
    const accumulated = rendered.images.get("L.color")!.data;
    expectArrayClose(accumulated, Float32Array.from(expected), kMeanTolerance, "the result is the weighted mean of the sub-sample renders");
    applyItemCamera(scene.camera, pannedCamera(6), 1);
    graph.execute(device.renderContext);
    const instantaneous = await read(device, graph.getOutput("L.color")!);
    expectEq(bitwiseEqual(accumulated, instantaneous), false, "the open shutter blurs the pan");
    expectEq(rendered.shutter.subSamples, 4, "one render per sub-sample");
});
