/**
 * MultiViewSubgraph tests on the stylization test scene (floor, two boxes, constant sky): cube faces against
 * standalone cameras, the main camera left exactly as it was, per-view camera history (motion vectors from each face's
 * own previous matrix, cuts), nesting, resource ownership and budget, and configuration errors. Inner graphs are
 * GBufferRaster only, so every expectation is geometric and computable on the CPU.
 */
import {
    Camera,
    MultiViewSubgraph,
    RenderGraph,
    RenderPass,
    RenderPassReflection,
    CubeFace,
    createCubeFaceViews,
    createPass,
    fovYToFocalLength,
    float3,
    kCubeFaceBases,
    type CameraPose,
    type DerivedView,
    type Device,
    type MultiViewSubgraphOptions,
    type RenderContext,
    type Scene,
    type Texture,
    type ViewGraphBuilder,
    type float4x4,
} from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { warmUp } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read, type V3 } from "./stylize-helpers.js";

const kViewSize = 64;
const kSky: V3 = [0.3, 0.35, 0.45];
// GBufferRaster's posW (RGBA32Float) plus its depth buffer (D32Float) are the inner graph's only field resources.
const kInnerBytesPerPixel = 16 + 4;
const kPositionBytesPerPixel = 16;
const kGenerousBudget = 256 * 1024 * 1024;
// Motion vectors are in uv units. Against a float64 CPU projection of the read-back positions they agree to ~1e-6
// (vp01 measures below 5e-7).
const kMotionTolerance = 1e-5;
// Without camera motion they are still not exactly zero: the interpolated previous clip position lands on the pixel
// centre only to float32 precision (a few 1e-5).
const kStillCameraMotion = 1e-4;
// A camera step of several centimetres moves the image by far more than this.
const kVisibleMotion = 1e-2;
// Tilted cameras are compared with an independently computed pose: world positions agree to float32 precision,
// and at most a handful of silhouette pixels may flip.
const kPositionTolerance = 1e-3;
const kMaxFlippedPixelShare = 0.002;

/** Inside the scene between the boxes, looking down -z with +y up (the cube faces are then world-aligned). */
const kAxisAlignedPose: CameraPose = { position: [0.2, 0.9, 1.6], target: [0.2, 0.9, -3.4], up: [0, 1, 0] };
/** Yawed, pitched and slightly rolled. */
const kTiltedPose: CameraPose = { position: [0.4, 1.1, 1.9], target: [-1.6, 0.4, -2.2], up: [0.1, 1, 0.05] };

/** A pass that renders a MultiViewSubgraph during the outer graph's execution, as an effect pass would. */
class MultiViewProbe extends RenderPass {
    constructor(
        device: Device,
        private readonly mSubgraph: MultiViewSubgraph,
    ) {
        super(device);
    }

    override reflect(): RenderPassReflection {
        return new RenderPassReflection();
    }

    override execute(context: RenderContext): void {
        this.mSubgraph.execute(context, this.scene!);
    }
}

/** Inner graph of every view: a center-sampled G-buffer. */
const gbufferViewGraph: ViewGraphBuilder = (device, view) => {
    const graph = new RenderGraph(device, `MultiViewTest:${view.name}`);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    return graph;
};

function cubeSubgraph(
    device: Device,
    channels: Record<string, string> = { posW: "G.posW" },
    maxBytes = kGenerousBudget,
): MultiViewSubgraph {
    return new MultiViewSubgraph(device, {
        views: createCubeFaceViews(),
        width: kViewSize,
        height: kViewSize,
        channels,
        buildGraph: gbufferViewGraph,
        maxBytes,
        name: "CubeTest",
    });
}

function setMainPose(scene: Scene, pose: CameraPose): void {
    scene.camera.setPosition(new float3(...pose.position));
    scene.camera.setTarget(new float3(...pose.target));
    scene.camera.setUpVector(new float3(...pose.up));
    scene.camera.setAspectRatio(1);
}

/** `pose` moved by `step` metres along x and turned by `yawStep` radians about +y, per frame. */
function movingPose(pose: CameraPose, frame: number, step: number, yawStep: number): CameraPose {
    const direction = pose.target.map((value, axis) => value - pose.position[axis]!);
    const angle = yawStep * frame;
    const turned: V3 = [
        Math.cos(angle) * direction[0]! + Math.sin(angle) * direction[2]!,
        direction[1]!,
        -Math.sin(angle) * direction[0]! + Math.cos(angle) * direction[2]!,
    ];
    const position: V3 = [pose.position[0] + step * frame, pose.position[1], pose.position[2]];
    return { position, target: [position[0] + turned[0], position[1] + turned[1], position[2] + turned[2]], up: pose.up };
}

/** The pose of cube face `face` around `main`, computed here without DerivedViews (float64). */
function faceCameraPose(main: CameraPose, face: number): CameraPose {
    const normalize = (v: readonly number[]): V3 => {
        const length = Math.hypot(v[0]!, v[1]!, v[2]!);
        return [v[0]! / length, v[1]! / length, v[2]! / length];
    };
    const forward = normalize(main.target.map((value, axis) => value - main.position[axis]!));
    const right = normalize([
        forward[1] * main.up[2] - forward[2] * main.up[1],
        forward[2] * main.up[0] - forward[0] * main.up[2],
        forward[0] * main.up[1] - forward[1] * main.up[0],
    ]);
    const up: V3 = [
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    ];
    const toWorld = (local: readonly number[]): V3 =>
        [0, 1, 2].map((axis) => right[axis]! * local[0]! + up[axis]! * local[1]! - forward[axis]! * local[2]!) as V3;
    const basis = kCubeFaceBases[face]!;
    const direction = toWorld(basis.forward);
    return {
        position: main.position,
        target: [main.position[0] + direction[0], main.position[1] + direction[1], main.position[2] + direction[2]],
        up: toWorld(basis.up),
    };
}

/** Renders `pose` with the scene's own camera through a standalone G-buffer graph; returns posW. */
async function renderStandalone(device: Device, scene: Scene, pose: CameraPose, view: DerivedView): Promise<Float32Array> {
    setMainPose(scene, pose);
    scene.camera.setFocalLength(fovYToFocalLength((view.fovYDegrees * Math.PI) / 180, scene.camera.getFrameHeight()));
    scene.camera.setAspectRatio(view.aspectRatio);
    const graph = gbufferViewGraph(device, view, 0);
    graph.onResize(kViewSize, kViewSize);
    graph.markOutput("G.posW");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("G.posW")!);
}

async function readLayer(device: Device, texture: Texture, layer: number): Promise<Float32Array> {
    const raw = await device.renderContext.readTextureSubresource(texture, 0, layer);
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

async function readLayers(device: Device, texture: Texture, count: number): Promise<Float32Array[]> {
    const layers: Float32Array[] = [];
    for (let layer = 0; layer < count; layer++) layers.push(await readLayer(device, texture, layer));
    return layers;
}

/** Largest position difference over pixels covered in both images, and the share of pixels covered in only one. */
function comparePositions(actual: Float32Array, expected: Float32Array): { maxDifference: number; flippedShare: number } {
    let maxDifference = 0;
    let flipped = 0;
    for (let pixel = 0; pixel < actual.length / 4; pixel++) {
        const covered = [actual[pixel * 4 + 3] !== 0, expected[pixel * 4 + 3] !== 0];
        if (covered[0] !== covered[1]) flipped++;
        if (!covered[0] || !covered[1]) continue;
        for (let axis = 0; axis < 3; axis++)
            maxDifference = Math.max(maxDifference, Math.abs(actual[pixel * 4 + axis]! - expected[pixel * 4 + axis]!));
    }
    return { maxDifference, flippedShare: flipped / (actual.length / 4) };
}

/**
 * Largest difference between GBufferRaster's motion vectors and those implied by `previousViewProj`: the previous
 * texture coordinate of each pixel's world position minus the pixel centre's (Falcor's calcMotionVector).
 */
function motionError(
    positions: Float32Array,
    motion: Float32Array,
    previousViewProj: float4x4,
): { maxError: number; coveredPixels: number } {
    const m = previousViewProj.data;
    let maxError = 0;
    let coveredPixels = 0;
    for (let y = 0; y < kViewSize; y++) {
        for (let x = 0; x < kViewSize; x++) {
            const pixel = y * kViewSize + x;
            if (positions[pixel * 4 + 3] === 0) continue;
            coveredPixels++;
            const p = [positions[pixel * 4]!, positions[pixel * 4 + 1]!, positions[pixel * 4 + 2]!, 1];
            const clip = [0, 1, 2, 3].map(
                (row) => m[row * 4]! * p[0]! + m[row * 4 + 1]! * p[1]! + m[row * 4 + 2]! * p[2]! + m[row * 4 + 3]! * p[3]!,
            );
            const previousU = 0.5 * (clip[0]! / clip[3]!) + 0.5;
            const previousV = -0.5 * (clip[1]! / clip[3]!) + 0.5;
            const expectedU = previousU - (x + 0.5) / kViewSize;
            const expectedV = previousV - (y + 0.5) / kViewSize;
            maxError = Math.max(maxError, Math.abs(motion[pixel * 2]! - expectedU), Math.abs(motion[pixel * 2 + 1]! - expectedV));
        }
    }
    return { maxError, coveredPixels };
}

function maxAbs(values: Float32Array): number {
    let largest = 0;
    for (const value of values) largest = Math.max(largest, Math.abs(value));
    return largest;
}

/** Everything a camera exposes, for before/after comparisons. */
function cameraState(camera: Camera): string {
    return JSON.stringify({
        data: camera.getData(),
        key: camera.getChangeKey(),
        epoch: camera.historyEpoch,
        frameHeight: camera.getFrameHeight(),
    });
}

gpuTest("MultiViewSubgraph.cubeFacesMatchStandaloneCameras", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    const views = createCubeFaceViews();
    const standalone = async (pose: CameraPose) => {
        const faces: Float32Array[] = [];
        for (let face = 0; face < views.length; face++)
            faces.push(await renderStandalone(device, scene, faceCameraPose(pose, face), views[face]!));
        return faces;
    };

    // Axis-aligned main camera: the face poses are exact, so the faces must match bit for bit. The standalone faces are
    // rendered before and after the subgraph; a driver that re-optimises a pipeline in between changes last bits of
    // both renders alike (see fx-helpers coldVsConsecutive), so a face matching either counts.
    const before = await standalone(kAxisAlignedPose);
    const subgraph = cubeSubgraph(device);
    setMainPose(scene, kAxisAlignedPose);
    subgraph.execute(device.renderContext, scene);
    const faces = await readLayers(device, subgraph.getChannel("posW")!, views.length);
    const after = await standalone(kAxisAlignedPose);
    views.forEach((view, face) => {
        // Every face but the upward one, which sees only sky, shows the floor or the boxes.
        const covered = faces[face]!.filter((_, index) => index % 4 === 3 && faces[face]![index] !== 0).length;
        expectEq(covered > 0, face !== CubeFace.PositiveY, `face ${view.name} shows geometry`);
        expectEq(
            bitwiseEqual(faces[face]!, before[face]!) || bitwiseEqual(faces[face]!, after[face]!),
            true,
            `face ${view.name} equals its standalone camera bit for bit`,
        );
    });

    // Tilted main camera: the standalone poses come from an independent float64 computation.
    const tiltedReference = await standalone(kTiltedPose);
    setMainPose(scene, kTiltedPose);
    subgraph.execute(device.renderContext, scene);
    const tiltedFaces = await readLayers(device, subgraph.getChannel("posW")!, views.length);
    views.forEach((view, face) => {
        const { maxDifference, flippedShare } = comparePositions(tiltedFaces[face]!, tiltedReference[face]!);
        console.error(
            `# tilted face ${view.name}: max position difference ${maxDifference.toExponential(2)}, flipped share ${flippedShare}`,
        );
        expectEq(
            maxDifference <= kPositionTolerance,
            true,
            `tilted face ${view.name} positions within ${kPositionTolerance} (got ${maxDifference})`,
        );
        expectEq(flippedShare <= kMaxFlippedPixelShare, true, `tilted face ${view.name} coverage agrees (flipped share ${flippedShare})`);
    });
    subgraph.dispose(device.renderContext);
});

gpuTest("MultiViewSubgraph.mainCameraStateUnchanged", async ({ device }) => {
    // Two identical scenes rendered in lockstep; only the first graph contains the subgraph. Halton jitter makes the
    // main camera's jitter sequence part of the state that must not advance.
    const scenes = [makeScene(device, kSky), makeScene(device, kSky)];
    for (const scene of scenes) await warmUp(device, scene);
    const subgraph = cubeSubgraph(device, { posW: "G.posW", mvec: "G.mvec" });
    const graphs = scenes.map((scene, index) => {
        const graph = new RenderGraph(device, `MainCameraTest${index}`);
        graph.onResize(kViewSize, kViewSize);
        if (index === 0) graph.addPass(new MultiViewProbe(device, subgraph), "Probe");
        graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Halton" }), "G");
        graph.markOutput("G.posW");
        graph.markOutput("G.mvec");
        graph.setScene(scene);
        return graph;
    });

    const frames = 4;
    for (let frame = 0; frame < frames; frame++) {
        const pose = movingPose(kAxisAlignedPose, frame, 0.05, 0.03);
        for (const scene of scenes) setMainPose(scene, pose);
        const mainBefore = cameraState(scenes[0]!.camera);
        graphs.forEach((graph) => graph.execute(device.renderContext));
        const outputs = await Promise.all(
            graphs.map(async (graph) => [await read(device, graph.getOutput("G.posW")!), await read(device, graph.getOutput("G.mvec")!)]),
        );
        expectEq(bitwiseEqual(outputs[0]![0]!, outputs[1]![0]!), true, `frame ${frame}: outer posW unaffected by the subgraph`);
        expectEq(bitwiseEqual(outputs[0]![1]!, outputs[1]![1]!), true, `frame ${frame}: outer motion vectors unaffected by the subgraph`);
        expectEq(
            cameraState(scenes[0]!.camera),
            cameraState(scenes[1]!.camera),
            `frame ${frame}: main camera state equals the camera of the graph without subgraph`,
        );
        expectEq(scenes[0]!.camera === scenes[0]!.getCameras()[0], true, `frame ${frame}: the selected camera is the scene camera again`);
        expectEq(scenes[0]!.hasCameraOverride(), false, `frame ${frame}: no override left active`);
        // Sanity check of the comparison: from frame 1 on, executing rolls the previous matrix and the Halton jitter.
        if (frame > 0) expectEq(mainBefore === cameraState(scenes[0]!.camera), false, `frame ${frame}: executing advanced the main camera`);
    }

    // A direct execute between frames leaves every observable field, including the jitter and prev matrices, alone.
    const scene = scenes[0]!;
    const before = cameraState(scene.camera);
    const epoch = scene.camera.historyEpoch;
    subgraph.execute(device.renderContext, scene);
    expectEq(cameraState(scene.camera), before, "main camera state after a direct execute");
    expectEq(scene.camera.historyEpoch, epoch, "main camera history epoch");
    subgraph.dispose(device.renderContext);
});

gpuTest("MultiViewSubgraph.perViewMotionHistory", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    const subgraph = cubeSubgraph(device, { posW: "G.posW", mvec: "G.mvec" });
    const outer = new RenderGraph(device, "PerViewHistoryTest");
    outer.onResize(kViewSize, kViewSize);
    outer.addPass(new MultiViewProbe(device, subgraph), "Probe");
    outer.setScene(scene);
    const faceCount = subgraph.views.length;
    const viewProjections = () => subgraph.views.map((_, face) => subgraph.getViewCamera(face).getData().viewProjMatNoJitter.clone());
    const renderFrame = async (pose: CameraPose) => {
        setMainPose(scene, pose);
        outer.execute(device.renderContext);
        return {
            positions: await readLayers(device, subgraph.getChannel("posW")!, faceCount),
            motion: await readLayers(device, subgraph.getChannel("mvec")!, faceCount),
        };
    };

    // Frame 0 starts every view's history: no camera motion anywhere.
    const first = await renderFrame(movingPose(kTiltedPose, 0, 0.08, 0.05));
    first.motion.forEach((motion, face) =>
        expectEq(maxAbs(motion) <= kStillCameraMotion, true, `frame 0 face ${face}: no motion on the first frame (${maxAbs(motion)})`),
    );
    const previous = viewProjections();

    // Frame 1: the main camera moved and turned; each face's motion follows from that face's own previous matrix.
    const second = await renderFrame(movingPose(kTiltedPose, 1, 0.08, 0.05));
    for (let face = 0; face < faceCount; face++) {
        const camera = subgraph.getViewCamera(face);
        expectEq(
            Array.from(camera.getData().prevViewProjMatNoJitter.data),
            Array.from(previous[face]!.data),
            `face ${face} keeps its own previous matrix`,
        );
        const own = motionError(second.positions[face]!, second.motion[face]!, previous[face]!);
        if (own.coveredPixels === 0) continue; // the upward face sees only sky
        console.error(
            `# face ${face}: motion error ${own.maxError.toExponential(2)} over ${own.coveredPixels} px, max motion ${maxAbs(second.motion[face]!).toFixed(4)}`,
        );
        expectEq(own.maxError <= kMotionTolerance, true, `face ${face}: motion matches its own previous matrix (error ${own.maxError})`);
        expectEq(maxAbs(second.motion[face]!) > kVisibleMotion, true, `face ${face}: the camera motion is visible`);
        // Negative control: the neighbouring face's previous matrix does not explain this face's motion.
        const other = motionError(second.positions[face]!, second.motion[face]!, previous[(face + 2) % faceCount]!);
        expectEq(
            other.maxError > kVisibleMotion,
            true,
            `face ${face}: another face's previous matrix does not fit (error ${other.maxError})`,
        );
    }

    // A cut of the main camera (Camera.resetHistory) starts a new history in every view.
    const epochs = subgraph.views.map((_, face) => subgraph.getViewCamera(face).historyEpoch);
    scene.camera.resetHistory();
    const afterReset = await renderFrame(movingPose(kTiltedPose, 4, 0.08, 0.05));
    afterReset.motion.forEach((motion, face) => {
        expectEq(
            maxAbs(motion) <= kStillCameraMotion,
            true,
            `face ${face}: no motion right after the main camera's cut (${maxAbs(motion)})`,
        );
        expectEq(subgraph.getViewCamera(face).historyEpoch > epochs[face]!, true, `face ${face}: history epoch advanced`);
    });

    // A re-primed main camera (another graph rendered it at the new pose first) is a cut as well.
    const primePose = movingPose(kAxisAlignedPose, 2, 0.08, -0.05);
    setMainPose(scene, primePose);
    const prime = gbufferViewGraph(device, subgraph.views[0]!, 0);
    prime.onResize(16, 16);
    prime.markOutput("G.posW");
    prime.setScene(scene);
    prime.execute(device.renderContext);
    const afterPrime = await renderFrame(primePose);
    afterPrime.motion.forEach((motion, face) =>
        expectEq(maxAbs(motion) <= kStillCameraMotion, true, `face ${face}: no motion after a primed cut (${maxAbs(motion)})`),
    );
    subgraph.dispose(device.renderContext);
});

gpuTest("MultiViewSubgraph.nestedViewsCompose", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    // Each level looks 90 degrees to the right of the camera it is derived from.
    const turnRight: DerivedView = { name: "right", forward: [1, 0, 0], up: [0, 1, 0], fovYDegrees: 70, aspectRatio: 1 };
    const inner = new MultiViewSubgraph(device, {
        views: [turnRight],
        width: kViewSize,
        height: kViewSize,
        channels: { posW: "G.posW" },
        buildGraph: gbufferViewGraph,
        maxBytes: kGenerousBudget,
        name: "Inner",
    });
    const outer = new MultiViewSubgraph(device, {
        views: [turnRight],
        width: kViewSize,
        height: kViewSize,
        channels: { posW: "G.posW" },
        buildGraph: (graphDevice, view) => {
            const graph = gbufferViewGraph(graphDevice, view, 0);
            graph.addPass(new MultiViewProbe(graphDevice, inner), "Probe");
            return graph;
        },
        maxBytes: kGenerousBudget,
        name: "Outer",
    });

    setMainPose(scene, kAxisAlignedPose);
    const main = scene.camera;
    const before = cameraState(main);
    outer.execute(device.renderContext, scene);
    const outerView = await readLayer(device, outer.getChannel("posW")!, 0);
    const innerView = await readLayer(device, inner.getChannel("posW")!, 0);
    expectEq(cameraState(main), before, "main camera untouched by nested subgraphs");
    expectEq(scene.camera === main && !scene.hasCameraOverride(), true, "the main camera is the scene camera again");

    // Right of the main camera is +x; right of that is +z (looking backwards).
    const position = kAxisAlignedPose.position;
    const lookRight: CameraPose = { position, target: [position[0] + 1, position[1], position[2]], up: [0, 1, 0] };
    const lookBack: CameraPose = { position, target: [position[0], position[1], position[2] + 1], up: [0, 1, 0] };
    const [rightReference, backReference] = [
        await renderStandalone(device, scene, lookRight, turnRight),
        await renderStandalone(device, scene, lookBack, turnRight),
    ];
    expectEq(bitwiseEqual(outerView, rightReference!), true, "outer view equals a camera turned right");
    expectEq(bitwiseEqual(innerView, backReference!), true, "nested view equals a camera turned right twice");
    outer.dispose(device.renderContext);
    inner.dispose(device.renderContext);
});

gpuTest("MultiViewSubgraph.resourceBudgetAndDispose", async ({ device }) => {
    const scenes = [makeScene(device, kSky), makeScene(device, kSky)];
    for (const scene of scenes) await warmUp(device, scene);
    const scene = scenes[0]!;
    setMainPose(scene, kAxisAlignedPose);
    const faceCount = 6;
    const pixels = kViewSize * kViewSize * faceCount;
    const expectedBytes = pixels * (kInnerBytesPerPixel + kPositionBytesPerPixel);

    const subgraph = cubeSubgraph(device);
    expectEq(subgraph.allocatedBytes, 0, "nothing allocated before the first execute");
    expectEq(subgraph.getChannel("posW"), null, "no channel array before the first execute");
    subgraph.execute(device.renderContext, scene);
    expectEq(subgraph.allocatedBytes, expectedBytes, "inner graphs plus channel array");
    const array = subgraph.getChannel("posW")!;
    expectEq([array.width, array.height, array.arraySize], [kViewSize, kViewSize, faceCount], "channel array shape");
    const firstRender = await readLayers(device, array, faceCount);

    subgraph.dispose(device.renderContext);
    expectEq(subgraph.allocatedBytes, 0, "dispose releases everything");
    expectEq(subgraph.getChannel("posW"), null, "dispose drops the channel array");
    subgraph.execute(device.renderContext, scene);
    const secondRender = await readLayers(device, subgraph.getChannel("posW")!, faceCount);
    expectEq(subgraph.allocatedBytes, expectedBytes, "re-executing after dispose reallocates the same amount");
    expectEq(
        secondRender.every((layer, face) => bitwiseEqual(layer, firstRender[face]!)),
        true,
        "same images after dispose and re-execute",
    );

    // A different scene re-prepares the subgraph for it.
    setMainPose(scenes[1]!, kAxisAlignedPose);
    subgraph.execute(device.renderContext, scenes[1]!);
    expectEq(subgraph.allocatedBytes, expectedBytes, "re-prepared for another scene");
    subgraph.dispose(device.renderContext);

    // One byte short of the budget: execute throws and leaves nothing allocated.
    const tight = cubeSubgraph(device, { posW: "G.posW" }, expectedBytes - 1);
    let message = "";
    try {
        tight.execute(device.renderContext, scene);
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(/exceeding maxBytes/.test(message), true, `over-budget configuration rejected (${message})`);
    expectEq(tight.allocatedBytes, 0, "nothing left allocated after the rejection");
    expectEq(tight.getChannel("posW"), null, "no channel array after the rejection");
    expectEq(scene.hasCameraOverride(), false, "no override left active after the rejection");
    const exact = cubeSubgraph(device, { posW: "G.posW" }, expectedBytes);
    exact.execute(device.renderContext, scene);
    expectEq(exact.allocatedBytes, expectedBytes, "an exactly sufficient budget is accepted");
    exact.dispose(device.renderContext);
});

gpuTest("MultiViewSubgraph.invalidConfigurationsRejected", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    setMainPose(scene, kAxisAlignedPose);
    const views = createCubeFaceViews();
    const base: MultiViewSubgraphOptions = {
        views,
        width: kViewSize,
        height: kViewSize,
        channels: { posW: "G.posW" },
        buildGraph: gbufferViewGraph,
        maxBytes: kGenerousBudget,
    };
    const errorOf = (action: () => void): string => {
        try {
            action();
        } catch (error) {
            return (error as Error).message;
        }
        return "";
    };
    // Each case breaks one option; the cast lets the deliberately invalid values through the type checker.
    const constructorCases: [string, Record<string, unknown>, RegExp][] = [
        ["zero width", { width: 0 }, /width must be an integer/],
        ["fractional height", { height: 10.5 }, /height must be an integer/],
        ["no channels", { channels: {} }, /at least one channel/],
        ["channel without pass", { channels: { posW: "posW" } }, /"Pass.field"/],
        ["zero budget", { maxBytes: 0 }, /maxBytes must be a positive integer/],
        ["duplicate view names", { views: [views[0]!, views[0]!] }, /duplicate name/],
        ["no builder", { buildGraph: undefined }, /buildGraph must be a function/],
    ];
    for (const [label, change, pattern] of constructorCases) {
        const message = errorOf(() => new MultiViewSubgraph(device, { ...base, ...change } as MultiViewSubgraphOptions));
        expectEq(pattern.test(message), true, `${label} rejected by the constructor (${message})`);
    }

    const main = scene.camera;
    // [label, subgraph, expected error, whether the failure happens while allocating (and so leaves nothing allocated)]
    const executeCases: [string, MultiViewSubgraph, RegExp, boolean][] = [];
    const shared = gbufferViewGraph(device, views[0]!, 0);
    executeCases.push([
        "shared inner graph",
        new MultiViewSubgraph(device, { ...base, buildGraph: () => shared }),
        /same graph for two views/,
        true,
    ]);
    executeCases.push([
        "missing inner output",
        new MultiViewSubgraph(device, { ...base, channels: { posW: "G.noSuchField" } }),
        /has no texture output 'G.noSuchField'/,
        true,
    ]);
    const selfReferencing: MultiViewSubgraph = new MultiViewSubgraph(device, {
        ...base,
        buildGraph: (graphDevice, view) => {
            const graph = gbufferViewGraph(graphDevice, view, 0);
            graph.addPass(new MultiViewProbe(graphDevice, selfReferencing), "Probe");
            return graph;
        },
    });
    executeCases.push(["subgraph inside its own view", selfReferencing, /executed from inside one of its own views/, false]);
    for (const [label, subgraph, pattern, failsWhileAllocating] of executeCases) {
        const message = errorOf(() => subgraph.execute(device.renderContext, scene));
        expectEq(pattern.test(message), true, `${label} rejected on execute (${message})`);
        expectEq(scene.camera === main && !scene.hasCameraOverride(), true, `${label}: main camera restored after the error`);
        if (failsWhileAllocating) expectEq(subgraph.allocatedBytes, 0, `${label}: nothing left allocated`);
        subgraph.dispose(device.renderContext);
    }

    const derived = new Camera("derived");
    const selectMessage = scene.withCameraOverride(derived, () => errorOf(() => scene.selectCamera(0)));
    expectEq(
        /not allowed while a camera override renders/.test(selectMessage),
        true,
        `selectCamera rejected during an override (${selectMessage})`,
    );
    expectEq(scene.camera === main, true, "override ended");
    const unknownChannel = errorOf(() => cubeSubgraph(device).getChannel("color"));
    expectEq(/unknown channel 'color'/.test(unknownChannel), true, `unknown channel name rejected (${unknownChannel})`);
});
