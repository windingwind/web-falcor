/**
 * Event camera shake on a rendered G-buffer over a moving authored camera: frames outside events equal the unshaken
 * animation bit for bit, a marker the base camera keeps centred moves as the CPU projection of the shaken pose predicts
 * and within the bound implied by the configured maxima, and a reordered replay of the frame times is bitwise identical.
 */
import {
    Camera,
    CameraAnimation,
    CameraShake,
    ScalarCurve,
    Scene,
    ShakenCameraAnimation,
    Vector3Curve,
    float2,
    float3,
    float4,
    focalLengthToFovY,
    length3,
    mulMatVec,
    type CameraAnimationSample,
    type Device,
    type RenderGraph,
} from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { bitwiseEqual, log, read } from "./stylize-helpers.js";

// Square target with an even size, so the image centre lies on a pixel corner.
const kImageSize = 160;
const kFrameRate = 30;
// A 0.3 m red marker at the world origin facing +z, and a blue backdrop 4 m behind it that fills every shaken view.
const kMarkerHalfSize = 0.15;
const kBackdropHalfSize = 6;
const kBackdropDepth = -4;
// 35 mm on the 24 mm film height: about 38 degrees vertical field of view, so the marker spans about 23 pixels.
const kFocalLength = 35;
// Camera's default film height in millimetres (Falcor's 35 mm film convention).
const kFilmHeight = 24;
const kRadiansPerDegree = Math.PI / 180;
// Larger than the defaults so the displacement is many pixels and the bound is tested well away from raster noise.
const kMaxima = {
    right: 0.05,
    up: 0.05,
    forward: 0.02,
    yaw: 2 * kRadiansPerDegree,
    pitch: 2 * kRadiansPerDegree,
    roll: 3 * kRadiansPerDegree,
};
// A heavy hit at frame 15 and a lighter one at frame 24 while the first still rings; both end before frame 38.
const kEvents = [
    { time: 0.5, strength: 1, decaySeconds: 0.12, frequency: 12 },
    { time: 0.8, strength: 0.7, decaySeconds: 0.1, frequency: 18 },
];
const kQuietFrames = [0, 6, 12, 14, 40, 52];
const kShakenFrames = [15, 16, 17, 18, 20, 22, 24, 25, 26, 28, 30];
// Pixel-centre centroids of a rasterised square differ from the projected centre by quantisation (well under a pixel)
// and by perspective foreshortening of the 0.3 m marker (below 0.2 pixels here).
const kCentroidTolerancePixels = 1;
// A predicted move of this many pixels must change the marker's raster coverage.
const kVisibleMovePixels = 1.5;
// The heavy hit's onset frame is predicted to move the marker by about 11 pixels; require a clearly visible peak.
const kMinimumPeakDisplacementPixels = 4;

/** Two vertical quads: the red marker (material 0) and the blue backdrop (material 1). */
function makeShakeScene(device: Device): Scene {
    const quads = [
        { z: 0, halfSize: kMarkerHalfSize, materialID: 0 },
        { z: kBackdropDepth, halfSize: kBackdropHalfSize, materialID: 1 },
    ];
    const meshes = quads.map(({ z, halfSize, materialID }) => ({
        vertices: [
            new float3(-halfSize, -halfSize, z),
            new float3(halfSize, -halfSize, z),
            new float3(halfSize, halfSize, z),
            new float3(-halfSize, halfSize, z),
        ].map((position) => ({ position, normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    }));
    const scene = new Scene(device, meshes, [
        { basic: { baseColor: new float4(0.9, 0.1, 0.1, 1) } },
        { basic: { baseColor: new float4(0.1, 0.2, 0.9, 1) } },
    ]);
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setFocalLength(kFocalLength);
    scene.camera.setAspectRatio(1);
    return scene;
}

interface ShakeFixture {
    readonly scene: Scene;
    readonly graph: RenderGraph;
    /** Staged camera: an arc that always aims at the marker, every pose channel authored. */
    readonly animation: CameraAnimation;
    readonly shake: CameraShake;
    readonly shaken: ShakenCameraAnimation;
}

function makeFixture(device: Device): ShakeFixture {
    const scene = makeShakeScene(device);
    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kImageSize, kImageSize);
    const animation = new CameraAnimation({
        position: new Vector3Curve([
            { time: 0, value: new float3(0, 0, 3) },
            { time: 2, value: new float3(0.8, 0.3, 2.6) },
        ]),
        target: new Vector3Curve([{ time: 0, value: new float3(0, 0, 0) }]),
        up: new Vector3Curve([{ time: 0, value: new float3(0, 1, 0) }]),
        focalLength: new ScalarCurve([{ time: 0, value: kFocalLength }]),
    });
    const shake = new CameraShake({ events: kEvents, seed: 23, maxima: kMaxima });
    const shaken = new ShakenCameraAnimation({ shake, base: animation, baseline: scene.camera });
    return { scene, graph, animation, shake, shaken };
}

interface RenderedFrame {
    readonly color: Float32Array;
    readonly position: Float32Array;
}

async function renderFrame(device: Device, graph: RenderGraph): Promise<RenderedFrame> {
    graph.execute(device.renderContext);
    return { color: await read(device, graph.getOutput("G.diffuseOpacity")!), position: await read(device, graph.getOutput("G.posW")!) };
}

function sameFrame(a: RenderedFrame, b: RenderedFrame): boolean {
    return bitwiseEqual(a.color, b.color) && bitwiseEqual(a.position, b.position);
}

/** Centroid of the marker's pixel centres, in pixels with y down, from the measured raster coverage. */
function markerCentroid(color: Float32Array): [number, number] {
    let count = 0;
    let sumX = 0;
    let sumY = 0;
    for (let pixel = 0; pixel < kImageSize * kImageSize; pixel++) {
        const isMarker = color[pixel * 4]! > 0.8 && color[pixel * 4 + 2]! < 0.2;
        if (!isMarker) continue;
        count++;
        sumX += (pixel % kImageSize) + 0.5;
        sumY += Math.floor(pixel / kImageSize) + 0.5;
    }
    if (count === 0) throw new Error("the marker is not visible");
    return [sumX / count, sumY / count];
}

/** Pixel position of the world origin seen through a pose, using the same Camera matrices as the renderer. */
function projectOrigin(pose: CameraAnimationSample): [number, number] {
    const camera = new Camera();
    camera.setAspectRatio(1);
    camera.setPosition(pose.position);
    camera.setTarget(pose.target);
    camera.setUpVector(pose.up);
    camera.setFocalLength(pose.focalLength);
    const clip = mulMatVec(camera.getData().viewProjMatNoJitter, new float4(0, 0, 0, 1));
    return [(0.5 + (0.5 * clip.x) / clip.w) * kImageSize, (0.5 - (0.5 * clip.y) / clip.w) * kImageSize];
}

/**
 * Largest image distance of a point the base camera centres, at `distance` metres: the ray to it leaves the base axis by
 * at most atan((right + up) / (distance - forward)) after translation, yaw and pitch tilt the axis by at most their sum,
 * and roll turns about the axis without changing the angle. A pinhole maps that angle to focalPixels * tan(angle).
 */
function displacementBoundPixels(distance: number): number {
    const focalPixels = (0.5 * kImageSize) / Math.tan(0.5 * focalLengthToFovY(kFocalLength, kFilmHeight));
    const lateralAngle = Math.atan((kMaxima.right + kMaxima.up) / (distance - kMaxima.forward));
    return focalPixels * Math.tan(kMaxima.yaw + kMaxima.pitch + lateralAngle);
}

gpuTest("CameraShake.quietFramesMatchUnshakenAnimation", async ({ device }) => {
    const { scene, graph, animation, shaken } = makeFixture(device);
    let visibleMoves = 0;
    for (const frameIndex of [...kQuietFrames, ...kShakenFrames]) {
        const time = frameIndex / kFrameRate;
        animation.apply(scene.camera, time);
        const unshaken = await renderFrame(device, graph);
        shaken.apply(scene.camera, time);
        const withShake = await renderFrame(device, graph);
        if (kQuietFrames.includes(frameIndex)) {
            expectEq(sameFrame(withShake, unshaken), true, `frame ${frameIndex} outside events equals the staged camera bit for bit`);
        } else {
            expectEq(bitwiseEqual(withShake.position, unshaken.position), false, `frame ${frameIndex} during an event moves the view`);
            const [x, y] = projectOrigin(shaken.sample(scene.camera, time));
            if (Math.hypot(x - kImageSize / 2, y - kImageSize / 2) < kVisibleMovePixels) continue;
            visibleMoves++;
            expectEq(bitwiseEqual(withShake.color, unshaken.color), false, `frame ${frameIndex} shows the predicted marker move`);
        }
    }
    expectEq(visibleMoves > kShakenFrames.length / 2, true, `most event frames move the marker visibly (${visibleMoves})`);
});

gpuTest("CameraShake.markerDisplacementWithinMaximaBound", async ({ device }) => {
    const { scene, graph, animation, shaken } = makeFixture(device);
    const centre = kImageSize / 2;
    for (const frameIndex of kQuietFrames.slice(0, 2)) {
        animation.apply(scene.camera, frameIndex / kFrameRate);
        const [x, y] = markerCentroid((await renderFrame(device, graph)).color);
        expectEq(Math.hypot(x - centre, y - centre) < kCentroidTolerancePixels, true, `unshaken frame ${frameIndex} centres the marker`);
    }

    let largestDisplacement = 0;
    for (const frameIndex of kShakenFrames) {
        const time = frameIndex / kFrameRate;
        shaken.apply(scene.camera, time);
        const [x, y] = markerCentroid((await renderFrame(device, graph)).color);
        const [expectedX, expectedY] = projectOrigin(shaken.sample(scene.camera, time));
        const displacement = Math.hypot(x - centre, y - centre);
        const bound = displacementBoundPixels(length3(animation.sample(scene.camera, time).position));
        log(
            `frame ${frameIndex}: marker (${x.toFixed(2)}, ${y.toFixed(2)}), projected (${expectedX.toFixed(2)}, ` +
                `${expectedY.toFixed(2)}), displacement ${displacement.toFixed(2)} px, bound ${bound.toFixed(2)} px`,
        );
        const projectionError = Math.hypot(x - expectedX, y - expectedY);
        expectEq(projectionError <= kCentroidTolerancePixels, true, `frame ${frameIndex} marker follows the shaken pose's projection`);
        expectEq(displacement <= bound + kCentroidTolerancePixels, true, `frame ${frameIndex} displacement stays within the maxima bound`);
        largestDisplacement = Math.max(largestDisplacement, displacement);
    }
    expectEq(
        largestDisplacement > kMinimumPeakDisplacementPixels,
        true,
        `the shake displaces the marker by several pixels (largest ${largestDisplacement.toFixed(2)})`,
    );
});

gpuTest("CameraShake.reorderedReplayIsBitwiseIdentical", async ({ device }) => {
    const { scene, graph, shaken } = makeFixture(device);
    const frames = [...kQuietFrames, ...kShakenFrames].sort((a, b) => a - b);
    const forward = new Map<number, RenderedFrame>();
    for (const frameIndex of frames) {
        shaken.apply(scene.camera, frameIndex / kFrameRate);
        forward.set(frameIndex, await renderFrame(device, graph));
    }
    // Reverse order with every other frame repeated, as a scrubbing editor or a parallel capture would request them.
    const replay = [...frames].reverse().flatMap((frameIndex, position) => (position % 2 === 0 ? [frameIndex, frameIndex] : [frameIndex]));
    for (const frameIndex of replay) {
        shaken.apply(scene.camera, frameIndex / kFrameRate);
        const replayed = await renderFrame(device, graph);
        expectEq(sameFrame(replayed, forward.get(frameIndex)!), true, `replayed frame ${frameIndex} equals its first render bit for bit`);
    }
});
