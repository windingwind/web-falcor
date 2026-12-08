/**
 * The V2R item renderer's light animation modes (v2r/frame-controls.ts) on the GPU. LoadPose keeps imported light
 * animation at t = 0, as stack/2 items were rendered; ExplicitTime plays node and KHR_animation_pointer light tracks at
 * the frame time, including a render that repeats the previous time after the load-time lighting was restored.
 */
import { GltfImporter, RenderGraph, createPass, float3, type Device, type Scene } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";
import {
    axisAngleQuaternion,
    buildLightAnimationGltf,
    multiplyQuaternions,
    type FixtureChannel,
} from "../../../packages/falcor/tests/fixtures/light-animation-gltf.js";
import { LightAnimationMode, applyAnimationPolicy, attachLightAnimationNode, poseScene, restoreLighting, snapshotLighting } from "../../../v2r/frame-controls.js";

const kSize = 64;
const kLightHeight = 2;
const kTilt = Math.PI / 6;
// glTF spot lights aim down local -Z; a -90 degree turn about X aims them straight down (-Y).
const kAimDown = axisAngleQuaternion([1, 0, 0], -Math.PI / 2);
const kAimTilted = multiplyQuaternions(axisAngleQuaternion([0, 0, 1], kTilt), kAimDown);
// Same tracks as gltf-animated-lights.gpu.test.ts: a 30 degree sweep at t = 1 and an intensity ramp 2 -> 8 over 1 s.
const kChannels: FixtureChannel[] = [
    { node: 0, path: "rotation", times: [0, 1, 2], values: [...kAimDown, ...kAimTilted, ...kAimDown] },
    { pointer: "/extensions/KHR_lights_punctual/lights/0/intensity", times: [0, 1], values: [2, 8] },
];
const kLoadIntensity = 2;
// Intensity at t = 0.25 on the linear 2 -> 8 ramp.
const kQuarterIntensity = 3.5;

/** Imports the fixture the way the V2R driver loads a scene: policy first, then the lighting snapshot. */
async function loadScene(device: Device, mode: LightAnimationMode): Promise<Scene> {
    const scene = await GltfImporter.importFromBytes(
        device,
        buildLightAnimationGltf({
            lights: [{ type: "spot", color: [1, 1, 1], intensity: kLoadIntensity, spot: { innerConeAngle: 0.2, outerConeAngle: 0.3 } }],
            nodes: [{ light: 0, translation: [0, kLightHeight, 0], rotation: kAimDown }],
            channels: kChannels,
            floorHalfSize: 4,
        }),
    );
    scene.camera.setPosition(new float3(0, 6, 6));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    applyAnimationPolicy(scene, mode);
    snapshotLighting(scene);
    return scene;
}

/** An independent still as V2R.run() renders it: restore the load-time lighting, pose at `time`, build, attach LightAnimation node, execute. */
async function renderStill(device: Device, scene: Scene, time: number): Promise<Float32Array> {
    restoreLighting(scene);
    poseScene(scene, time, true);
    const graph = new RenderGraph(device, "V2RLightAnimation");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: false, envBackground: false }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("G.viewW", "L.viewW");
    attachLightAnimationNode(graph, scene, time);
    graph.markOutput("L.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("L.color")!);
}

gpuTest("V2RLightAnimation.loadPoseKeepsLightsAtLoadTime", async ({ device }) => {
    const scene = await loadScene(device, LightAnimationMode.LoadPose);
    const start = await renderStill(device, scene, 0);
    const later = await renderStill(device, scene, 1);
    const light = scene.getLight(0);
    expectEq(light.intensity.x, kLoadIntensity, "intensity stays at its load-time value");
    expectEq(Math.abs(light.dirW!.y + 1) < 1e-6, true, "the spot keeps aiming straight down");
    expectEq(bitwiseEqual(start, later), true, "renders at t = 0 and t = 1 are identical");
});

gpuTest("V2RLightAnimation.explicitTimeFollowsTracks", async ({ device }) => {
    const scene = await loadScene(device, LightAnimationMode.ExplicitTime);
    const start = await renderStill(device, scene, 0);
    const swept = await renderStill(device, scene, 1);
    const light = scene.getLight(0);
    expectEq(Math.abs(light.dirW!.x - Math.sin(kTilt)) < 1e-5, true, "the spot follows its node rotation at t = 1");
    expectEq(bitwiseEqual(start, swept), false, "the swept beam changes the render");
    await renderStill(device, scene, 0.25);
    expectEq(Math.abs(scene.getLight(0).intensity.x - kQuarterIntensity) < 1e-5, true, "intensity follows its pointer track at t = 0.25");
});

gpuTest("V2RLightAnimation.repeatedTimeAfterRestoreKeepsAnimatedValues", async ({ device }) => {
    const scene = await loadScene(device, LightAnimationMode.ExplicitTime);
    const first = await renderStill(device, scene, 0.25);
    // The same time again: Scene.animate would skip it and leave the restored load-time intensity in place.
    const repeated = await renderStill(device, scene, 0.25);
    expectEq(Math.abs(scene.getLight(0).intensity.x - kQuarterIntensity) < 1e-5, true, "intensity is re-sampled, not restored");
    expectEq(bitwiseEqual(first, repeated), true, "repeating a time reproduces the frame bit for bit");
    const cold = await renderStill(device, await loadScene(device, LightAnimationMode.ExplicitTime), 0.25);
    expectEq(bitwiseEqual(first, cold), true, "a freshly loaded scene posed at the same time matches");
});
