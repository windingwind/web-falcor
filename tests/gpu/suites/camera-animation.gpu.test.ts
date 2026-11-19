/** Authored pose/FOV must render exactly like the corresponding manual camera. */
import { CameraAnimation, ScalarCurve, Vector3Curve, float3, fovYToFocalLength } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read } from "./stylize-helpers.js";

gpuTest("CameraAnimation.gbufferMatchesManualTracks", async ({ device }) => {
    const scene = makeScene(device);
    const camera = scene.camera;
    camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity", "G.mvec"], 64, 64);
    const animation = new CameraAnimation({
        position: new Vector3Curve([
            { time: 0, value: new float3(3, 2, 4) },
            { time: 1, value: new float3(4, 2, 4) },
        ]),
        target: new Vector3Curve([{ time: 0, value: new float3(0, 0.5, 0) }]),
        up: new Vector3Curve([{ time: 0, value: new float3(0, 1, 0) }]),
        verticalFovRadians: new ScalarCurve([
            { time: 0, value: 0.6 },
            { time: 1, value: 1 },
        ]),
    });
    const reference: Float32Array[][] = [];
    for (const time of [0, 0.25, 0.5, 0.75]) {
        camera.setPosition(new float3(3 + time, 2, 4));
        camera.setTarget(new float3(0, 0.5, 0));
        camera.setUpVector(new float3(0, 1, 0));
        camera.setFocalLength(fovYToFocalLength(0.6 + (1 - 0.6) * time, camera.getFrameHeight()));
        if (time === 0) camera.resetHistory();
        graph.execute(device.renderContext);
        reference.push([await read(device, graph.getOutput("G.diffuseOpacity")!), await read(device, graph.getOutput("G.mvec")!)]);
    }
    let frameIndex = 0;
    for (const time of [0, 0.25, 0.5, 0.75]) {
        animation.apply(camera, time);
        if (time === 0) camera.resetHistory();
        graph.execute(device.renderContext);
        const color = await read(device, graph.getOutput("G.diffuseOpacity")!);
        const motion = await read(device, graph.getOutput("G.mvec")!);
        expectEq(bitwiseEqual(color, reference[frameIndex]![0]!), true, "pose/FOV rendering equals manual control");
        expectEq(bitwiseEqual(motion, reference[frameIndex]![1]!), true, "previous projection and motion vectors are preserved");
        frameIndex++;
    }
    expectEq(
        reference[3]![1]!.some((value) => value !== 0),
        true,
        "moving camera creates nonzero motion",
    );
});
