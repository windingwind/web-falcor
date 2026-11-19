/** Node queries reuse the actual animated hierarchy, including loop and holds. */
import { Scene, float2, float3, float4, quatf, type Device } from "@web-falcor/falcor";
import type { AnimationChannel, SceneNode } from "../../../packages/falcor/src/Scene/Animation/SceneAnimation.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

/** A two-node hierarchy: root translates in X; child/joint sits one unit up. */
function makeAnimatedScene(device: Device): Scene {
    const nodes: SceneNode[] = [
        { parent: -1, t: new float3(0, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) },
        { parent: 0, t: new float3(0, 1, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) },
    ];
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            interp: "LINEAR",
            times: new Float32Array([0, 1]),
            values: new Float32Array([0, 0, 0, 2, 0, 0]),
        },
    ];
    const mesh = {
        nodeID: 1,
        materialID: 0,
        vertices: [new float3(-0.5, 0, 0), new float3(0.5, 0, 0), new float3(0, 1, 0)].map((position) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2]),
    };
    const scene = new Scene(device, [mesh], [{ basic: { baseColor: new float4(0.8, 0.2, 0.1, 1) } }], [], undefined, [], nodes, channels);
    scene.camera.setPosition(new float3(0.5, 1.5, 5));
    scene.camera.setTarget(new float3(0.5, 1.5, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

gpuTest("AnimationNodePose.hierarchyPreviousAndIsolation", async ({ device }) => {
    const scene = makeAnimatedScene(device);
    expectEq(scene.getAnimationNodeCount(), 2, "source node count");
    expectEq(scene.getAnimationNodePose(1), null, "tracking is explicitly opt-in");
    scene.setAnimationPoseTracking(true);
    expectEq(scene.getAnimationNodePose(1), null, "enabling alone does not invent an evaluated pose");
    scene.animate(0.25);
    const first = scene.getAnimationNodePose(1)!;
    expectEq(first.world.get(0, 3), 0.5, "parent animation reaches child world pose");
    expectEq(first.world.get(1, 3), 1, "child local offset is preserved");
    expectEq(first.previousWorld, null, "first tracked pose has no previous sample");
    scene.animate(0.5);
    const second = scene.getAnimationNodePose(1)!;
    expectEq(second.world.get(0, 3), 1, "current pose");
    expectEq(second.previousWorld!.get(0, 3), 0.5, "previous evaluated pose");
    expectEq(second.animationTime, 0.5, "current requested source time");
    expectEq(second.previousAnimationTime, 0.25, "previous requested source time");

    const graph = buildGraph(device, scene, [], [], ["G.posW"], 64, 64);
    graph.execute(device.renderContext);
    const before = await read(device, graph.getOutput("G.posW")!);
    expectEq(
        before.some((value, index) => index % 4 === 3 && value !== 0),
        true,
        "animated geometry is rendered",
    );
    second.world.set(0, 3, 99);
    second.previousWorld!.set(0, 3, 98);
    expectEq(scene.getAnimationNodePose(1)!.world.get(0, 3), 1, "returned matrices are owned copies");
    graph.execute(device.renderContext);
    const after = await read(device, graph.getOutput("G.posW")!);
    expectEq(bitwiseEqual(before, after), true, "querying/editing copies leaves rendered geometry unchanged");
});

gpuTest("AnimationNodePose.loopHoldPauseAndRelease", async ({ device }) => {
    const scene = makeAnimatedScene(device);
    scene.setAnimationPoseTracking(true);
    scene.animate(1.25);
    expectEq(scene.getAnimationNodePose(1)!.world.get(0, 3), 0.5, "looped pose uses the existing evaluator");
    expectEq(scene.getAnimationNodePose(1)!.animationTime, 1.25, "time metadata records the requested time");
    scene.setAnimationTimeQuantization({ 0: { hold: 0.5 } });
    scene.animate(0.75);
    expectEq(scene.getAnimationNodePose(1)!.world.get(0, 3), 1, "child inherits parent hold sampling");
    scene.setIsAnimated(false);
    scene.animate(0.9);
    expectEq(scene.getAnimationNodePose(1)!.animationTime, 0.75, "disabled animation leaves last evaluated snapshot");
    let rejected = false;
    try {
        scene.getAnimationNodePose(2);
    } catch {
        rejected = true;
    }
    expectEq(rejected, true, "invalid node index is explicit");
    scene.setAnimationPoseTracking(false);
    expectEq(scene.getAnimationNodePose(1), null, "disabling releases pose snapshots");
});
