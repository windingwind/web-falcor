/** Two imports keep independent clips, skin bindings and persistent placement. */
import { SceneBuilderBridge, float3, matrixFromTranslation } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { read } from "./stylize-helpers.js";

const kFixtureUrl = "/tests/gpu/assets/batch1-synthetic-rig.gltf";

/** Split the world-position readback by world X, never by an imported ID. */
function centroids(position: Float32Array): [[number, number], [number, number]] {
    const sums = [
        [0, 0, 0],
        [0, 0, 0],
    ];
    for (let pixel = 0; pixel < position.length / 4; pixel++) {
        if (position[pixel * 4 + 3] === 0) continue;
        const x = position[pixel * 4]!;
        const sum = sums[x < 0 ? 0 : 1]!;
        sum[0] = sum[0]! + x;
        sum[1] = sum[1]! + position[pixel * 4 + 1]!;
        sum[2] = sum[2]! + 1;
    }
    expectEq(
        sums.every((sum) => sum[2]! > 40),
        true,
        "both imported skins remain visible",
    );
    return sums.map((sum) => [sum[0]! / sum[2]!, sum[1]! / sum[2]!]) as [[number, number], [number, number]];
}

gpuTest("ImportScenePlacement.independentAnimatedSkins", async ({ device }) => {
    const builder = new SceneBuilderBridge();
    const left = matrixFromTranslation(new float3(-2, 0, 0));
    builder.importScene(kFixtureUrl, { animationClip: "Walk", transform: left });
    left.set(0, 3, 99); // The command owns a snapshot, not the caller's matrix.
    builder.importScene(kFixtureUrl, { animationClip: "Jump", transform: matrixFromTranslation(new float3(2, 0, 0)) });
    const scene = await builder.resolve(device, "");
    scene.camera.setPosition(new float3(0, 1, 10));
    scene.camera.setTarget(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [], [], ["G.posW"], 128, 128);
    scene.animate(0);
    graph.execute(device.renderContext);
    const first = centroids(await read(device, graph.getOutput("G.posW")!));
    scene.animate(0.5);
    graph.execute(device.renderContext);
    const second = centroids(await read(device, graph.getOutput("G.posW")!));
    expectEq(Math.abs(first[0][0] + 2) < 0.05 && Math.abs(first[1][0] - 2) < 0.05, true, "bind poses receive independent placements");
    expectEq(Math.abs(second[0][0] - first[0][0] - 0.5) < 0.05, true, "placed Walk skin moves in X");
    expectEq(Math.abs(second[1][1] - first[1][1] - 0.5) < 0.05, true, "placed Jump skin moves in Y");
    expectEq(Math.abs(second[1][0] - 2) < 0.05, true, "animation does not overwrite the second placement");
});
