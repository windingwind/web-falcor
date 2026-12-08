/** Clip filtering is checked on real CPU-skinned geometry, then rasterised. */
import { GltfImporter, float3, type Device } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { read } from "./stylize-helpers.js";

const kFixtureUrl = "/tests/gpu/assets/batch1-synthetic-rig.gltf";

/** World-position centroid of a visible skin, independent of importer metadata. */
async function centroid(device: Device, selection: string | null | undefined): Promise<[number, number]> {
    const scene = await GltfImporter.importFromUrl(device, kFixtureUrl, [], { animationClip: selection });
    scene.camera.setPosition(new float3(0.5, 0.75, 5));
    scene.camera.setTarget(new float3(0.5, 0.75, 0));
    scene.camera.setAspectRatio(1);
    scene.animate(0.5);
    const graph = buildGraph(device, scene, [], [], ["G.posW"], 96, 96);
    graph.execute(device.renderContext);
    const position = await read(device, graph.getOutput("G.posW")!);
    let x = 0,
        y = 0,
        count = 0;
    for (let pixel = 0; pixel < position.length / 4; pixel++) {
        if (position[pixel * 4 + 3] === 0) continue;
        x += position[pixel * 4]!;
        y += position[pixel * 4 + 1]!;
        count++;
    }
    expectEq(count > 100, true, "selected skinned asset is rendered");
    return [x / count, y / count];
}

gpuTest("GltfAnimationSelection.filtersRenderedSkin", async ({ device }) => {
    const bind = await centroid(device, null);
    const defaultPose = await centroid(device, undefined);
    const walk = await centroid(device, "Walk");
    const jump = await centroid(device, "Jump");
    expectEq(Math.abs(defaultPose[0] - walk[0]) < 0.01 && Math.abs(defaultPose[1] - walk[1]) < 0.01, true, "default (omitted animationClip) selects clip 0 (Walk) without Jump overwriting it");
    expectEq(Math.abs(walk[0] - bind[0] - 0.5) < 0.03, true, "Walk applies X translation");
    expectEq(Math.abs(walk[1] - bind[1]) < 0.03, true, "unselected Jump does not leak into Walk");
    expectEq(Math.abs(jump[0] - bind[0]) < 0.03, true, "unselected Walk does not leak into Jump");
    expectEq(Math.abs(jump[1] - bind[1] - 0.5) < 0.03, true, "Jump applies Y translation");
});
