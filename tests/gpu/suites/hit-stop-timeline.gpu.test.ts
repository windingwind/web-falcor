/** Hit-stop holds actual animated geometry; the first resumed frame moves again. */
import { HitStopTimeline, Scene, float2, float3, float4, quatf, type Device } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

/** One opaque joint-driven panel with a linear translation clip. */
export function makeHitStopScene(device: Device): Scene {
    const mesh = {
        nodeID: 0,
        materialID: 0,
        vertices: [new float3(-0.5, 0, 0), new float3(0.5, 0, 0), new float3(0, 1.5, 0)].map((position) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2]),
    };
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
                times: new Float32Array([0, 1]),
                values: new Float32Array([0, 0, 0, 2, 0, 0]),
            },
        ],
    );
    scene.camera.setPosition(new float3(0.5, 0.75, 5));
    scene.camera.setTarget(new float3(0.5, 0.75, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

gpuTest("HitStopTimeline.holdsRenderedPoseAndResumes", async ({ device }) => {
    const scene = makeHitStopScene(device);
    const timeline = new HitStopTimeline({ frameRate: 30, frameCount: 30, events: [{ frame: 6, holdFrames: 3 }] });
    const graph = buildGraph(device, scene, [], [], ["G.posW"], 64, 64);
    let held: Float32Array | null = null;
    for (const index of [6, 7, 8, 9, 10]) {
        scene.animate(timeline.sample(index).sourceTime);
        graph.execute(device.renderContext);
        const pixels = await read(device, graph.getOutput("G.posW")!);
        expectEq(
            pixels.some((value, offset) => offset % 4 === 3 && value !== 0),
            true,
            "animated geometry is visible",
        );
        if (!held) held = pixels;
        else expectEq(bitwiseEqual(pixels, held), index < 10, "actual held pose stays fixed then resumes");
    }
});
