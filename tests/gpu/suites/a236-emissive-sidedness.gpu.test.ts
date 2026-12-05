import { RenderGraph, Scene, createPass, float2, float3, float4, type Device } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const vertex = (x: number, y: number, z: number, normalZ = 1) => ({
    position: new float3(x, y, z),
    normal: new float3(0, 0, normalZ),
    tangent: new float4(1, 0, 0, 1),
    texCrd: new float2(0, 0),
});

function makeScene(device: Device, twoSided: boolean, emitterFacesReceiver: boolean, blocked: boolean): Scene {
    const receiver = {
        vertices: [vertex(-2, -2, 0), vertex(2, -2, 0), vertex(2, 2, 0), vertex(-2, 2, 0)],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
    };
    const n = emitterFacesReceiver ? -1 : 1;
    const emitter = {
        vertices: [vertex(1.35, -0.3, 1.5, n), vertex(1.9, -0.3, 1.5, n), vertex(1.6, 0.3, 1.5, n)],
        indices: new Uint32Array(emitterFacesReceiver ? [0, 2, 1] : [0, 1, 2]),
        materialID: 1,
    };
    // Opaque quad midway to the off-axis light, clear of the center camera ray.
    const blocker = {
        vertices: [vertex(0.42, -0.55, 0.75), vertex(1.25, -0.55, 0.75), vertex(1.25, 0.55, 0.75), vertex(0.42, 0.55, 0.75)],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 2,
    };
    const scene = new Scene(device, blocked ? [receiver, emitter, blocker] : [receiver, emitter], [
        { basic: { baseColor: new float4(0.7, 0.7, 0.7, 1), specular: new float4(0, 1, 0, 0) } },
        { header: { emissive: true, twoSidedEmission: twoSided }, basic: { emissive: new float3(4, 4, 4), emissiveFactor: 1 } },
        { header: { doubleSided: true }, basic: { baseColor: new float4(0, 0, 0, 1) } },
    ]);
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    expectEq(scene.getEmissiveTriangles().length, 1, "single emissive triangle");
    return scene;
}

async function directLight(device: Device, scene: Scene, uniform: boolean): Promise<number> {
    const graph = new RenderGraph(device, "A236 emissive sidedness");
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, "PathTracer", {
        samplesPerPixel: 16, fixedSeed: 42, maxSurfaceBounces: 0,
        useRussianRoulette: false, useMIS: false, emissiveSampler: "LightBVH",
        lightBVHOptions: { useUniformTriangleSampling: uniform },
    }), "Trace");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.markOutput("Trace.color");
    graph.onResize(1, 1);
    graph.setScene(scene);
    const ctx = device.renderContext;
    try {
        graph.execute(ctx);
        return (await readOutput(device, graph, "Trace.color"))[0]!;
    } finally {
        graph.releaseResources(ctx);
    }
}

gpuTest("A236.EmissiveSidedness.weightedAndUniformLeavesAgree", async ({ device }) => {
    const cases = [
        { twoSided: true, front: false, blocked: false, lit: true },
        { twoSided: false, front: false, blocked: false, lit: false },
        { twoSided: false, front: true, blocked: false, lit: true },
        { twoSided: true, front: false, blocked: true, lit: false },
    ];
    for (const { twoSided, front, blocked, lit } of cases) {
        const scene = makeScene(device, twoSided, front, blocked);
        try {
            const uniform = await directLight(device, scene, true);
            const weighted = await directLight(device, scene, false);
            const label = `twoSided=${twoSided}, front=${front}, blocked=${blocked}`;
            console.log(`# A236 ${label} uniform=${uniform} weighted=${weighted}`);
            expectEq(uniform > 1e-4, lit, `uniform sampler control ${label}`);
            expectClose(weighted, uniform, 1e-6, `matched single-triangle estimators ${label}`);
        } finally {
            scene.destroy();
        }
    }
});
