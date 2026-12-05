import {
    EnvMap, LightType, MaterialType, Properties, RenderGraph, Scene, createPass, float2, float3, float4,
    type Device, type SceneMaterialDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const size = 8;
const diffuse: SceneMaterialDesc = {
    header: { materialType: MaterialType.PBRTDiffuse },
    basic: { baseColor: new float4(0.7, 0.7, 0.7, 1) },
};

function panel(z: number, facing: 1 | -1, materialID: number, radius = 4) {
    return {
        materialID,
        vertices: [
            new float3(-radius, -radius, z), new float3(radius, -radius, z),
            new float3(radius, radius, z), new float3(-radius, radius, z),
        ].map(position => ({
            position, normal: new float3(0, 0, facing), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array(facing === 1 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

function graphFor(device: Device, scene: Scene, tracer: string, properties: Properties) {
    scene.camera.setPosition(new float3(0, 0, 0.8));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A217 terminal lighting");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    const trace = graph.addPass(createPass(device, tracer, properties), "Trace");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.markOutput("Trace.color");
    graph.setScene(scene);
    return { trace, graph };
}

async function average(device: Device, graph: RenderGraph, frames: number) {
    let sum = 0;
    for (let frame = 0; frame < frames; frame++) {
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Trace.color");
        for (let i = 0; i < color.length; i += 4) sum += color[i]!;
    }
    return sum / (frames * size * size);
}

gpuTest("A217.PathTracer.terminalMISMatchesSingleEstimators", async ({ device }) => {
    const emitter: SceneMaterialDesc = {
        header: { materialType: MaterialType.Standard, emissive: true },
        basic: { emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    for (const source of ["environment", "emissive"] as const) {
        const meshes = [panel(0, 1, 0)];
        if (source === "emissive") meshes.push(panel(1.5, -1, 1, 1.25));
        const scene = new Scene(device, meshes, [diffuse, emitter], []);
        if (source === "environment") {
            scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        }
        const { trace, graph } = graphFor(device, scene, "PathTracer", new Properties({
            maxSurfaceBounces: 0, samplesPerPixel: 16, useRussianRoulette: false,
            sampleClampDirect: 0, sampleClampIndirect: 0,
        }));
        async function measure(useNEE: boolean, useMIS: boolean) {
            trace.setProperties(new Properties({ useNEE, useMIS }));
            return average(device, graph, 16);
        }
        const neeOnly = await measure(true, false);
        const bsdfOnly = await measure(false, false);
        const combined = await measure(true, true);
        console.log(`# A217_TERMINAL_MIS source=${source} nee=${neeOnly} bsdf=${bsdfOnly} mis=${combined}`);
        expectEq(neeOnly > 0.15, true, "the receiver is illuminated at total zero");
        expectClose(bsdfOnly / neeOnly, 1, 0.05, "terminal BSDF and light estimators agree");
        expectClose(combined / neeOnly, 1, 0.05, "terminal MIS and light-only estimators agree");
    }
});

gpuTest("A217.MinimalPathTracer.keepsTerminalEmissionAtZeroBounces", async ({ device }) => {
    const emitter: SceneMaterialDesc = {
        header: { materialType: MaterialType.Standard, emissive: true },
        basic: { emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    const scene = new Scene(device, [panel(0, 1, 0), panel(1.5, -1, 1)], [diffuse, emitter], []);
    const { trace, graph } = graphFor(device, scene, "MinimalPathTracer", new Properties({ maxBounces: 0 }));
    const direct = await average(device, graph, 16);
    trace.setProperties(new Properties({ computeDirect: false }));
    const indirect = await average(device, graph, 4);
    expectEq(direct > 0.1, true, "the free primary scatter collects emission at the terminal hit");
    expectClose(indirect, 0, 1e-6, "computeDirect=false suppresses emission reached by the primary scatter");
});

gpuTest("A217.MinimalPathTracer.keepsFirstAnalyticIndirectBounce", async ({ device }) => {
    const scene = new Scene(device, [panel(0, 1, 0), panel(1.5, -1, 0)], [diffuse], [{
        type: LightType.Point, posW: new float3(0, 0, 1), intensity: new float3(3, 3, 3),
    }]);
    const { trace, graph } = graphFor(device, scene, "MinimalPathTracer", new Properties({ maxBounces: 0, computeDirect: false }));
    const indirectAtZero = await average(device, graph, 4);
    trace.setProperties(new Properties({ maxBounces: 1 }));
    const indirectAtOne = await average(device, graph, 48);
    trace.setProperties(new Properties({ maxBounces: 0, computeDirect: true }));
    const direct = await average(device, graph, 4);
    console.log(`# A217_MINIMAL_INDIRECT zero=${indirectAtZero} one=${indirectAtOne} direct=${direct}`);
    expectClose(indirectAtZero, 0, 1e-6, "computeDirect=false excludes the primary contribution");
    expectEq(direct > 0.1, true, "the primary surface receives direct analytic light");
    expectEq(indirectAtOne > 0.02, true, "the first diffuse hit receives indirect analytic light");
});
