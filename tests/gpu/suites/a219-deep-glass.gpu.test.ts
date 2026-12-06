import { EnvMap, MaterialType, RenderGraph, SAMPLE_GENERATOR_SOBOL, SAMPLE_GENERATOR_TINY_UNIFORM, Scene, createPass, float2, float3, float4, type Device } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 16;
const kSlabs = 36;
const kSamplesPerFrame = 16;
const kFrames = 64;

function makeScene(device: Device) {
    // Each slab has two oversized triangular interfaces and an air gap.
    // Rays remain inside the faces, clear of any triangulation seam.
    const meshes = Array.from({ length: 2 * kSlabs }, (_, face) => {
        const exit = face % 2 === 1;
        const z = 1.4 - Math.floor(face / 2) * 0.1 - (exit ? 0.05 : 0);
        const vertices = [new float3(-20, -15, z), new float3(20, -15, z), new float3(0, 25, z)];
        return {
            materialID: 0,
            vertices: vertices.map(position => ({
                position,
                normal: new float3(0, 0, exit ? -1 : 1),
                tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(0, 0),
            })),
            indices: new Uint32Array(exit ? [0, 2, 1] : [0, 1, 2]),
        };
    });
    const scene = new Scene(device, meshes, [{
        header: { materialType: MaterialType.Standard, ior: 1.06, doubleSided: true },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            specular: new float4(0, 0, 0, 0),
            specularTransmission: 1,
            transmission: new float3(1, 1, 1),
        },
    }], []);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(24);
    scene.camera.setFocalLength(60);
    return scene;
}

async function measure(device: Device, scene: Scene, cap: number, legacy: boolean) {
    const graph = new RenderGraph(device, "A219 deep glass");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, "PathTracer", {
        maxSurfaceBounces: cap,
        maxTransmissionBounces: cap,
        maxSpecularBounces: cap,
        samplesPerPixel: kSamplesPerFrame,
        useRussianRoulette: false,
        useNEE: false,
        useMIS: false,
        // Match the Cycles oracle’s FP32 radiance before comparing the two sample streams.
        colorFormat: "RGBA32F",
        sampleGenerator: legacy ? SAMPLE_GENERATOR_TINY_UNIFORM : SAMPLE_GENERATOR_SOBOL,
    }), "Trace");
    graph.addPass(createPass(device, "AccumulatePass", { precisionMode: "SingleCompensated" }), "Accumulate");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.addEdge("Trace.color", "Accumulate.input");
    graph.markOutput("Accumulate.output");
    graph.markOutput("Trace.pathLength");
    graph.setScene(scene);
    for (let frame = 0; frame < kFrames; frame++) graph.execute(device.renderContext);
    const image = await readOutput(device, graph, "Accumulate.output");
    const mean = image.reduce((sum, value, i) => sum + (i % 4 === 0 ? value : 0), 0) / (kSize * kSize);
    const length = await device.renderContext.readTextureSubresource(graph.getOutput("Trace.pathLength")!);
    const pathLengths = new Uint32Array(length.buffer);
    return { mean, longestPath: Math.max(...pathLengths) };
}

gpuTest("A219.Sobol.deepGlassAgainstCyclesDEV", async ({ device }) => {
    const scene = makeScene(device);
    // Cycles 4.4.3 CPU, 1024 spp, matched camera and 36 parallel slabs.
    const comparisons = [];
    for (const [cap, cycles] of [[71, 0.02965927118930267], [72, 0.9704475402832031]] as const) {
        const tiny = await measure(device, scene, cap, true);
        const sobol = await measure(device, scene, cap, false);
        console.log(`# A219_DEEP_GLASS ${JSON.stringify({ cap, cycles, tiny, sobol, spp: kFrames * kSamplesPerFrame })}`);
        comparisons.push({ cap, cycles, tiny, sobol });
    }
    scene.destroy();
    for (const { cap, cycles, tiny, sobol } of comparisons) {
        expectEq(tiny.longestPath, cap, "legacy tracer reaches the deep bounce cap");
        expectEq(sobol.longestPath, cap, "Sobol tracer reaches the deep bounce cap");
        expectClose(tiny.mean, cycles, 0.005, "Tiny Uniform radiance vs Cycles");
        expectClose(sobol.mean, cycles, 0.005, "Sobol radiance vs Cycles");
    }
});
