import { EnvMap, MaterialType, RenderGraph, Scene, createPass, float2, float3, float4, float16ToFloat32, float32ToFloat16, type Device } from "@web-falcor/falcor";
import { AccumulatePass } from "@web-falcor/render-passes";
import { expectClose, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kAlbedo = 0.7;
const kSize = 8;
const kSamplesPerFrame = 16;
const kFramesPerBatch = 32;
const kBatches = 32;
const kSamplesPerPixel = kSamplesPerFrame * kFramesPerBatch * kBatches;
const kEstimators = [
    { name: "BSDF", maxSurfaceBounces: 1, useNEE: false, useMIS: false },
    { name: "NEE", maxSurfaceBounces: 0, useNEE: true, useMIS: false },
    { name: "MIS", maxSurfaceBounces: 1, useNEE: true, useMIS: true },
] as const;

function makeScene(device: Device, sky: readonly [number, number, number]) {
    const scene = new Scene(device, [{
        materialID: 0,
        vertices: [new float3(-4, -4, 0), new float3(4, -4, 0), new float3(4, 4, 0), new float3(-4, 4, 0)]
            .map(position => ({
                position,
                normal: new float3(0, 0, 1),
                tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(0, 0),
            })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    }], [{
        header: { materialType: MaterialType.PBRTDiffuse },
        basic: { baseColor: new float4(kAlbedo, kAlbedo, kAlbedo, 1) },
    }], []);
    scene.setEnvMap(new EnvMap(device, {
        width: 1, height: 1, data: new Float32Array([...sky, 1]),
    } as never));
    scene.camera.setPosition(new float3(0, 0, 0.8));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function makeGraph(device: Device, scene: Scene, estimator: typeof kEstimators[number]) {
    const { name, ...options } = estimator;
    const graph = new RenderGraph(device, `A227 RGBA32F ${name} furnace`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, "PathTracer", {
        ...options,
        samplesPerPixel: kSamplesPerFrame,
        useRussianRoulette: false,
    }), "Trace");
    const accumulate = createPass(device, "AccumulatePass", {
        enabled: true, precisionMode: "SingleCompensated",
    }) as AccumulatePass;
    graph.addPass(accumulate, "Accumulate");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.addEdge("Trace.color", "Accumulate.input");
    graph.markOutput("Accumulate.output");
    graph.setScene(scene);
    return { graph, accumulate };
}

async function batchMeans(device: Device, scene: Scene, estimator: typeof kEstimators[number]) {
    const { graph, accumulate } = makeGraph(device, scene, estimator);
    const means: number[][] = [];
    for (let batch = 0; batch < kBatches; batch++) {
        accumulate.reset(); // Keep the PathTracer frame seed advancing across batches.
        for (let frame = 0; frame < kFramesPerBatch; frame++) graph.execute(device.renderContext);
        const image = await readOutput(device, graph, "Accumulate.output");
        const sums = [0, 0, 0];
        for (let i = 0; i < image.length; i += 4) {
            for (let channel = 0; channel < 3; channel++) {
                sums[channel] = sums[channel]! + image[i + channel]!;
            }
        }
        means.push(sums.map(sum => sum / (image.length / 4)));
    }
    return means;
}

gpuTest("A227.RGBA32F.preservesUnitEnvironmentMiss", async ({ device }) => {
    const scene = makeScene(device, [1, 1, 1]);
    scene.camera.setTarget(new float3(0, 0, 2));
    const { graph } = makeGraph(device, scene, kEstimators[0]);
    graph.execute(device.renderContext);
    const miss = await readOutput(device, graph, "Accumulate.output");
    for (let i = 0; i < miss.length; i++) {
        if (i % 4 !== 3) expectClose(miss[i]!, 1, 1e-5, `unit white channel ${i % 4}`);
    }
    scene.destroy();
});

function meanAndStandardError(samples: number[]) {
    const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;
    const squaredDeviations = samples.reduce((sum, value) => sum + (value - mean) ** 2, 0);
    return { mean, stderr: Math.sqrt(squaredDeviations / (samples.length * (samples.length - 1))) };
}

for (const [skyName, sky] of [
    ["white", [1, 1, 1]],
    // Powers of two keep the zero-variance BSDF result exact through float32
    // sample accumulation, without a numerical floor in the 3-SE check.
    ["colored", [0.25, 0.5, 0.125]],
] as const) {
    gpuTest(`A227.RGBA32F.furnaceEstimatorsAgreeWithinThreeSigma.${skyName}`, async ({ device }) => {
        const scene = makeScene(device, sky);
        const bsdf = await batchMeans(device, scene, kEstimators[0]);
        const nee = await batchMeans(device, scene, kEstimators[1]);
        const mis = await batchMeans(device, scene, kEstimators[2]);
        scene.destroy();

        // The analytic Lambertian response is albedo times sky radiance.
        // Match the fixture's binary16 material input and float32 sky input.
        const packedAlbedo = float16ToFloat32(float32ToFloat16(kAlbedo));
        for (const [label, batches] of [["BSDF", bsdf], ["NEE", nee], ["MIS", mis]] as const) {
            for (let channel = 0; channel < 3; channel++) {
                const expected = Math.fround(packedAlbedo * Math.fround(sky[channel]!));
                const { mean, stderr } = meanAndStandardError(batches.map(batch => batch[channel]!));
                console.log(`# A227 ${kSamplesPerPixel} spp, sky=${sky}, ${label}, channel=${channel}: mean=${mean}, expected=${expected}, stderr=${stderr}`);
                expectClose(mean, expected, 3 * stderr, `${sky} ${label} analytic channel ${channel}`);
            }
        }

        for (const [label, left, right] of [
            ["NEE vs BSDF", nee, bsdf],
            ["MIS vs BSDF", mis, bsdf],
            ["MIS vs NEE", mis, nee],
        ] as const) {
            for (let channel = 0; channel < 3; channel++) {
                // Pair the same frame interval across estimators so the measured
                // variance of the difference accounts for their covariance.
                const { mean, stderr } = meanAndStandardError(
                    left.map((sample, batch) => sample[channel]! - right[batch]![channel]!),
                );
                console.log(`# A227 ${kSamplesPerPixel} spp, sky=${sky}, ${label}, channel=${channel}: difference=${mean}, stderr=${stderr}`);
                expectClose(mean, 0, 3 * stderr, `${sky} ${label} channel ${channel}`);
            }
        }
    });
}
