import {
    EnvMap, LightType, MaterialType, Properties, RenderGraph, Scene, createPass, float2, float3, float4, type Device,
    SAMPLE_GENERATOR_SOBOL, SAMPLE_GENERATOR_TINY_UNIFORM,
} from "@web-falcor/falcor";
import { PathTracer } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOut } from "./stylize-helpers.js";

const size = 48;
const count = size * size;

function directScene(device: Device, lambertian = false): Scene {
    const positions = [[-12, 0, -12], [-12, 0, 12], [12, 0, 12], [12, 0, -12]];
    const mesh = {
        vertices: positions.map(([x, y, z]) => ({
            position: new float3(x, y, z), normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
    };
    const lights = Array.from({ length: 32 }, (_, i) => ({
        type: LightType.Point,
        intensity: new float3(...(i === 0 ? [12, 12, 12] : [0.03, 0.03, 0.03]) as [number, number, number]),
        posW: i === 0 ? new float3(1.5, 2, -1) : new float3((i % 8 - 3.5) * 0.8, 2.5, (Math.floor(i / 8) - 1.5) * 1.2),
    }));
    const scene = new Scene(device, [mesh], [{
        ...(lambertian ? { header: { materialType: MaterialType.PBRTDiffuse } } : {}),
        basic: { baseColor: new float4(0.65, 0.65, 0.65, 1), specular: new float4(0, 1, 0, 0) },
    }], lights);
    scene.camera.setPosition(new float3(0, 5, 0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(24);
    scene.camera.setFocalLength(30);
    return scene;
}

function traceGraph(device: Device, scene: Scene, weighted: boolean, stats = false): { graph: RenderGraph; pt: PathTracer } {
    const graph = new RenderGraph(device, weighted ? "A206 power" : "A206 baseline");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRaster", { samplePattern: "Center" }), "V");
    const pt = createPass(device, "PathTracer", {
        maxSurfaceBounces: 3, samplesPerPixel: 16, fixedSeed: 1, useRussianRoulette: false,
        sampleClampDirect: 0, sampleClampIndirect: 0, colorFormat: "RGBA32F",
    }) as PathTracer;
    graph.addPass(pt, "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    if (weighted) {
        graph.addPass(createPass(device, "PathLightSampler", { environmentResolution: 64 }), "Lights");
        graph.addEdge("Lights.distribution", "PT.lightDistribution");
        graph.addEdge("Lights.environmentImportance", "PT.environmentImportance");
    }
    graph.markOutput("PT.color");
    if (stats) graph.markOutput("PT.rayCount");
    graph.setScene(scene);
    return { graph, pt };
}

async function batches(device: Device, scene: Scene, weighted: boolean, reference?: Float32Array, sampleGenerator?: number) {
    const { graph, pt } = traceGraph(device, scene, weighted);
    if (sampleGenerator !== undefined) pt.setProperties(new Properties({ sampleGenerator }));
    const sum = new Float64Array(count);
    const squares = new Float64Array(count);
    let error = 0;
    const runs = 8;
    for (let run = 0; run < runs; run++) {
        const batch = new Float64Array(count);
        for (let frame = 0; frame < 4; frame++) {
            pt.fixedSeed = 101 + run * 4 + frame;
            graph.execute(device.renderContext);
            const rgb = await readOut(device, graph, "PT.color");
            for (let i = 0; i < count; i++) batch[i]! += rgb[4 * i]! / 4;
        }
        for (let i = 0; i < count; i++) {
            const value = batch[i]!;
            sum[i]! += value;
            squares[i]! += value * value;
            if (reference) error += (value - reference[3 * i]!) ** 2;
        }
    }
    const mean = sum.reduce((a, b) => a + b, 0) / (count * runs);
    const variance = squares.reduce((a, b, i) => a + b - sum[i]! ** 2 / runs, 0) / (count * (runs - 1));
    return { samplesPerRun: 64, runs, mean, variance, ...(reference ? { cyclesRmse: Math.sqrt(error / (count * runs)) } : {}) };
}

async function loadCyclesReference(name = "dev"): Promise<Float32Array | undefined> {
    if (!new URLSearchParams(location.search).has("a206Cycles")) return undefined;
    const response = await fetch(`/tests/gpu/assets/a206-cycles-${name}.rgb32f`);
    expectEq(response.ok, true, "Cycles reference fixture available");
    const reference = new Float32Array(await response.arrayBuffer());
    expectEq(reference.length, count * 3, "Cycles reference fixture dimensions");
    return reference;
}

if (new URLSearchParams(location.search).has("a206Baseline")) {
    gpuTest("A206.baselineAgainstCyclesDEV", async ({ device }) => {
        const metrics = await batches(device, directScene(device), false, await loadCyclesReference());
        console.log(`# A206_BASELINE ${JSON.stringify(metrics)}`);
        expectEq(metrics.mean > 0.03, true, "baseline fixture receives light");
    });
}

gpuTest("A206.powerSelectionImprovesDEVConvergence", async ({ device }) => {
    const reference = await loadCyclesReference();
    const scene = directScene(device);
    const before = await batches(device, scene, false, reference);
    const after = await batches(device, scene, true, reference);
    console.log(`# A206_SAMPLING ${JSON.stringify({ before, after, varianceReduction: before.variance / after.variance })}`);
    expectEq(before.mean > 0.03 && after.mean > 0.03, true, "fixture receives light in both modes");
    expectEq(after.variance < before.variance * 0.5, true, "power selection reduces variance on a high-contrast light distribution");
    expectEq(Math.abs(before.mean / after.mean - 1) < 0.15, true, "both samplers target the same energy");
});

gpuTest("A206.clampDirectLimitsAContribution", async ({ device }) => {
    const { graph, pt } = traceGraph(device, directScene(device), true);
    graph.execute(device.renderContext);
    const before = await readOut(device, graph, "PT.color");
    pt.setProperties(new Properties({ sampleClampDirect: 0.1 }));
    graph.execute(device.renderContext);
    const after = await readOut(device, graph, "PT.color");
    const max = (data: Float32Array) => data.reduce((v, x, i) => i % 4 === 3 ? v : Math.max(v, x), 0);
    console.log(`# A206_CLAMP ${JSON.stringify({ before: max(before), after: max(after) })}`);
    expectEq(max(before) > 0.15, true, "fixture contains a contribution above the limit");
    expectEq(max(after) <= 0.101, true, "neutral direct contribution is clamped");
});

function enclosedScene(device: Device): Scene {
    const faces = [
        [[-2, -2, -2], [-2, -2, 2], [2, -2, 2], [2, -2, -2]],
        [[-2, 2, 2], [-2, 2, -2], [2, 2, -2], [2, 2, 2]],
        [[-2, -2, 2], [-2, -2, -2], [-2, 2, -2], [-2, 2, 2]],
        [[2, -2, -2], [2, -2, 2], [2, 2, 2], [2, 2, -2]],
        [[-2, -2, -2], [2, -2, -2], [2, 2, -2], [-2, 2, -2]],
        [[2, -2, 2], [-2, -2, 2], [-2, 2, 2], [2, 2, 2]],
    ];
    const normals = [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]];
    const meshes = faces.map((face, i) => ({
        vertices: face.map(([x, y, z]) => ({
            position: new float3(x, y, z),
            normal: new float3(...normals[i]! as [number, number, number]),
            tangent: new float4(i === 2 || i === 3 ? 0 : 1, 0, i === 2 || i === 3 ? 1 : 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
    }));
    const scene = new Scene(device, meshes, [{
        header: { materialType: MaterialType.PBRTDiffuse },
        basic: { baseColor: new float4(0.55, 0.55, 0.55, 1) },
    }], [{ type: LightType.Point, posW: new float3(0, 1.8, 0), intensity: new float3(3, 3, 3) }]);
    scene.camera.setPosition(new float3(0, 1, 0));
    scene.camera.setTarget(new float3(0, -2, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(24);
    scene.camera.setFocalLength(32);
    return scene;
}

gpuTest("A206.rouletteAndIndirectClamp", async ({ device }) => {
    let reference: Float32Array | undefined;
    if (new URLSearchParams(location.search).has("a206CyclesRoom")) {
        const response = await fetch("/tests/gpu/assets/a206-cycles-room-dev.rgb32f");
        expectEq(response.ok, true, "Cycles room fixture available");
        reference = new Float32Array(await response.arrayBuffer());
        expectEq(reference.length, count * 3, "Cycles room fixture dimensions");
    }
    const { graph, pt } = traceGraph(device, enclosedScene(device), true, true);
    async function measure(properties: Record<string, number | boolean>) {
        pt.setProperties(new Properties({
            maxSurfaceBounces: 12, maxDiffuseBounces: 12, maxSpecularBounces: 12, ...properties,
        }));
        let sum = 0, rays = 0, max = 0, squaredError = 0;
        const frames = 8;
        for (let frame = 0; frame < frames; frame++) {
            pt.fixedSeed = frame + 123;
            graph.execute(device.renderContext);
            const rgb = await readOut(device, graph, "PT.color");
            const bytes = await device.renderContext.readTextureSubresource(graph.getOutput("PT.rayCount")!);
            const counts = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
            for (let i = 0; i < count; i++) {
                const pixel = rgb[4 * i]!;
                sum += pixel;
                max = Math.max(max, pixel);
                rays += counts[i]!;
                if (reference) squaredError += (pixel - reference[3 * i]!) ** 2;
            }
        }
        return {
            mean: sum / (frames * count), max, rays,
            ...(reference ? { cyclesRmse: Math.sqrt(squaredError / (frames * count)) } : {}),
        };
    }
    const before = await measure({ useRussianRoulette: false, sampleClampIndirect: 0 });
    const rr = await measure({ useRussianRoulette: true, rrStartBounce: 3, sampleClampIndirect: 0 });
    const clamped = await measure({ useRussianRoulette: false, sampleClampIndirect: 0.1 });
    console.log(`# A206_RR ${JSON.stringify({ before, rr, clamped, rayReduction: 1 - rr.rays / before.rays })}`);
    expectEq(before.mean > 0.03 && before.rays > 0, true, "valid diffuse room and ray counts");
    expectEq(rr.rays < before.rays * 0.8, true, "roulette reduces the number of rays");
    expectEq(Math.abs(rr.mean / before.mean - 1) < 0.08, true, "unclamped roulette preserves the energy in this fixture");
    expectEq(clamped.mean < before.mean && clamped.max < before.max, true, "indirect clamp suppresses high-energy samples");
});

gpuTest("A206.environmentImportanceIsGraphOwned", async ({ device }) => {
    const scene = directScene(device);
    scene.renderSettings = { useAnalyticLights: false };
    const env = new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.3, 0.3, 0.3, 1]) } as never);
    scene.setEnvMap(env);
    const { graph } = traceGraph(device, scene, true);
    graph.execute(device.renderContext);
    const lit = await readOut(device, graph, "PT.color");
    const mean = (data: Float32Array) => data.reduce((sum, v, i) => sum + (i % 4 === 0 ? v : 0), 0) / count;
    expectEq(mean(lit) > 0.07 && mean(lit) < 0.4, true, "weighted environment integrates a constant sky");
    env.intensity = 0;
    graph.execute(device.renderContext);
    const dark = await readOut(device, graph, "PT.color");
    expectEq(mean(dark), 0, "black scene has no remaining light");
    console.log(`# A206_ENV ${JSON.stringify({ lit: mean(lit), dark: mean(dark) })}`);
});

gpuTest("A206.distributionTracksActiveSceneLights", async ({ device }) => {
    const scene = directScene(device);
    const { graph } = traceGraph(device, scene, true);
    graph.execute(device.renderContext);
    const lit = await readOut(device, graph, "PT.color");
    for (let i = 0; i < scene.getLightCount(); i++) scene.getLight(i).active = false;
    graph.execute(device.renderContext);
    const dark = await readOut(device, graph, "PT.color");
    const energy = (data: Float32Array) => data.reduce((sum, value, i) => sum + (i % 4 === 0 ? value : 0), 0);
    expectEq(energy(lit) > 1, true, "original scene lights contribute");
    expectEq(energy(dark), 0, "inactive light set contributes nothing");
    scene.getLight(1).active = true;
    graph.execute(device.renderContext);
    const relit = await readOut(device, graph, "PT.color");
    expectEq(energy(relit) > 0 && energy(relit) < energy(lit) * 0.1, true, "one live dim lamp is sampled in the packed scene order");
});

if (new URLSearchParams(location.search).has("a206Lambert")) {
    gpuTest("A206.lambertAgainstCyclesDEV", async ({ device }) => {
        const reference = await loadCyclesReference("lambert-dev");
        const scene = directScene(device, true);
        const before = await batches(device, scene, false, reference);
        const after = await batches(device, scene, true, reference);
        console.log(`# A206_LAMBERT ${JSON.stringify({ before, after, varianceReduction: before.variance / after.variance })}`);
        expectEq(before.mean > 0.03 && after.mean > 0.03, true, "Lambert diagnostic receives light");
        if (reference) {
            const referenceMean = reference.reduce((sum, value, i) => sum + (i % 3 === 0 ? value : 0), 0) / count;
            expectEq(Math.abs(after.mean / referenceMean - 1) < 0.03, true, "power-weighted Lambert radiance matches the Cycles mean");
            expectEq(after.cyclesRmse! < before.cyclesRmse!, true, "power-weighted Lambert radiance converges faster against Cycles");
        }
    });
}

if (new URLSearchParams(location.search).has("a219SobolDEV")) {
    gpuTest("A219.Sobol.lambertAgainstCyclesDEV", async ({ device }) => {
        const reference = await loadCyclesReference("lambert-dev");
        if (!reference) throw new Error("A219 Sobol comparison requires the public a206Cycles reference");
        const scene = directScene(device, true);
        const tiny = await batches(device, scene, false, reference, SAMPLE_GENERATOR_TINY_UNIFORM);
        const sobol = await batches(device, scene, false, reference, SAMPLE_GENERATOR_SOBOL);
        scene.destroy();
        const referenceMean = reference.reduce((sum, value, i) => sum + (i % 3 === 0 ? value : 0), 0) / count;
        console.log(`# A219_SOBOL ${JSON.stringify({ tiny, sobol, referenceMean, varianceReduction: tiny.variance / sobol.variance })}`);
        expectEq(Math.abs(sobol.mean / referenceMean - 1) < 0.03, true, "Sobol preserves the Cycles Lambertian mean");
        expectEq(sobol.cyclesRmse! < tiny.cyclesRmse!, true, "Sobol improves convergence on the matched DEV fixture");
    });
}
