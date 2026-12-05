import {
    Buffer, LightType, Properties, RenderGraph, ResourceBindFlags, SAMPLE_GENERATOR_TINY_UNIFORM,
    createPass, float3, initScripting, runSceneScript, type AnalyticLight, type Device, type Scene,
} from "@web-falcor/falcor";
import { AccumulatePass, PathLightSamplerMode, PathTracer, packPathLightDistribution } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { GPUUnitTestContext } from "../harness/unit-test-context.js";
import { readOutput } from "./gltf-finite-read.js";

gpuTest("A219.LightTree.forwardAndReversePMFAgree", async ({ device }) => {
    const lights: AnalyticLight[] = [
        { type: LightType.Point, posW: new float3(0, 2, 0), intensity: new float3(4, 4, 4) },
        { type: LightType.Point, posW: new float3(15, 5, 0), intensity: new float3(2, 2, 2) },
        { type: LightType.Point, posW: new float3(14, -2, 0), intensity: new float3(3, 3, 3) },
        { type: LightType.Directional, intensity: new float3(1, 1, 1) },
    ];
    const samples = 4096;
    const ctx = new GPUUnitTestContext(device);
    ctx.createProgram("WebFalcor/PathLightTreeTest.cs.slang");
    ctx.allocateStructuredBuffer("gResults", 3 * samples);
    for (const mode of [PathLightSamplerMode.Tree, PathLightSamplerMode.Power, PathLightSamplerMode.Uniform]) {
        const packed = packPathLightDistribution(lights.length, [4, 2, 3, 1], 0, 0, mode, lights);
        const distribution = new Buffer(device, { size: packed.byteLength, bindFlags: ResourceBindFlags.ShaderResource });
        distribution.setBlob(packed);
        ctx.vars()["gPathLightDistribution"] = distribution;
        ctx.runProgram(samples, 3, 1);
        const result = await ctx.readBuffer("gResults", Float32Array);
        for (let receiver = 0; receiver < 3; receiver++) {
            const counts = [0, 0, 0, 0];
            const probabilities = [0, 0, 0, 0];
            for (let sample = 0; sample < samples; sample++) {
                const offset = 4 * (receiver * samples + sample);
                const [index, forward, reverse, valid] = result.subarray(offset, offset + 4);
                expectEq(valid, 1, "selected emitter");
                expectEq(forward, reverse, "PMF round-trip");
                counts[index!]!++;
                probabilities[index!] = reverse!;
            }
            expectEq(Math.abs(probabilities.reduce((a, b) => a + b) - 1) < 1e-6, true, "PMF sums to one");
            for (const [index, hits] of counts.entries()) {
                expectEq(Math.abs(hits - samples * probabilities[index]!) <= 2, true, "CDF frequency matches PMF");
            }
            if (mode === PathLightSamplerMode.Tree && receiver < 2) {
                expectEq(counts[receiver === 0 ? 0 : 2]! > samples / 2, true, "Tree favours the nearby eligible emitter");
            }
        }
        distribution.destroy();
    }
});

const kSide = 4;
const kSppPerFrame = 16;
const kBatches = 32;
const kFramesPerBatch = 16;

// Central probability of a t(31) score. With t = sqrt(31) * tan(theta),
// the density integrates as cos(theta)^30. Reduce the even powers recursively.
function studentToNormal(t: number): number {
    if (!Number.isFinite(t) || t === 0) return t;
    const theta = Math.atan(Math.abs(t) / Math.sqrt(kBatches - 1));
    const sine = Math.sin(theta);
    const cosine = Math.cos(theta);
    let numerator = theta;
    let denominator = Math.PI / 2;
    for (let power = 2; power <= kBatches - 2; power += 2) {
        numerator = (sine * cosine ** (power - 1) + (power - 1) * numerator) / power;
        denominator *= (power - 1) / power;
    }
    const centralMass = numerator / denominator;
    // Invert the normal central probability with the integrated Gaussian series.
    let lower = 0;
    let upper = 8;
    for (let iteration = 0; iteration < 44; iteration++) {
        const z = (lower + upper) / 2;
        let term = z;
        let sum = term;
        for (let n = 3; n < 257; n += 2) {
            term *= z * z / n;
            sum += term;
        }
        const normalMass = Math.sqrt(2 / Math.PI) * Math.exp(-z * z / 2) * sum;
        if (normalMass < centralMass) lower = z;
        else upper = z;
    }
    return Math.sign(t) * (lower + upper) / 2;
}

function makeGraph(device: Device, scene: Scene, mode: "Tree" | "Power", direct: boolean) {
    const graph = new RenderGraph(device, `A219 light ${mode}`);
    const tracer = createPass(device, "PathTracer", {
        sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM,
        samplesPerPixel: kSppPerFrame, fixedSeed: 0,
        useRussianRoulette: false, sampleClampDirect: 0, sampleClampIndirect: 0,
        ...(direct ? { maxSurfaceBounces: 0, useMIS: false } : {}),
    }) as PathTracer;
    const sampler = createPass(device, "PathLightSampler", { mode, environmentResolution: 16 });
    const accumulation = createPass(device, "AccumulatePass", { precisionMode: "SingleCompensated" }) as AccumulatePass;
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(sampler, "Lights");
    graph.addPass(tracer, "Trace");
    graph.addPass(accumulation, "Accum");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.addEdge("Lights.distribution", "Trace.lightDistribution");
    graph.addEdge("Lights.environmentImportance", "Trace.environmentImportance");
    graph.addEdge("Trace.color", "Accum.input");
    graph.markOutput("Accum.output");
    graph.onResize(kSide, kSide);
    graph.setScene(scene);
    return { graph, sampler, tracer, accumulation };
}

async function renderBatch(device: Device, arm: ReturnType<typeof makeGraph>, first: number, frames: number) {
    arm.accumulation.reset();
    for (let i = 0; i < frames; i++) {
        arm.tracer.fixedSeed = first + i;
        arm.graph.execute(device.renderContext);
    }
    return readOutput(device, arm.graph, "Accum.output");
}

gpuTest("A219.LightTree.convergedCornellAndLiveMode", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const base = "/Falcor/media/test_scenes";
    const source = await fetch(`${base}/cornell_box.pyscene`);
    if (!source.ok) throw new Error("public Cornell fixture unavailable");
    const scene = await runSceneScript(device, await source.text(), base);
    scene.camera.setAspectRatio(1);
    const arm = makeGraph(device, scene, "Power", false);
    const power = await renderBatch(device, arm, 0, 256);
    arm.sampler.setProperties(new Properties({ mode: "Tree" }));
    // No explicit accumulator reset. The first Tree frame resets through the color edge.
    arm.tracer.fixedSeed = 256;
    arm.graph.execute(device.renderContext);
    const first = await readOutput(device, arm.graph, "Accum.output");
    const replay = await renderBatch(device, arm, 256, 1);
    for (const [i, value] of first.entries()) expectEq(value, replay[i], "live mode resets accumulation");
    const tree = await renderBatch(device, arm, 0, 256);
    for (const [i, value] of tree.entries()) expectEq(value, power[i], "Cornell mesh-emitter control at 4096 spp");
    scene.destroy();
});

gpuTest("A219.LightTree.manyLightRadiance", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const source = [
        "m = StandardMaterial('Receiver')",
        "m.baseColor = float4(0.7, 0.7, 0.7, 1)",
        "m.roughness = 1",
        "sceneBuilder.addMeshInstance(sceneBuilder.addNode('Receiver', Transform()), sceneBuilder.addTriangleMesh(TriangleMesh.createQuad(float2(24, 24)), m))",
        "for i in range(32):",
        "    light = PointLight('Lamp' + str(i))",
        "    light.position = float3(i % 8 - 3.5, 0.5 + (i // 8) * 2, (i // 8) * 4 - 1)",
        "    light.intensity = float3(2, 2, 2)",
        "    sceneBuilder.addLight(light)",
        "camera = Camera()",
        "camera.position = float3(0, 3, 2.5)",
        "camera.target = float3(0, 0, 0)",
        "camera.up = float3(0, 1, 0)",
        "sceneBuilder.addCamera(camera)",
    ].join("\n");
    const scene = await runSceneScript(device, source, "");
    scene.camera.setAspectRatio(1);
    const power = makeGraph(device, scene, "Power", true);
    const tree = makeGraph(device, scene, "Tree", true);
    const differences: Float32Array[] = [];
    let powerMse = 0;
    let treeMse = 0;
    const reference = await renderBatch(device, power, 1 << 20, 1024);
    for (let batch = 0; batch < kBatches; batch++) {
        const seed = batch * kFramesPerBatch;
        const a = await renderBatch(device, power, seed, kFramesPerBatch);
        const b = await renderBatch(device, tree, seed, kFramesPerBatch);
        const lum = (image: Float32Array, pixel: number) => 0.2126 * image[pixel * 4]! +
            0.7152 * image[pixel * 4 + 1]! + 0.0722 * image[pixel * 4 + 2]!;
        differences.push(Float32Array.from({ length: kSide * kSide }, (_, i) => lum(b, i) - lum(a, i)));
        for (let i = 0; i < kSide * kSide; i++) {
            const target = lum(reference, i);
            powerMse += (lum(a, i) - target) ** 2;
            treeMse += (lum(b, i) - target) ** 2;
        }
    }

    const scores: number[] = [];
    for (let i = 0; i < kSide * kSide; i++) {
        const mean = differences.reduce((sum, batch) => sum + batch[i]!, 0) / kBatches;
        const variance = differences.reduce((sum, batch) => sum + (batch[i]! - mean) ** 2, 0) / (kBatches - 1);
        const se = Math.sqrt(variance / kBatches);
        expectEq(reference[i * 4]! > 0, true, "receiver is illuminated");
        scores.push(se > 0 ? mean / se : mean === 0 ? 0 : Number.POSITIVE_INFINITY);
    }
    const zScores = scores.map(studentToNormal);
    const chiSquare = zScores.reduce((sum, z) => sum + z * z, 0);
    const maxT = Math.max(...scores.map(Math.abs));
    // Pre-registered chi-square(16) upper tail at alpha=0.001 after the
    // t(31)-to-normal probability transform, plus a two-sided 4-SE cap on t.
    // The t(31) cap has family rate about 0.58% under independent pixels.
    // The combined false-failure rate is at most 0.001 + 16 * 0.0003653
    // = 0.006845 (about 0.7%) under independent Gaussian batch means.
    const chiSquareLimit = 39.252354790768464;
    console.log(`# A219 Tree vs Power many-light ${kBatches * kSppPerFrame * kFramesPerBatch} spp, chi-square=${chiSquare}, maximum abs t=${maxT}, t=[${scores.join(",")}], z=[${zScores.join(",")}]`);
    const count = kBatches * kSide * kSide;
    console.log(`# A219 Tree vs Power equal spp MSE vs independent 16384-spp Power: tree=${treeMse / count} power=${powerMse / count}`);
    expectEq(chiSquare <= chiSquareLimit, true, `chi-square ${chiSquare} <= ${chiSquareLimit} (16 df, alpha=0.001)`);
    expectEq(maxT <= 4, true, `maximum absolute pixel t ${maxT} within 4 SE`);
    scene.destroy();
});
