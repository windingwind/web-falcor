import { RenderGraph, SAMPLE_GENERATOR_SOBOL, SAMPLE_GENERATOR_TINY_UNIFORM, createPass, initScripting, runSceneScript, type Device, type Scene } from "@web-falcor/falcor";
import { AccumulatePass, PathTracer } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSamplesPerFrame = 16;
const kFrames = [4, 16, 64, 256];
const kLowReplicates = 8;
const kMaxSignedMean = 1e-3;
const kMaxBlockRms = 2e-3;
const kMaxRmseFraction = 0.25; // Twice the root-N ratio for 64 -> 4096 spp.

function makeGraph(device: Device, scene: Scene, width: number, height: number, legacy: boolean) {
    const graph = new RenderGraph(device, "A219 attribution");
    const tracer = createPass(device, "PathTracer", {
        samplesPerPixel: kSamplesPerFrame,
        fixedSeed: 0,
        sampleGenerator: legacy ? SAMPLE_GENERATOR_TINY_UNIFORM : SAMPLE_GENERATOR_SOBOL,
    }) as PathTracer;
    const accumulate = createPass(device, "AccumulatePass", { enabled: true, precisionMode: "SingleCompensated" }) as AccumulatePass;
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center", sampleCount: 16, useAlphaTest: true }), "V");
    graph.addPass(tracer, "Trace");
    graph.addPass(accumulate, "Acc");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.addEdge("Trace.color", "Acc.input");
    graph.markOutput("Acc.output");
    graph.onResize(width, height);
    graph.setScene(scene);
    return { graph, tracer, accumulate };
}

function compare(a: Float32Array, b: Float32Array, width: number, height: number) {
    const blockSize = 8;
    const blocksAcross = Math.ceil(width / blockSize);
    const blocks = new Float64Array(blocksAcross * Math.ceil(height / blockSize));
    const sizes = new Uint32Array(blocks.length);
    let sum = 0, squares = 0, mae = 0;
    for (let pixel = 0; pixel < width * height; pixel++) {
        const x = pixel % width, y = Math.floor(pixel / width);
        const block = Math.floor(y / blockSize) * blocksAcross + Math.floor(x / blockSize);
        for (let channel = 0; channel < 3; channel++) {
            const index = pixel * 4 + channel;
            const delta = a[index]! - b[index]!;
            sum += delta;
            squares += delta * delta;
            mae += Math.abs(delta);
            blocks[block]! += delta;
            sizes[block]!++;
        }
    }
    const n = width * height * 3;
    const blockMeans = blocks.map((value, i) => value / sizes[i]!);
    return {
        signedMean: sum / n,
        mae: mae / n,
        rmse: Math.sqrt(squares / n),
        blockRms: Math.sqrt(blockMeans.reduce((acc, value) => acc + value * value, 0) / blocks.length),
        maxAbsBlockMean: Math.max(...blockMeans.map(Math.abs)),
    };
}

function variance(frames: Float32Array[]) {
    let v = 0;
    for (let i = 0; i < frames[0]!.length; i++) {
        if (i % 4 === 3) continue;
        const mean = frames.reduce((sum, frame) => sum + frame[i]!, 0) / frames.length;
        v += frames.reduce((sum, frame) => sum + (frame[i]! - mean) ** 2, 0) / (frames.length - 1);
    }
    return v / (frames[0]!.length * 0.75);
}

for (const fixture of [
    { name: "Cornell", media: "test_scenes", file: "cornell_box.pyscene", width: 64, height: 64 },
    { name: "Arcade", media: "Arcade", file: "Arcade.pyscene", width: 96, height: 54 },
]) {
    gpuTest(`A219.Sobol.convergesOn${fixture.name}`, async ({ device }) => {
        await initScripting("/node_modules/pyodide");
        const base = `/Falcor/media/${fixture.media}`;
        const sceneFile = await fetch(`${base}/${fixture.file}`);
        if (!sceneFile.ok) throw new Error(`public scene fixture unavailable ${sceneFile.status}`);
        const scene = await runSceneScript(device, await sceneFile.text(), base);
        scene.camera.setAspectRatio(fixture.width / fixture.height);
        const tiny = makeGraph(device, scene, fixture.width, fixture.height, true);
        const sobol = makeGraph(device, scene, fixture.width, fixture.height, false);
        const ctx = device.renderContext;
        async function render(arm: ReturnType<typeof makeGraph>, first: number, milestones: number[]) {
            arm.accumulate.reset();
            const images: Float32Array[] = [];
            for (let frame = 0; frame < milestones[milestones.length - 1]!; frame++) {
                arm.tracer.fixedSeed = first + frame;
                arm.graph.execute(ctx);
                if (milestones.includes(frame + 1)) images.push(await readOutput(device, arm.graph, "Acc.output"));
            }
            return images;
        }

        const tinyRuns: Float32Array[] = [], sobolRuns: Float32Array[] = [];
        for (let replicate = 0; replicate < kLowReplicates; replicate++) {
            const offset = replicate * 32;
            tinyRuns.push((await render(tiny, offset, [1]))[0]!);
            sobolRuns.push((await render(sobol, offset, [1]))[0]!);
        }
        const tinyVariance = variance(tinyRuns);
        const sobolVariance = variance(sobolRuns);
        console.log(`# A219_CONVERGENCE_VARIANCE ${JSON.stringify({ scene: fixture.name, spp: kSamplesPerFrame, offsets: kLowReplicates, tiny: tinyVariance, sobol: sobolVariance })}`);

        const reference = (await render(tiny, 1048576, [256]))[0]!;
        console.log(`# A219_ATTRIBUTION_REFERENCE ${fixture.name} 4096 spp independent Tiny Uniform`);
        const tinySeries = await render(tiny, 0, kFrames);
        const sobolSeries = await render(sobol, 0, kFrames);
        const cmp = (a: Float32Array, b: Float32Array) => compare(a, b, fixture.width, fixture.height);
        const comparisons = kFrames.map((frames, i) => ({
            scene: fixture.name, spp: frames * kSamplesPerFrame,
            tinyVsRef: cmp(tinySeries[i]!, reference),
            sobolVsRef: cmp(sobolSeries[i]!, reference),
            sobolVsTiny: cmp(sobolSeries[i]!, tinySeries[i]!),
        }));
        for (const result of comparisons) console.log(`# A219_CONVERGENCE ${JSON.stringify(result)}`);
        scene.destroy();

        const first = comparisons[0]!;
        const last = comparisons[comparisons.length - 1]!;
        expectEq(sobolVariance <= tinyVariance, true, "Sobol does not increase low-spp batch variance");
        expectEq(last.sobolVsRef.rmse <= last.tinyVsRef.rmse, true, "Sobol RMSE is within the independent legacy reference floor");
        expectEq(Math.abs(last.sobolVsTiny.signedMean) < kMaxSignedMean, true, "high-spp radiance agreement");
        expectEq(last.sobolVsTiny.blockRms < kMaxBlockRms, true, "high-spp spatial residual");
        expectEq(last.sobolVsTiny.rmse < kMaxRmseFraction * first.sobolVsTiny.rmse, true, "error decreases with the sample budget");
    });
}
