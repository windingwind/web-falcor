import { RenderGraph, createPass, runSceneModule, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { buildGraph as buildSampleGraph } from "../../../v2r/examples/d146-sample-project/graph.js";
import { executeAccumulated, runSequence } from "../../../v2r/project/render-run.js";
import { parseSequence } from "../../../v2r/project/render-protocol.mjs";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 32;
const kScene = "/v2r/examples/d146-sample-project/scene/studio_box.scene.js";

/** A path-traced graph with an accumulating output: the shape of a D146 item whose picture converges over frames. */
function buildPathTracedGraph(device: Device, scene: Scene): RenderGraph {
    const g = new RenderGraph(device, "A471PathTraced");
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    g.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 3, samplesPerPixel: 1, colorFormat: "RGBA32F" }), "Trace");
    g.addPass(createPass(device, "AccumulatePass", { precisionMode: "SingleCompensated" }), "Accumulate");
    g.addEdge("V.vbuffer", "Trace.vbuffer");
    g.addEdge("Trace.color", "Accumulate.input");
    g.markOutput("Accumulate.output");
    g.setScene(scene);
    return g;
}

function rms(a: Float32Array, b: Float32Array): number {
    let s = 0, n = 0;
    for (let i = 0; i < a.length; i += 4) {
        for (let c = 0; c < 3; c++) {
            const d = a[i + c]! - b[i + c]!;
            s += d * d;
            n++;
        }
    }
    return Math.sqrt(s / Math.max(1, n));
}

function maxAbs(a: Float32Array, b: Float32Array): number {
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
    return m;
}

async function renderPathTraced(device: Device, accumulate: number): Promise<Float32Array> {
    const scene = await runSceneModule(device, kScene);
    const g = buildPathTracedGraph(device, scene);
    await executeAccumulated(g, device.getRenderContext(), accumulate);
    const out = await readOutput(device, g, "Accumulate.output");
    g.releaseResources(device.getRenderContext());
    return out;
}

gpuTest("A471.accumulationReducesPathTracingNoise", async ({ device }) => {
    const reference = await renderPathTraced(device, 512);
    const one = await renderPathTraced(device, 1);
    const sixteen = await renderPathTraced(device, 16);
    const e1 = rms(one, reference);
    const e16 = rms(sixteen, reference);
    console.log(`# A471_ACCUMULATION ${JSON.stringify({ rms1: e1, rms16: e16, ratio: e16 / e1 })}`);
    if (!(e1 > 1e-4)) throw new Error(`the 1-frame render must be noisy against the 512-frame one (rms ${e1}); the test graph is too quiet`);
    // sqrt(16) = 4 in theory; the reference shares frames 1..16 with the 16-frame render, so allow a wide margin
    if (!(e16 < 0.6 * e1)) throw new Error(`16 accumulated frames must be clearly closer to the converged picture: rms ${e16} vs ${e1}`);
    // the same request twice is the same picture (scoring renders the answer twice as its replay control)
    const again = await renderPathTraced(device, 16);
    if (maxAbs(sixteen, again) !== 0) throw new Error(`accumulate=16 twice must be bit-identical (max diff ${maxAbs(sixteen, again)})`);
});

gpuTest("A471.accumulationLeavesAStatelessGraphUnchanged", async ({ device }) => {
    // The sample graph is raster and keeps no history: executing it 16 times must give the one-frame picture.
    const render = async (count: number): Promise<Float32Array> => {
        const scene = await runSceneModule(device, kScene);
        const g = buildSampleGraph({ device, scene, width: kSize, height: kSize, frameIndex: 0, frameRate: 24 });
        g.markOutput("Grade.dst");
        g.setScene(scene);
        await executeAccumulated(g, device.getRenderContext(), count);
        const out = await readOutput(device, g, "Grade.dst");
        g.releaseResources(device.getRenderContext());
        return out;
    };
    const d = maxAbs(await render(1), await render(16));
    if (d !== 0) throw new Error(`a stateless graph must not change with the accumulation count (max diff ${d})`);
});

gpuTest("A471.sequenceKeepsHistoryAndDeclaredWarmupIsNotReadBack", async ({ device }) => {
    const run = async (warmup: number): Promise<{ frames: number[]; last: Float32Array }> => {
        const scene = await runSceneModule(device, kScene);
        const g = buildPathTracedGraph(device, scene);
        const spec = parseSequence({ first: 2, last: 3, warmup });
        const frames: number[] = [];
        let last = new Float32Array(0);
        await runSequence(g, device.getRenderContext(), spec, 24, 4, async (frameIndex) => {
            frames.push(frameIndex);
            last = await readOutput(device, g, "Accumulate.output");
        });
        g.releaseResources(device.getRenderContext());
        return { frames, last };
    };
    const cold = await run(0);
    const warm = await run(2);
    const warmAgain = await run(2);
    // only the output frames come back, warm-up frames do not
    if (JSON.stringify(cold.frames) !== "[2,3]" || JSON.stringify(warm.frames) !== "[2,3]") {
        throw new Error(`output frames must be 2 and 3 only (cold ${cold.frames}, warm ${warm.frames})`);
    }
    // the graph's history carries over the warm-up: 2 warm-up + 2 output frames accumulate 16 executions, not 8
    const reference = await renderPathTraced(device, 512);
    const eCold = rms(cold.last, reference);
    const eWarm = rms(warm.last, reference);
    console.log(`# A471_SEQUENCE ${JSON.stringify({ rmsCold: eCold, rmsWarm: eWarm })}`);
    if (maxAbs(cold.last, warm.last) === 0) throw new Error("declared warm-up frames must change the accumulated history");
    if (!(eWarm < eCold)) throw new Error(`warm-up must add history: rms ${eWarm} (warm) vs ${eCold} (cold)`);
    if (maxAbs(warm.last, warmAgain.last) !== 0) throw new Error("the same sequence twice must be bit-identical");
});
