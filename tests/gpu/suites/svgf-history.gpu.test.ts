/**
 * SVGF shot independence (A337): the temporal history (reprojected illumination, moments, history length, previous-frame buffers) is dropped by
 * resetHistory(), so frame B after shot A plus a reset is bit-identical to frame B on a fresh graph. Without the reset, history from shot A
 * changes frame B (the test is not vacuous). Synthetic inputs, no scene (the tracker keys on resolution and resetHistory()).
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device, type Texture } from "@web-falcor/falcor";
import type { SVGFPass } from "@web-falcor/render-passes";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { log, read } from "./stylize-helpers.js";

const W = 16, H = 16;

function noise(seed: number, lo: number, hi: number, alpha = 1): Float32Array {
    const a = new Float32Array(W * H * 4);
    let s = seed >>> 0;
    const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < W * H; i++) a.set([lo + (hi - lo) * rnd(), lo + (hi - lo) * rnd(), lo + (hi - lo) * rnd(), alpha], i * 4);
    return a;
}

function tex(device: Device, data: Float32Array): Texture {
    return device.createTexture2D(W, H, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
}

function frameInputs(seed: number): Record<string, Float32Array> {
    const linearZ = new Float32Array(W * H * 4);
    for (let i = 0; i < W * H; i++) linearZ.set([2 + (i % W) * 0.01, 0.01, 0, 1], i * 4);
    const normal = new Float32Array(W * H * 4);
    for (let i = 0; i < W * H; i++) normal.set([0, 0, 1, 0], i * 4);
    return {
        Albedo: noise(seed + 1, 0.4, 0.9),
        Color: noise(seed + 2, 0.05, 1.5),
        Emission: new Float32Array(W * H * 4),
        WorldPosition: noise(seed + 3, -1, 1),
        WorldNormal: normal,
        PositionNormalFwidth: noise(seed + 4, 0, 0.05),
        LinearZ: linearZ,
        MotionVec: new Float32Array(W * H * 4),
    };
}

async function run(device: Device, seeds: number[], resetBefore: number[] = []): Promise<Float32Array[]> {
    const g = new RenderGraph(device, "SvgfHistory");
    const svgf = createPass(device, "SVGFPass", new Properties({ Enabled: true })) as SVGFPass;
    g.addPass(svgf, "SVGF");
    g.markOutput("SVGF.Filtered image");
    g.onResize(W, H);
    const out: Float32Array[] = [];
    // Bind the input textures once and upload each shot's data into them: a new resource per frame would recompile the graph (which clears history).
    const inputs: Record<string, Texture> = {};
    for (const [name, data] of Object.entries(frameInputs(seeds[0]!))) {
        inputs[name] = tex(device, data);
        g.setInput(`SVGF.${name}`, inputs[name]);
    }
    for (let k = 0; k < seeds.length; k++) {
        if (resetBefore.includes(k)) svgf.resetHistory();
        if (k > 0) for (const [name, data] of Object.entries(frameInputs(seeds[k]!))) inputs[name]!.setSubresourceBlob(0, 0, data);
        g.execute(device.renderContext);
        out.push(await read(device, g.getOutput("SVGF.Filtered image")!));
    }
    return out;
}

gpuTest("SVGF.frameAfterResetEqualsAFreshGraph", async ({ device }) => {
    const shots = [10, 20, 30, 40];
    const cut = await run(device, [...shots, 99], [shots.length]);
    const noCut = await run(device, [...shots, 99]);
    const fresh = await run(device, [99]);
    // Output is RGBA16Float: compare the raw read-back values.
    let maxCut = 0, maxNoCut = 0;
    const a = cut[shots.length]!, b = noCut[shots.length]!, f = fresh[0]!;
    for (let i = 0; i < f.length; i++) {
        maxCut = Math.max(maxCut, Math.abs(a[i]! - f[i]!));
        maxNoCut = Math.max(maxNoCut, Math.abs(b[i]! - f[i]!));
    }
    log(`SVGF: max |reset - fresh| ${maxCut}, max |no reset - fresh| ${maxNoCut}`);
    expectEq(maxCut, 0, "the frame after resetHistory() equals a fresh graph's first frame");
    expectEq(maxNoCut > 1e-4, true, "without a reset the previous shots change the frame (the test is not vacuous)");
});
