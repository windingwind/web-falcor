/**
 * Modern TAA (A336) on synthetic inputs, pass alone in a graph with external inputs (no scene: the HistoryTracker keys on
 * resolution/format and resetHistory()):
 *  1. a frame after resetHistory() is exactly its input (shot independence), also on a fresh graph;
 *  2. tonemapped variance clipping tames an alternating HDR highlight (flicker of the 3x3 patch sum drops), keeps a steady highlight's energy
 *     and never emits NaN/Inf/negative values, even for NaN/Inf input taps (frames with history);
 *  3. a reactive mask removes the trailing ghost of an untracked moving streak that the plain resolve keeps;
 *  4. a depth step against the previous frame (disocclusion) makes the output exactly the current frame, which the resolve without depth does not.
 * Legacy parity with the native kernel is FeatureTAA.matchesNativeOracle (pins tonemapBlend false).
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device, type Texture } from "@web-falcor/falcor";
import type { TAA } from "@web-falcor/render-passes";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { log, read } from "./stylize-helpers.js";

const W = 16, H = 16;

interface Frame { color: Float32Array; depth?: Float32Array; reactive?: Float32Array; motion?: Float32Array }

function tex(device: Device, data: Float32Array, format: ResourceFormat): Texture {
    return device.createTexture2D(W, H, format, 1, 1, data, ResourceBindFlags.ShaderResource);
}

function grey(v: number): Float32Array {
    const a = new Float32Array(W * H * 4);
    for (let i = 0; i < W * H; i++) a.set([v, v, v, 1], i * 4);
    return a;
}

function plane(v: number): Float32Array { return new Float32Array(W * H).fill(v); }

async function run(device: Device, frames: Frame[], props: Record<string, unknown> = {}, opts: { reset?: number[] } = {}): Promise<Float32Array[]> {
    const withDepth = frames.some((f) => f.depth), withReactive = frames.some((f) => f.reactive);
    const g = new RenderGraph(device, "TaaModern");
    const taa = createPass(device, "TAA", new Properties(props)) as TAA;
    g.addPass(taa, "TAA");
    g.markOutput("TAA.colorOut");
    g.onResize(W, H);
    const out: Float32Array[] = [];
    for (let k = 0; k < frames.length; k++) {
        const f = frames[k]!;
        if (opts.reset?.includes(k)) taa.resetHistory();
        g.setInput("TAA.colorIn", tex(device, f.color, ResourceFormat.RGBA32Float));
        g.setInput("TAA.motionVecs", tex(device, f.motion ?? new Float32Array(W * H * 4), ResourceFormat.RGBA32Float));
        if (withDepth) g.setInput("TAA.depth", tex(device, f.depth ?? plane(1), ResourceFormat.R32Float));
        if (withReactive) g.setInput("TAA.reactiveMask", tex(device, f.reactive ?? plane(0), ResourceFormat.R32Float));
        g.execute(device.renderContext);
        out.push(await read(device, g.getOutput("TAA.colorOut")!));
    }
    return out;
}

function noise(seed: number, lo: number, hi: number): Float32Array {
    const a = new Float32Array(W * H * 4);
    let s = seed >>> 0;
    const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < W * H; i++) a.set([lo + (hi - lo) * rnd(), lo + (hi - lo) * rnd(), lo + (hi - lo) * rnd(), 1], i * 4);
    return a;
}

gpuTest("TAA.frameAfterResetIsItsInput", async ({ device }) => {
    const frames = [1, 2, 3, 4, 5, 6].map((s) => ({ color: noise(s, 0.1, 0.9) }));
    const withReset = await run(device, frames, {}, { reset: [5] });
    const fresh = await run(device, [frames[5]!]);
    let maxCut = 0, maxFresh = 0;
    for (let i = 0; i < W * H * 4; i++) {
        maxCut = Math.max(maxCut, Math.abs(withReset[5]![i]! - frames[5]!.color[i]!));
        maxFresh = Math.max(maxFresh, Math.abs(fresh[0]![i]! - frames[5]!.color[i]!));
    }
    // Earlier frames blend (history is used after frame 0).
    let blended = 0;
    for (let i = 0; i < W * H * 4; i++) if (Math.abs(withReset[3]![i]! - frames[3]!.color[i]!) > 1e-4) blended++;
    // Legacy resolve: the frame after a reset equals a fresh graph's first frame (empty history), whatever came before.
    const legacyFrames = frames.slice(0, 6);
    const legacyCut = await run(device, legacyFrames, { tonemapBlend: false }, { reset: [5] });
    const legacyFresh = await run(device, [legacyFrames[5]!], { tonemapBlend: false });
    let maxLegacy = 0;
    for (let i = 0; i < W * H * 4; i++) maxLegacy = Math.max(maxLegacy, Math.abs(legacyCut[5]![i]! - legacyFresh[0]![i]!));
    expectEq(maxLegacy, 0, "legacy resolve: the frame after resetHistory() equals a fresh graph's first frame");
    log(`TAA reset: max |cut - input| ${maxCut}, max |fresh - input| ${maxFresh}, ${blended} values blended before the cut`);
    expectEq(maxCut, 0, "the frame after resetHistory() is exactly its input");
    expectEq(maxFresh, 0, "the first frame of a fresh graph is exactly its input");
    expectEq(blended > 100, true, "frames with history are blended (the cut test is not vacuous)");
});

gpuTest("TAA.tonemappedClipTamesHighlightAndStaysFinite", async ({ device }) => {
    // A 100-radiance sub-pixel highlight jumping between two pixels each frame on a dim background.
    const frames: Frame[] = [];
    for (let k = 0; k < 16; k++) {
        const c = grey(0.05);
        c.set([100, 100, 100, 1], ((8 * W) + (k % 2 === 0 ? 8 : 9)) * 4);
        frames.push({ color: c });
    }
    const patchSum = (img: Float32Array) => {
        let s = 0;
        for (let y = 7; y <= 9; y++) for (let x = 7; x <= 10; x++) s += img[(y * W + x) * 4]!;
        return s;
    };
    const stats = async (props: Record<string, unknown>) => {
        const out = await run(device, frames, props);
        const v = out.slice(8).map(patchSum);
        const mean = v.reduce((a, b) => a + b, 0) / v.length;
        const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length);
        let bad = 0;
        for (const img of out) for (let i = 0; i < img.length; i++) if (!Number.isFinite(img[i]!) || img[i]! < 0) bad++;
        return { mean, sd, bad };
    };
    const legacy = await stats({ tonemapBlend: false });
    const modern = await stats({ tonemapBlend: true });
    log(`TAA highlight patch sum: legacy mean ${legacy.mean.toFixed(3)} sd ${legacy.sd.toFixed(3)}, modern mean ${modern.mean.toFixed(3)} sd ${modern.sd.toFixed(3)}`);
    expectEq(legacy.bad + modern.bad, 0, "no NaN/Inf/negative output");
    expectEq(modern.sd <= 0.7 * legacy.sd, true, "tonemapped variance clipping reduces highlight flicker by at least 30%");

    // NaN / Inf / negative input taps are sanitised by the modern resolve.
    const dirty = frames.slice(0, 6).map((f, k) => {
        const c = f.color.slice();
        c.set([NaN, Infinity, -5, 1], (4 * W + 4) * 4);
        c.set([-Infinity, NaN, 3, 1], (4 * W + 5 + (k % 2)) * 4);
        return { color: c };
    });
    const out = await run(device, dirty, { tonemapBlend: true });
    let bad = 0;
    for (const img of out.slice(1)) for (let i = 0; i < img.length; i++) if (!Number.isFinite(img[i]!) || img[i]! < 0) bad++;
    expectEq(bad, 0, "NaN/Inf/negative taps never reach the output of a frame with history");

    // A steady isolated highlight is an outlier of its 3x3 variance; the clip box contains the current sample, so its history is not pulled down
    // (the Falcor kernel's box excludes it: legacy dims it).
    const steady: Frame[] = [];
    for (let k = 0; k < 16; k++) {
        const c = grey(0.05);
        c.set([100, 100, 100, 1], (8 * W + 8) * 4);
        steady.push({ color: c });
    }
    const e0 = patchSum(steady[15]!.color);
    const modernSteady = patchSum((await run(device, steady, { tonemapBlend: true }))[15]!);
    const legacySteady = patchSum((await run(device, steady, { tonemapBlend: false }))[15]!);
    log(`TAA steady highlight patch sum: input ${e0.toFixed(2)}, modern ${modernSteady.toFixed(2)}, legacy ${legacySteady.toFixed(2)}`);
    expectEq(Math.abs(modernSteady - e0) <= 0.15 * e0, true, "a steady highlight keeps its energy within 15%");
});

gpuTest("TAA.reactiveMaskRemovesTheGhostOfAnUntrackedStreak", async ({ device }) => {
    const row = 8;
    const frames: Frame[] = [];
    for (let k = 0; k < 8; k++) {
        const c = grey(0.05);
        c.set([10, 10, 10, 1], (row * W + (3 + k)) * 4); // moves 1 px per frame with zero motion vectors
        const reactive = plane(0);
        for (let x = 0; x < W; x++) reactive[row * W + x] = 1;
        frames.push({ color: c, reactive });
    }
    const measure = async (useMask: boolean) => {
        const out = await run(device, useMask ? frames : frames.map((f) => ({ color: f.color })), {});
        const last = out[7]!;
        return {
            streak: last[(row * W + (3 + 7)) * 4]!, // where the streak is now
            ghost: last[(row * W + (3 + 7 - 1)) * 4]! - 0.05, // excess over the background one pixel behind it
        };
    };
    const plain = await measure(false);
    const masked = await measure(true);
    log(`TAA untracked 10-radiance streak: without mask streak ${plain.streak.toFixed(3)} ghost ${plain.ghost.toFixed(3)}; with reactiveMask streak ${masked.streak.toFixed(3)} ghost ${masked.ghost.toFixed(3)}`);
    expectEq(masked.streak > 20 * plain.streak, true, "with the mask the streak responds immediately (the blend runs in the tonemapped domain, so 0.9 weight is not 0.9 radiance)");
    expectEq(masked.ghost <= 0.1 * masked.streak, true, "the trailing ghost is at most 10% of the streak radiance");
    expectEq(plain.streak < masked.streak, true, "the plain resolve smears the streak (the mask test is not vacuous)");
});

gpuTest("TAA.depthStepIsADisocclusion", async ({ device }) => {
    const bright = { color: grey(1), depth: plane(1) };
    const current = { color: noise(7, 0.2, 0.8), depth: plane(5) };
    const withDepth = await run(device, [bright, current]);
    const noDepth = await run(device, [{ color: bright.color }, { color: current.color }]);
    let maxWith = 0, maxWithout = 0;
    for (let i = 0; i < W * H * 4; i += 4) {
        for (let ch = 0; ch < 3; ch++) {
            maxWith = Math.max(maxWith, Math.abs(withDepth[1]![i + ch]! - current.color[i + ch]!));
            maxWithout = Math.max(maxWithout, Math.abs(noDepth[1]![i + ch]! - current.color[i + ch]!));
        }
    }
    log(`TAA disocclusion: max |out - current| with depth ${maxWith.toExponential(2)}, without depth ${maxWithout.toExponential(2)}`);
    expectEq(maxWith < 1e-4, true, "a large depth step shows the current frame only");
    expectEq(maxWithout > 1e-3, true, "without depth the stale history still contributes (the test is not vacuous)");
});
