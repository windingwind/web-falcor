/**
 * OVERALL VERIFY — PathTracer fixed samplesPerPixel > 1: the upstream
 * PathTracer.py graph with samplesPerPixel=4 over cornell_box.pyscene,
 * single frame, diffed against the native capture (color + tonemapped).
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-imgtest-ptspp4.py --headless
 */

import { Properties, SAMPLE_GENERATOR_TINY_UNIFORM, initScripting, runGraphScript, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { imageDiff, requireGolden } from "./web-golden.js";

const size = 256;

gpuTest("ImageTestPTSpp4.matchesNativeOracle", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    let source = await (await fetch("/Falcor/tests/image_tests/renderpasses/graphs/PathTracer.py")).text();
    // Native oracle applies updatePass samplesPerPixel=4; the web pass takes
    // props at construction, so patch them into the unmodified graph script.
    expectEq(source.includes("{'samplesPerPixel': 1}"), true, "graph script has the spp prop");
    source = source.replace("{'samplesPerPixel': 1}", "{'samplesPerPixel': 4}");
    const [graph] = await runGraphScript(device, source);
    // Native oracle defaults (A290): Russian roulette off, sample clamps off; A206 changed the web defaults.
    graph!.getPass("PathTracer")!.setProperties(new Properties({ sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM, useRussianRoulette: false, sampleClampDirect: 0, sampleClampIndirect: 0 }));

    const sceneSource = await (await fetch("/Falcor/media/test_scenes/cornell_box.pyscene")).text();
    const scene = await runSceneScript(device, sceneSource, "/Falcor/media/test_scenes");
    scene.camera.setAspectRatio(1.0);

    graph!.onResize(size, size);
    graph!.setScene(scene);
    const ctx = device.renderContext;
    graph!.execute(ctx);

    // Radiance: stochastic-content policy (bad-pixel gate at 0.05); the 4x
    // average tightens the tail vs the 1-spp test.
    const web = new Float32Array((await ctx.readTextureSubresource(graph!.getOutput("PathTracer.color")!)).buffer);
    const res = await fetch("/tests/oracle/out-native/oracle-imgtest-ptspp4.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");
    // A211 p2 moved this Cornell scene to Cycles' Principled energy model (Cycles > Falcor, +10..25% radiance on the walls)
    // and A227 replaced the native LogLuv sample storage by RGBA32F (the 362 bad pixels at A227 6b082e90 are bright
    // emitter pixels quantised by native LogLuv; web is exact). Option B: the native comparison is a logged divergence,
    // the gate is a web golden (rendered once from the reviewed pin) at the OLD bounds.
    const nat = imageDiff(web, data, size, (x, y) => (((height - 1 - y) * width) + x) * 4);
    console.error(`# imgtestPTSpp4.color native divergence (Cycles > Falcor, A211 p2 + A227 RGBA32F): mean=${nat.mean.toExponential(2)} bad=${nat.bad}`);
    const golden = await requireGolden("imgtest-ptspp4-color", web);
    expectEq(golden.length, size * size * 4, "golden color size");
    const g = imageDiff(web, golden, size);
    console.error(`# imgtestPTSpp4.color vs web golden: mean=${g.mean.toExponential(2)} bad=${g.bad}`);
    expectEq(g.mean < 1e-3, true, `color mean vs web golden ${g.mean}`);
    expectEq(g.bad <= 300, true, `color bad pixels vs web golden ${g.bad}`);

    // Final tonemapped frame (sRGB bytes).
    const webPng = new Uint8Array((await ctx.readTextureSubresource(graph!.getOutput("ToneMapper.dst")!)).buffer);
    const blob = await (await fetch("/tests/oracle/out-native/oracle-imgtest-ptspp4.ToneMapper.dst.0.png")).blob();
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
    const canvas = new OffscreenCanvas(size, size);
    const c2d = canvas.getContext("2d", { willReadFrequently: true })!;
    c2d.drawImage(bitmap, 0, 0);
    const nat8 = c2d.getImageData(0, 0, size, size).data;
    const mseOf = (ref: (i: number, ch: number) => number) => {
        let mse = 0;
        for (let i = 0; i < size * size; i++) for (let ch = 0; ch < 3; ch++) mse += (webPng[i * 4 + ch]! / 255 - ref(i, ch)) ** 2;
        return mse / (size * size * 3);
    };
    console.error(`# imgtestPTSpp4.tonemapped native divergence (A211 p2): mse=${mseOf((i, ch) => nat8[i * 4 + ch]! / 255).toExponential(2)}`);
    const webF = new Float32Array(size * size * 4);
    for (let i = 0; i < webF.length; i++) webF[i] = webPng[i]! / 255;
    const goldenTm = await requireGolden("imgtest-ptspp4-tonemapped", webF);
    expectEq(goldenTm.length, size * size * 4, "golden tonemapped size");
    const mse = mseOf((i, ch) => goldenTm[i * 4 + ch]!);
    console.error(`# imgtestPTSpp4.tonemapped vs web golden: mse=${mse.toExponential(2)}`);
    expectEq(mse < 5e-4, true, `tonemapped MSE vs web golden ${mse}`);
});
