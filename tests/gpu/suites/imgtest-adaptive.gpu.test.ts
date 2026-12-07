/**
 * OVERALL VERIFY — upstream image test: the UNMODIFIED PathTracerAdaptive.py
 * graph (variable per-pixel sample counts from a density-map image through
 * Composite, SAMPLES_PER_PIXEL=0 machinery: sampleOffset via subgroup prefix
 * in GeneratePaths, per-sample LogLuv color buffer, resolve averaging) over
 * cornell_box.pyscene, 4 accumulated frames vs the native PNG capture.
 *
 * Regenerate: Mogwai --script tests/oracle/render-native-imgtest-adaptive.py --headless
 */

import { Properties, SAMPLE_GENERATOR_TINY_UNIFORM, initScripting, runGraphScript, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { goldenAsBytes } from "./web-golden.js";

const size = 256;

gpuTest("ImageTestAdaptive.matchesNativeOracle", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const source = await (await fetch("/Falcor/tests/image_tests/renderpasses/graphs/PathTracerAdaptive.py")).text();
    const [graph] = await runGraphScript(device, source);
    // Replay the native capture with Tiny Uniform and native roulette and clamp settings.
    // These controls keep the historical oracle independent of production defaults.
    graph!.getPass("PathTracer")!.setProperties(new Properties({
        sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM,
        useRussianRoulette: false,
        sampleClampDirect: 0,
        sampleClampIndirect: 0,
    }));

    const sceneSource = await (await fetch("/Falcor/media/test_scenes/cornell_box.pyscene")).text();
    const scene = await runSceneScript(device, sceneSource, "/Falcor/media/test_scenes");
    scene.camera.setAspectRatio(1.0);

    await graph!.init(); // DensityMap ImageLoader fetches its png
    graph!.onResize(size, size);
    graph!.setScene(scene);
    const ctx = device.renderContext;
    for (let f = 0; f < 4; f++) graph!.execute(ctx);

    // ToneMapper.dst is RGBA8UnormSrgb: readback bytes compare directly to PNG.
    const web = new Uint8Array((await ctx.readTextureSubresource(graph!.getOutput("ToneMapper.dst")!)).buffer);
    const blob = await (await fetch("/tests/oracle/out-native/oracle-imgtest-adaptive.ToneMapper.dst.0.png")).blob();
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
    expectEq(bitmap.width, size, "oracle resolution");
    const canvas = new OffscreenCanvas(size, size);
    const c2d = canvas.getContext("2d", { willReadFrequently: true })!;
    c2d.drawImage(bitmap, 0, 0);
    const natPng = c2d.getImageData(0, 0, size, size).data;
    const nat = await goldenAsBytes("imgtest-adaptive-tonemapped", "imgtestAdaptive", web, natPng);

    let mse = 0;
    let bad = 0;
    const bandMse = [0, 0, 0, 0];
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const i = y * size + x;
            let pixelMax = 0;
            for (let ch = 0; ch < 3; ch++) {
                const d = (web[i * 4 + ch]! - nat[i * 4 + ch]!) / 255;
                mse += d * d;
                bandMse[Math.floor(y / 64)]! += d * d;
                pixelMax = Math.max(pixelMax, Math.abs(d));
            }
            if (pixelMax > 0.05) bad++;
        }
    }
    mse /= size * size * 3;
    console.error(`# imgtestAdaptive: mse=${mse.toExponential(2)} bad=${bad} bands=${bandMse.map((v) => (v / (size * 64 * 3)).toExponential(1)).join(",")}`);
    for (const [px, py] of [[128, 16], [40, 40], [128, 128], [128, 230]]) {
        const i = (py! * size + px!) * 4;
        console.error(`#   px(${px},${py}) web=${web[i]},${web[i + 1]},${web[i + 2]} nat=${nat[i]},${nat[i + 1]},${nat[i + 2]}`);
    }
    // Stochastic content (20-bounce glass paths): cornell bad-pixel policy.
    // Stochastic 1..16-spp content: FMA-level per-path divergence doesn't
    // average out across samples with identical RNG (cornell policy).
    expectEq(mse < 1e-3, true, `sRGB MSE ${mse}`);
    expectEq(bad <= 400, true, `bad pixels ${bad}`);
});
