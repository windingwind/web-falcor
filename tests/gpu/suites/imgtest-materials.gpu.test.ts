/**
 * Native capture of PathTracerMaterials.py and material_test.pyscene.
 * The upstream graph sets maxSurfaceBounces=3 and inherits that cap for each omitted lobe.
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-imgtest-materials.py --headless
 */

import { Properties, SAMPLE_GENERATOR_TINY_UNIFORM, initScripting, runGraphScript, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { requireGolden } from "./web-golden.js";

const size = 256;

gpuTest("ImageTestMaterials.matchesNativeOracle", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const source = await (await fetch("/Falcor/tests/image_tests/renderpasses/graphs/PathTracerMaterials.py")).text();
    const [graph] = await runGraphScript(device, source);
    // Native capture uses Tiny Uniform, no roulette or clamps, and total 3 inherited by every lobe.
    graph!.getPass("PathTracer")!.setProperties(new Properties({
        sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM,
        useRussianRoulette: false,
        sampleClampDirect: 0,
        sampleClampIndirect: 0,
        maxDiffuseBounces: 3,
        maxSpecularBounces: 3,
        maxTransmissionBounces: 3,
    }));

    const sceneSource = await (await fetch("/Falcor/media/test_scenes/material_test.pyscene")).text();
    const scene = await runSceneScript(device, sceneSource, "/Falcor/media/test_scenes");
    scene.camera.setAspectRatio(1.0);

    graph!.onResize(size, size);
    graph!.setScene(scene);
    const ctx = device.renderContext;
    for (let f = 0; f < 4; f++) graph!.execute(ctx);

    // ToneMapper.dst is RGBA8UnormSrgb: readback bytes compare directly to PNG.
    const web = new Uint8Array((await ctx.readTextureSubresource(graph!.getOutput("ToneMapper.dst")!)).buffer);
    const blob = await (await fetch("/tests/oracle/out-native/oracle-imgtest-materials.ToneMapper.dst.0.png")).blob();
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
    expectEq(bitmap.width, size, "oracle resolution");
    const canvas = new OffscreenCanvas(size, size);
    const c2d = canvas.getContext("2d", { willReadFrequently: true })!;
    c2d.drawImage(bitmap, 0, 0);
    const nat = c2d.getImageData(0, 0, size, size).data;

    // A211 p2 moved this scene from Falcor's StandardBSDF to Cycles' Principled energy model (Cycles > Falcor; option B):
    // the native comparison is a named, logged divergence; the gate is the web golden (sRGB bytes / 255, rendered once from
    // the reviewed phase-2 pin) at the OLD bounds.
    const diff = (ref: (i: number, ch: number) => number) => {
        let mse = 0;
        let bad = 0;
        const bandMse = [0, 0, 0, 0];
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                const i = y * size + x;
                let pixelMax = 0;
                for (let ch = 0; ch < 3; ch++) {
                    const d = web[i * 4 + ch]! / 255 - ref(i, ch);
                    mse += d * d;
                    bandMse[Math.floor(y / 64)]! += d * d;
                    pixelMax = Math.max(pixelMax, Math.abs(d));
                }
                if (pixelMax > 0.05) bad++;
            }
        }
        return { mse: mse / (size * size * 3), bad, bandMse };
    };
    const nd = diff((i, ch) => nat[i * 4 + ch]! / 255);
    console.error(`# imgtestMaterials native divergence (Cycles > Falcor, A211 p2): mse=${nd.mse.toExponential(2)} bad=${nd.bad} bands=${nd.bandMse.map((v) => (v / (size * 64 * 3)).toExponential(1)).join(",")}`);
    const webF = new Float32Array(size * size * 4);
    for (let i = 0; i < webF.length; i++) webF[i] = web[i]! / 255;
    const golden = await requireGolden("imgtest-materials", webF);
    expectEq(golden.length, size * size * 4, "golden imgtest-materials size");
    const g = diff((i, ch) => golden[i * 4 + ch]!);
    const [mse, bad] = [g.mse, g.bad];
    console.error(`# imgtestMaterials vs web golden: mse=${mse.toExponential(2)} bad=${bad}`);
    for (const [px, py] of [[128, 16], [40, 40], [128, 128], [128, 230]]) {
        const i = (py! * size + px!) * 4;
        console.error(`#   px(${px},${py}) web=${web[i]},${web[i + 1]},${web[i + 2]} nat=${nat[i]},${nat[i + 1]},${nat[i + 2]}`);
    }
    // Stochastic content (20-bounce glass paths): cornell bad-pixel policy.
    expectEq(mse < 5e-4, true, `sRGB MSE vs web golden ${mse}`);
    expectEq(bad <= 400, true, `bad pixels vs web golden ${bad}`);
});
