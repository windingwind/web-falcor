/**
 * pbrt `Texture` directives: a named `imagemap` bound to a material parameter.
 * The pbrt-v4 scenes ship their images as TGA, which browsers cannot decode, so
 * this also covers the CPU TGA path (native gets it from FreeImage).
 */

import { RenderGraph, createPass, decodeTGA, runPbrtScene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { principledEnergy } from "./principled-energy-ref.js";

const size = 128;

gpuTest("PBRTTextures.imagemapReachesTheMaterial", async ({ device }) => {
    const source = await (await fetch("/tests/oracle/assets/pbrt-textured.pbrt")).text();
    const scene = await runPbrtScene(device, source, "/tests/oracle/assets");
    scene.camera.setAspectRatio(1.0);
    expectEq(scene.stats.textures > 0, true, `the imagemap was loaded (${scene.stats.textures} textures)`);

    const graph = new RenderGraph(device, "PbrtTextured");
    graph.addPass(createPass(device, "GBufferRT", { samplePattern: "Center" }), "GBufferRT");
    graph.markOutput("GBufferRT.diffuseOpacity");
    graph.markOutput("GBufferRT.texC");
    graph.onResize(size, size);
    graph.setScene(scene);
    await graph.init();
    const ctx = device.renderContext;
    graph.execute(ctx);

    const albedo = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("GBufferRT.diffuseOpacity")!)).buffer);
    const texC = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("GBufferRT.texC")!)).buffer);

    // Ground truth: the decoded TGA itself. Both native Falcor and this port pass
    // pbrt's uvs through unchanged and sample with a top-left origin, so v = 0 is
    // the image's first row (pbrt's own renderer flips v; Falcor does not).
    const tgaBytes = await (await fetch("/tests/oracle/assets/pbrt-imagemap.tga")).arrayBuffer();
    const image = decodeTGA(tgaBytes);
    const srgbToLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));

    /** The default material sampler repeats and filters after sRGB decoding. */
    const bilinearRed = (u: number, v: number) => {
        const x = u * image.width - 0.5;
        const y = v * image.height - 0.5;
        const x0 = Math.floor(x);
        const y0 = Math.floor(y);
        const fx = x - x0;
        const fy = y - y0;
        const repeat = (i: number, size: number) => ((i % size) + size) % size;
        const at = (ix: number, iy: number) => {
            const offset = (repeat(iy, image.height) * image.width + repeat(ix, image.width)) * 4;
            return srgbToLinear(image.rgba[offset]! / 255);
        };
        return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
    };

    let compared = 0;
    let matched = 0;
    let worst = 0;
    let sumRendered = 0;
    let sumExpected = 0;
    for (let i = 0; i < size * size; i++) {
        const u = texC[i * 2]!;
        const v = texC[i * 2 + 1]!;
        if (!Number.isFinite(u) || (u === 0 && v === 0)) continue; // background
        const r = albedo[i * 4]!;
        if (r === 0 && albedo[i * 4 + 1] === 0 && albedo[i * 4 + 2] === 0) continue;
        compared++;
        // The textured PBRT diffuse material uses StandardMaterial (metallic 0,
        // roughness 1, IOR 1.5). The G-buffer stores the layered diffuse albedo.
        const cosTheta = 3 / Math.hypot(3, 2 * u - 1, 2 * v - 1);
        const diffuseWeight = principledEnergy(0, [1, 1, 1], [0.04, 0.04, 0.04], 1, cosTheta).diffuseWeight;
        const expected = bilinearRed(u, v) * diffuseWeight;
        sumRendered += r;
        sumExpected += expected;
        const diff = Math.abs(r - expected);
        worst = Math.max(worst, diff);
        if (diff < 0.02) matched++;
    }
    console.error(`# pbrt imagemap: ${compared} shaded pixels, ${matched} match the layered diffuse albedo, worst |diff| ${worst.toFixed(3)}, mean ${(sumRendered / compared).toFixed(4)} vs ${(sumExpected / compared).toFixed(4)}`);

    expectEq(matched / Math.max(compared, 1) > 0.95, true, `the diffuse albedo uses the sampled texture (${matched}/${compared})`);
    expectEq(compared > 5000, true, `the textured quad fills the frame (${compared} shaded pixels)`);
});
