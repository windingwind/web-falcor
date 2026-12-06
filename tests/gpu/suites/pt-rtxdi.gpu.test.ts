/**
 * FEATURE VERIFY — PathTracer USE_RTXDI (in-tracer ReSTIR direct lighting)
 * vs native over the emissive two-quad scene. The path generator writes
 * per-pixel RTXDI surface data, the resampling passes run between generate
 * and trace, and the tracer consumes final samples at primary hits. 16
 * frames advance the temporal reservoir chain identically on both sides
 * (bit-matched RNG); the 16th frame's un-accumulated color is compared.
 *
 * Regenerate the oracle with:
 *   xvfb-run -a Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-pt-rtxdi.py --headless
 */

import { GltfImporter, LightType, RenderGraph, createPass, float3 } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";

gpuTest("PTRTXDI.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    const scene = await GltfImporter.importFromUrl(device, "/tests/oracle/assets/quad-emissive.gltf", [
        { type: LightType.Point, posW: new float3(0.5, 0.5, 1.5), intensity: new float3(3, 3, 3) },
    ]);
    scene.camera.setPosition(new float3(0.5, 0.5, 2.0));
    scene.camera.setTarget(new float3(0.5, 0.5, -1.0));
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "PTRTXDIGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(
        createPass(device, "PathTracer", {
            samplesPerPixel: 1,
            maxSurfaceBounces: 3,
            maxDiffuseBounces: 3,
            maxSpecularBounces: 3,
            maxTransmissionBounces: 10,
            useRussianRoulette: false,
            useRTXDI: true,
        }),
        "PathTracer",
    );
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.addEdge("VBufferRT.mvec", "PathTracer.mvec");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    for (let f = 0; f < 16; f++) graph.execute(ctx);
    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-pt-rtxdi.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    let sum = 0;
    let refSum = 0;
    let badPixels = 0;
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const wi = (y * size + x) * 4;
            const ni = ((height - 1 - y) * width + x) * 4;
            let pixelMax = 0;
            for (let c = 0; c < 3; c++) {
                const d = Math.abs(web[wi + c]! - data[ni + c]!);
                sum += d;
                refSum += Math.abs(data[ni + c]!);
                pixelMax = Math.max(pixelMax, d);
            }
            if (pixelMax > 0.05) badPixels++;
        }
    }
    const mean = sum / (size * size * 3);
    const rel = sum / Math.max(refSum, 1e-6);
    console.error(`# pt-rtxdi: meanAbs=${mean.toExponential(2)} rel=${rel.toExponential(2)} bad=${badPixels}`);
    expectEq(mean < 5e-3, true, `radiance mean abs diff ${mean}`);
    expectEq(badPixels < size * 4, true, `bad pixels ${badPixels}`);
});

gpuTest("RTXDI.reservoirAndFinalVisibilityRenderFiniteLight", async ({ device }) => {
    const size = 32;
    const scene = await GltfImporter.importFromUrl(device, "/tests/oracle/assets/quad-emissive.gltf", [
        { type: LightType.Point, posW: new float3(0.5, 0.5, 1.5), intensity: new float3(3, 3, 3) },
    ]);
    scene.camera.setPosition(new float3(0.5, 0.5, 2));
    scene.camera.setTarget(new float3(0.5, 0.5, -1));
    scene.camera.setAspectRatio(1);
    try {
        const graph = new RenderGraph(device, "RTXDIVisibility");
        graph.onResize(size, size);
        graph.addPass(createPass(device, "VBufferRT"), "V");
        graph.addPass(createPass(device, "RTXDIPass"), "RTXDI");
        graph.addEdge("V.vbuffer", "RTXDI.vbuffer");
        graph.addEdge("V.mvec", "RTXDI.mvec");
        graph.markOutput("RTXDI.diffuseIllumination");
        graph.setScene(scene);

        const ctx = device.renderContext;
        for (let frame = 0; frame < 3; frame++) graph.execute(ctx);
        const output = graph.getOutput("RTXDI.diffuseIllumination")!;
        const pixels = new Float32Array((await ctx.readTextureSubresource(output)).buffer);
        const rgb = pixels.filter((_value, index) => index % 4 !== 3);
        expectEq(rgb.every(Number.isFinite), true, "finite RTXDI lighting");
        expectEq(rgb.some(value => value > 0), true, "a receiver is lit");
    } finally {
        scene.destroy();
    }
});
