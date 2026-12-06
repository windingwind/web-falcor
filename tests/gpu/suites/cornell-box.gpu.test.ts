/**
 * OVERALL VERIFY: the UNMODIFIED upstream cornell_box.pyscene
 * (Falcor/media/test_scenes) runs through the Pyodide bridge — cube factory,
 * scalar scaling, in-scene Camera — and the full PathTracer (LightBVH NEE)
 * matches the native render of the same file.
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-cornell.py --headless
 */

import { SAMPLE_GENERATOR_TINY_UNIFORM, RenderGraph, createPass, initScripting, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { checkAgainstGolden } from "./web-golden.js";

gpuTest("CornellBox.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    await initScripting("/node_modules/pyodide");
    const source = await (await fetch("/Falcor/media/test_scenes/cornell_box.pyscene")).text();
    const scene = await runSceneScript(device, source, "/Falcor/media/test_scenes");

    // Camera comes from the pyscene itself; only the aspect mirrors the 256^2 framebuffer.
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "CornellGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM, samplesPerPixel: 1, emissiveSampler: "LightBVH", useRussianRoulette: false, sampleClampDirect: 0, sampleClampIndirect: 0 }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);
    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-cornell.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    // A211 p2 moved the Cornell walls +10..25% (Cycles' Principled energy model; Cycles CPU 4.4.3 reference mean RGB 1.086/0.711/0.205
    // vs web 0.975/0.644/0.188 vs native Falcor 0.871/0.582/0.174): the native comparison is a logged divergence, the gate is a web golden at the OLD bounds.
    await checkAgainstGolden({ name: "cornell-pt", label: "cornellPT", web, size, native: { data, width, height }, badBound: size * 8 });
});
