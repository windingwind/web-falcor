/**
 * OVERALL VERIFY: the UNMODIFIED upstream convergence_test.pyscene — colored
 * emissive area lights, metals/mirrors/glass (specular transmission, IoR),
 * DistantLight, spheres+quads — through the Pyodide bridge + PathTracer
 * (LightBVH NEE).
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-convergence.py --headless
 */

import { SAMPLE_GENERATOR_TINY_UNIFORM, RenderGraph, createPass, initScripting, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { checkAgainstGolden } from "./web-golden.js";

gpuTest("ConvergenceTest.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    await initScripting("/node_modules/pyodide");
    const source = await (await fetch("/Falcor/media/test_scenes/convergence_test.pyscene")).text();
    const scene = await runSceneScript(device, source, "/Falcor/media/test_scenes");

    // Camera comes from the pyscene itself; only the aspect mirrors the 256^2 framebuffer.
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "ConvergenceGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM, samplesPerPixel: 1, emissiveSampler: "LightBVH", useRussianRoulette: false, sampleClampDirect: 0, sampleClampIndirect: 0 }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);
    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-convergence.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    await checkAgainstGolden({ name: "convergence-pt", label: "convergencePT", web, size, native: { data, width, height }, meanBound: 5e-2, badBound: 8000 });
});
