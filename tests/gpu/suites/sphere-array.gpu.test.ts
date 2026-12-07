/**
 * OVERALL VERIFY: the UNMODIFIED upstream sphere_array.pyscene — 64 spheres
 * (131k triangles), roughness/metallic grid, HDR environment light with
 * importance sampling — through the Pyodide bridge and full PathTracer.
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-spherearray.py --headless
 */

import { SAMPLE_GENERATOR_TINY_UNIFORM, RenderGraph, createPass, initScripting, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { checkAgainstGolden } from "./web-golden.js";

gpuTest("SphereArray.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    await initScripting("/node_modules/pyodide");
    const source = await (await fetch("/Falcor/media/test_scenes/sphere_array.pyscene")).text();
    const scene = await runSceneScript(device, source, "/Falcor/media/test_scenes");

    // Camera comes from the pyscene itself; only the aspect mirrors the 256^2 framebuffer.
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "SphereArrayGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM, samplesPerPixel: 1, emissiveSampler: "Uniform" }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);
    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-spherearray.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    await checkAgainstGolden({ name: "sphere-array-pt", label: "sphereArrayPT", web, size, native: { data, width, height }, badBound: size * 8 });
});
