/**
 * M7: full PathTracer with environment light — EnvMapSampler hierarchical
 * importance sampling (upstream setup kernel + generateMips) vs the native
 * hardware-DXR PathTracer.
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-fullpt-env.py --headless
 */

import { SAMPLE_GENERATOR_TINY_UNIFORM, EnvMap, GltfImporter, LightType, RenderGraph, createPass, float3 } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { checkAgainstGolden } from "./web-golden.js";

gpuTest("FullPathTracerEnv.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    const scene = await GltfImporter.importFromUrl(device, "/tests/oracle/assets/quad.gltf", [
        { type: LightType.Point, posW: new float3(0.5, 0.5, 1.5), intensity: new float3(3, 3, 3) },
    ]);
    scene.setEnvMap(await EnvMap.createFromUrl(device, "/tests/oracle/assets/gradient.hdr"));
    scene.camera.setPosition(new float3(0.5, 0.5, 2.0));
    scene.camera.setTarget(new float3(0.5, 0.5, -1.0));
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "FullPTEnvGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM, samplesPerPixel: 1, emissiveSampler: "Uniform" }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);

    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-fullpt-env.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    await checkAgainstGolden({ name: "fullpt-env", label: "fullPTEnv", web, size, native: { data, width, height }, badBound: size * 4 });
});
