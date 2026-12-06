/**
 * M7: emissive surfaces as lights — path-traced two-quad scene (blue quad +
 * emissive quad in front) vs the native hardware-DXR oracle. Exercises
 * multi-mesh BVH, per-mesh materials and USE_EMISSIVE_LIGHTS.
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-pt-emissive.py --headless
 */

import { GltfImporter, LightType, RenderGraph, createPass, float3 } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { checkAgainstGolden } from "./web-golden.js";

gpuTest("EmissivePathTracer.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    const scene = await GltfImporter.importFromUrl(device, "/tests/oracle/assets/quad-emissive.gltf", [
        { type: LightType.Point, posW: new float3(0.5, 0.5, 1.5), intensity: new float3(3, 3, 3) },
    ]);
    expectEq(scene.useEmissiveLights, true, "emissive materials detected");
    scene.camera.setPosition(new float3(0.5, 0.5, 2.0));
    scene.camera.setTarget(new float3(0.5, 0.5, -1.0));
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "EmissivePTGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(createPass(device, "MinimalPathTracer", { maxBounces: 3 }), "MinimalPathTracer");
    graph.addEdge("VBufferRT.vbuffer", "MinimalPathTracer.vbuffer");
    graph.markOutput("MinimalPathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);

    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("MinimalPathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-pt-emissive.MinimalPathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    await checkAgainstGolden({ name: "emissive-pt", label: "emissivePT", web, size, native: { data, width, height }, badBound: size * 4 });
});
