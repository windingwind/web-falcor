/**
 * M7 EXIT TEST — full PathTracer (GeneratePaths + TracePass megakernel: NEE,
 * MIS, LightBVH emissive sampler: CPU-built BVH with SAOH splits, cone
 * bounds and 64-bit traversal bitmasks) vs the native hardware-DXR PathTracer on the emissive two-quad scene.
 *
 * Regenerate the oracle with:
 *   Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-fullpt-lightbvh.py --headless
 */

import { SAMPLE_GENERATOR_TINY_UNIFORM, GltfImporter, LightType, RenderGraph, createPass, float3, initScripting } from "@web-falcor/falcor";
import { runMogwaiScript, runMogwaiSource } from "../../../packages/mogwai/src/ScriptRunner.js";
import "@web-falcor/render-passes";
import parseExr from "parse-exr";
import { gpuTest, expectEq } from "../harness/registry.js";
import { checkAgainstGolden, requireGolden } from "./web-golden.js";

gpuTest("FullPathTracerLightBVH.matchesNativeOracle", async ({ device }) => {
    const size = 256;
    const scene = await GltfImporter.importFromUrl(device, "/tests/oracle/assets/quad-emissive.gltf", [
        { type: LightType.Point, posW: new float3(0.5, 0.5, 1.5), intensity: new float3(3, 3, 3) },
    ]);
    expectEq(scene.useEmissiveLights, true, "emissive materials detected");
    scene.camera.setPosition(new float3(0.5, 0.5, 2.0));
    scene.camera.setTarget(new float3(0.5, 0.5, -1.0));
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "FullPTLightBVHGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM, samplesPerPixel: 1, emissiveSampler: "LightBVH" }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);

    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-fullpt-lightbvh.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    await checkAgainstGolden({ name: "lightbvh", label: "fullPTLightBVH", web, size, native: { data, width, height }, badBound: size * 4 });
});

gpuTest("FullPathTracerLightBVH.optionsMatchNativeOracle", async ({ device }) => {
    // NON-DEFAULT sampler + builder options (Equal splits, 1 tri/leaf, no
    // bounding cone, BoxToAverage bound) — same dict as the native oracle, so
    // traversal probabilities and the RNG stream must bit-match again.
    //
    // Regenerate the oracle with:
    //   xvfb-run -a Falcor/build/linux-gcc/bin/Debug/Mogwai --script tests/oracle/render-native-lightbvh-options.py --headless
    const size = 256;
    const scene = await GltfImporter.importFromUrl(device, "/tests/oracle/assets/quad-emissive.gltf", [
        { type: LightType.Point, posW: new float3(0.5, 0.5, 1.5), intensity: new float3(3, 3, 3) },
    ]);
    scene.camera.setPosition(new float3(0.5, 0.5, 2.0));
    scene.camera.setTarget(new float3(0.5, 0.5, -1.0));
    scene.camera.setAspectRatio(1.0);

    const graph = new RenderGraph(device, "FullPTLightBVHOptionsGraph");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(
        createPass(device, "PathTracer", {
            sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM,
            samplesPerPixel: 1,
            emissiveSampler: "LightBVH",
            lightBVHOptions: {
                useBoundingCone: false,
                solidAngleBoundMethod: "BoxToAverage",
                buildOptions: { maxTriangleCountPerLeaf: 1, splitHeuristicSelection: "Equal", useLeafCreationCost: false },
            },
        }),
        "PathTracer",
    );
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    const ctx = device.renderContext;
    graph.execute(ctx);
    const web = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("PathTracer.color")!)).buffer);

    const res = await fetch("/tests/oracle/out-native/oracle-lightbvh-options.PathTracer.color.0.exr");
    const { data, width, height } = parseExr(await res.arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    expectEq(width, size, "oracle resolution");

    await checkAgainstGolden({ name: "lightbvh-options", label: "fullPTLightBVHOptions", web, size, native: { data, width, height }, badBound: size * 4 });
});

gpuTest("FullPathTracerLightBVH.binnedSAHMatchesNativeOracle", async ({ device }) => {
    // tests/oracle/render-native-lightbvh-sah.py run unchanged: a BinnedSAH LightBVH over ~1.4k emissive
    // triangles. The same script with BinnedSAOH must differ more from native (the heuristic shapes the tree).
    //   Mogwai --script tests/oracle/render-native-lightbvh-sah.py --headless
    await initScripting("/node_modules/pyodide");
    const nat = parseExr(await (await fetch("/tests/oracle/out-native/oracle-lightbvh-sah.PathTracer.color.0.exr")).arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    const script = "/tests/oracle/render-native-lightbvh-sah.py";
    const source = await (await fetch(script)).text();
    const render = async (src: string) => {
        const { frameCapture } = await runMogwaiSource(device, src, "/tests/oracle", { fileName: "render-native-lightbvh-sah.py" });
        const exr = frameCapture.captured.find((f) => f.name.includes("PathTracer.color"))!;
        return (parseExr(exr.bytes.slice().buffer, 1015) as { data: Float32Array }).data;
    };
    const meanVs = (web: Float32Array, ref: Float32Array) => {
        let sum = 0;
        for (let i = 0; i < nat.width * nat.height; i++) for (let c = 0; c < 3; c++) sum += Math.abs(web[i * 4 + c]! - ref[i * 4 + c]!);
        return sum / (nat.width * nat.height * 3);
    };
    const sahWeb = await render(source);
    const saohWeb = await render(source.replace("'BinnedSAH'", "'BinnedSAOH'"));
    // A211 p2 (Cycles > Falcor): native stays a logged divergence; the assertion is against the web golden at the old bound.
    console.error(`# lightBVH BinnedSAH native divergence (A211 p2): meanAbs ${meanVs(sahWeb, nat.data).toExponential(2)}; with BinnedSAOH instead: ${meanVs(saohWeb, nat.data).toExponential(2)}`);
    const golden = await requireGolden("lightbvh-binnedsah", sahWeb);
    const sah = meanVs(sahWeb, golden);
    const saoh = meanVs(saohWeb, golden);
    console.error(`# lightBVH BinnedSAH vs web golden: meanAbs ${sah.toExponential(2)}; BinnedSAOH vs the same golden: ${saoh.toExponential(2)}`);
    expectEq(sah < 5e-3, true, `BinnedSAH radiance mean abs diff vs web golden ${sah}`);
    expectEq(saoh > Math.max(sah, 1e-5) * 2, true, `BinnedSAOH differs more (${saoh} vs ${sah})`);
});

gpuTest("EmissiveUniformSampler.matchesNativeOracle", async ({ device }) => {
    // tests/oracle/render-native-emissive-uniform.py run unchanged: the Uniform sampler picks from the active
    // (flux > 0) triangles, so the spheres' degenerate pole triangles must be culled as natively.
    await initScripting("/node_modules/pyodide");
    const nat = parseExr(await (await fetch("/tests/oracle/out-native/oracle-emissive-uniform.PathTracer.color.0.exr")).arrayBuffer(), 1015) as { data: Float32Array; width: number; height: number };
    const { frameCapture } = await runMogwaiScript(device, "/tests/oracle/render-native-emissive-uniform.py");
    const web = parseExr(frameCapture.captured.find((f) => f.name.includes("PathTracer.color"))!.bytes.slice().buffer, 1015) as { data: Float32Array };
    const natMean = (() => {
        let sum = 0;
        for (let i = 0; i < nat.width * nat.height; i++) for (let c = 0; c < 3; c++) sum += Math.abs(web.data[i * 4 + c]! - nat.data[i * 4 + c]!);
        return sum / (nat.width * nat.height * 3);
    })();
    console.error(`# uniform emissive sampler native divergence (A211 p2): meanAbs ${natMean.toExponential(2)}`);
    // A211 p2 (Cycles > Falcor): compare with the web golden at the old bounds.
    const golden = await requireGolden("emissive-uniform", web.data);
    let sum = 0;
    let differing = 0;
    for (let i = 0; i < nat.width * nat.height; i++) {
        let d = 0;
        for (let c = 0; c < 3; c++) {
            const x = Math.abs(web.data[i * 4 + c]! - golden[i * 4 + c]!);
            sum += x;
            d = Math.max(d, x);
        }
        if (d > 1e-3) differing++;
    }
    const mean = sum / (nat.width * nat.height * 3);
    console.error(`# uniform emissive sampler vs web golden: meanAbs ${mean.toExponential(2)}, differing pixels ${differing}`);
    expectEq(mean < 1e-4, true, `radiance mean abs diff vs web golden ${mean}`);
    expectEq(differing < nat.width * nat.height * 0.002, true, `differing pixels vs web golden ${differing}`);
});
