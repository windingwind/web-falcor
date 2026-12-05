/**
 * Alpha mode derivation mirroring BasicMaterial::updateAlphaMode: the material is
 * alpha-tested (Mask) only when its base color alpha can drop below the threshold —
 * the uniform alpha or the texture's alpha range when textured. The header's
 * alpha texture handle is the base color handle (Material::updateTextureHandle).
 * An explicit header.alphaMode wins. Verified through VBufferRT's alpha test.
 */

import { RenderGraph, Scene, TextureManager, AlphaMode, LightType, TextureHandleMode, packTextureHandle, createPass, float2, float3, float4, type BasicMaterialDesc, type MaterialHeaderDesc } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq, expectClose } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

async function baseColorTexture(manager: TextureManager, alpha: number) {
    const canvas = new OffscreenCanvas(4, 4);
    const context = canvas.getContext("2d")!;
    context.fillStyle = `rgba(200,100,50,${alpha})`;
    context.fillRect(0, 0, 4, 4);
    const bitmap = await createImageBitmap(canvas, { premultiplyAlpha: "none" });
    return packTextureHandle(TextureHandleMode.Texture, manager.addTexture({ bitmap, srgb: true }));
}

gpuTest("MaterialAlpha.textureAlphaDrivesAlphaTest", async ({ device }) => {
    // One triangle far larger than the view frustum footprint at z=0 (fully covers the frame);
    // the view samples a single texel of the 4x4 base color texture (uv ~ 0.25).
    const vertices = [
        { position: new float3(-20, -20, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
        { position: new float3(60, -20, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
        { position: new float3(-20, 60, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
    ];
    const size = 32;
    const ctx = device.renderContext;
    const hitsFor = async (texAlpha: number | null, constAlpha: number, header?: Partial<MaterialHeaderDesc>, applyBaseColorFactor = false) => {
        const tm = new TextureManager();
        const basic: BasicMaterialDesc = { baseColor: new float4(0.8, 0.4, 0.2, constAlpha), applyBaseColorFactor };
        if (texAlpha !== null) basic.texBaseColor = await baseColorTexture(tm, texAlpha);
        const scene = new Scene(device, [{ vertices, indices: new Uint32Array([0, 1, 2]), materialID: 0 }], [{ basic, header }], [], tm);
        scene.camera.setPosition(new float3(0, 0, 2));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const g = new RenderGraph(device, "VB");
        g.addPass(createPass(device, "VBufferRT", { samplePattern: "Center", useAlphaTest: true }), "Pass");
        g.markOutput("Pass.vbuffer");
        g.onResize(size, size);
        g.setScene(scene);
        await g.init();
        g.execute(ctx);
        const vb = new Uint32Array((await ctx.readTextureSubresource(g.getOutput("Pass.vbuffer")!)).buffer);
        let hits = 0;
        for (let i = 0; i < size * size; i++) if (vb[i * 4] !== 0) hits++;
        return hits;
    };
    const all = size * size;
    expectEq(await hitsFor(null, 1.0), all, "untextured: fully covered");
    expectEq(await hitsFor(null, 0.2), 0, "uniform alpha 0.2 is below the Mask threshold");
    const mask = { alphaMode: AlphaMode.Mask };
    const uniformMaskHandle = packTextureHandle(TextureHandleMode.Uniform);
    expectEq(await hitsFor(1, 0, { ...mask, alphaTextureHandle: uniformMaskHandle }), 0, "an independent zero-opacity mask hides a textured BSDF");
    expectEq(await hitsFor(1, 0.2, mask), all, "legacy textured alpha ignores a non-authored color factor");
    expectEq(await hitsFor(null, 0.6, mask, true), all, "uniform alpha already includes the factor");
    expectEq(await hitsFor(0.8, 0.6, mask, true), 0, "textured product 0.48 is below the threshold");
    expectEq(await hitsFor(0.8, 0.8, mask, true), all, "textured product 0.64 is above the threshold");
    expectEq(await hitsFor(null, 0.2, { alphaMode: AlphaMode.Opaque }), all, "explicit Opaque ignores uniform alpha");
    // Textured: updateAlphaMode derives Mask only when the texture's min alpha < threshold.
    expectEq(await hitsFor(1.0, 1.0), all, "opaque texture: covered");
    expectEq(await hitsFor(0.2, 1.0), 0, "texture alpha 0.2 < 0.5: Mask, discarded");
    expectEq(await hitsFor(0.6, 1.0), all, "texture alpha 0.6 >= 0.5: Opaque");
    expectEq(await hitsFor(0.6, 1.0, { alphaThreshold: 0.9 }), 0, "threshold 0.9 > 0.6: Mask, discarded");
    expectEq(await hitsFor(0.2, 1.0, { alphaMode: AlphaMode.Opaque }), all, "explicit Opaque header wins");
});

gpuTest("MaterialAlpha.textureAlphaRange", async ({ device }) => {
    // Half of the texels transparent: range [0, 1] -> Mask; a fully opaque texture -> Opaque.
    const make = async (alphaLeft: number) => {
        const canvas = new OffscreenCanvas(4, 2);
        const c2d = canvas.getContext("2d")!;
        c2d.fillStyle = `rgba(255,0,0,${alphaLeft})`;
        c2d.fillRect(0, 0, 2, 2);
        c2d.fillStyle = "rgba(0,255,0,1)";
        c2d.fillRect(2, 0, 2, 2);
        return createImageBitmap(canvas, { premultiplyAlpha: "none" });
    };
    const tm = new TextureManager();
    const half = tm.addTexture({ bitmap: await make(0), srgb: true });
    const full = tm.addTexture({ bitmap: await make(1), srgb: true });
    expectEq(tm.getAlphaRange(half), null, "unanalysed: native assumes the full range");
    await tm.prepareAnalyses(device);
    const halfRange = tm.getAlphaRange(half)!;
    const fullRange = tm.getAlphaRange(full)!;
    expectClose(halfRange[0], 0, 1e-6, "min alpha (transparent texels)");
    expectClose(halfRange[1], 1, 1e-6, "max alpha");
    expectClose(fullRange[0], 1, 1e-6, "opaque texture min alpha");
    expectEq(tm.getAlphaRange(half), halfRange, "range is cached");
});


gpuTest("MaterialAlpha.uniformAndTexturedMaskShareShadowVisibility", async ({ device }) => {
    const size = 16;
    const panel = (x: number, z: number, radius: number, materialID: number) => ({
        vertices: [
            new float3(x - radius, -radius, z), new float3(x + radius, -radius, z),
            new float3(x + radius, radius, z), new float3(x - radius, radius, z),
        ].map((position, i) => ({
            position, normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]), materialID,
    });
    const measure = async (mode: "clear" | "uniform" | "textured" | "independent" | "opaque" | "blend") => {
        const manager = new TextureManager();
        const blocker: BasicMaterialDesc = { baseColor: new float4(0, 0, 0, mode === "blend" ? 0.5 : mode === "independent" ? 0 : 0.2) };
        if (mode === "textured") blocker.texBaseColor = await baseColorTexture(manager, 0.2);
        if (mode === "independent") blocker.texBaseColor = await baseColorTexture(manager, 1);
        if (mode === "blend") blocker.applyBaseColorFactor = true;
        const meshes = [panel(0, 0, 2, 0)];
        if (mode !== "clear") meshes.push(panel(1, 1, 0.35, 1));
        const scene = new Scene(device, meshes, [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 1, 0, 0) } },
            {
                basic: blocker,
                header: {
                    alphaMode: mode === "opaque" || mode === "blend" ? AlphaMode.Opaque : AlphaMode.Mask,
                    alphaBlend: mode === "blend",
                    alphaTextureHandle: mode === "independent" ? packTextureHandle(TextureHandleMode.Uniform) : undefined,
                },
            },
        ], [{ type: LightType.Point, posW: new float3(3, 0, 3), intensity: new float3(20, 20, 20) }], manager);
        scene.camera.setPosition(new float3(0, 0, 3.5));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = new RenderGraph(device, "MaterialAlpha shadow");
        graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
        // Leave room for one transparent shadow event inside the total budget. There are no indirect lights.
        graph.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 2, useRussianRoulette: false }), "Trace");
        graph.addEdge("V.vbuffer", "Trace.vbuffer");
        graph.markOutput("Trace.color");
        graph.onResize(size, size);
        graph.setScene(scene);
        await graph.init();
        graph.execute(device.renderContext);
        const center = ((size / 2) * size + size / 2) * 4;
        return (await readOutput(device, graph, "Trace.color"))[center]!;
    };
    const clear = await measure("clear");
    expectEq(clear > 0.01, true, "unobstructed receiver is lit");
    const uniform = await measure("uniform");
    const textured = await measure("textured");
    const independent = await measure("independent");
    const opaque = await measure("opaque");
    const blend = await measure("blend");
    console.log(`# A236_MASK_SHADOW ${JSON.stringify({ clear, uniform, textured, independent, opaque, blend })}`);
    expectClose(uniform, clear, 1e-5, "uniform mask lets direct light through");
    expectClose(textured, clear, 1e-5, "textured mask lets direct light through");
    expectClose(independent, clear, 1e-5, "independent zero-opacity mask hides a textured shadow blocker");
    expectClose(opaque, 0, 1e-5, "explicit Opaque still blocks the shadow ray");
    expectClose(blend / clear, 0.5, 0.005, "half-opaque BLEND still transmits half the direct light");
});
