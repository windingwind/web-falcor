/**
 * A189 GPU regression suite for ForwardAlphaBlend & effective-opaque glTF BLEND import:
 *  1. Consistent double-sided BLEND back faces (winding -Z, vertex normal -Z, seen from +Z) flip their shading normal
 *     and shade identically to front faces (previously [0,0,0] black because screen-space cross(ddy, ddx) always
 *     pointed toward the viewer and left sd.frontFacing == true).
 *  2. Mirrored instances (negative-determinant transform `scale: [-1, 1, 1]`) preserve exact front/back face
 *     classification on double-sided BLEND meshes via `gScene.getFaceNormalW`.
 *  3. twoSidedSort composites geometric back faces before geometric front faces within each BLEND draw, so underside
 *     triangles appearing later in the index buffer never overwrite closer sunlit front surfaces.
 *  4. envSpecularOcclusion (and envSpecularOcclusionMaxRoughness / envSpecularOcclusionFade) occludes indoor sky
 *     mirror reflections on glossy BLEND decals beneath an opaque roof in default `skyLighting: "SH"` mode.
 *  5. Explicit `skyLighting: "SkyVisibility"` throws when `skyIndirect` is unwired, and consumes `SkyVis.skyIndirect`
 *     (traced diffuse + Lagarde broad-lobe sky visibility) when `SkyVis.skyIndirect -> Blend.skyIndirect` is wired.
 *  6. Provably opaque glTF alphaMode BLEND materials (factor alpha 1 and all-255 baseColorTexture alpha) populate the
 *     opaque G-buffer/V-buffer and SkyVisibility.
 */
import {
    EnvMap,
    GltfImporter,
    LightType,
    Properties,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type PropertyValue,
    type Texture,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";
import { read } from "./stylize-helpers.js";

const kSize = 64;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;
const luminance = (c: readonly number[]) => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!;

function panel(z: number, winding: 1 | -1, nz: 1 | -1, materialID = 0, half = 1) {
    return {
        materialID,
        vertices: [
            new float3(-half, -half, z),
            new float3(half, -half, z),
            new float3(half, half, z),
            new float3(-half, half, z),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 0, nz),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array(winding > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

gpuTest("A189ForwardAlphaBlend.consistentBackFaceShadesLikeFront", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: {
                    baseColorFactor: [0.8, 0.82, 0.78, 0.85],
                    metallicFactor: 1.0,
                    roughnessFactor: 0.55,
                },
            },
        ],
        [],
        manager,
    );

    const renderSide = async (winding: 1 | -1, nz: 1 | -1): Promise<number[]> => {
        const sun = { type: LightType.Directional, dirW: new float3(0.15, -0.25, -1), intensity: new float3(4, 4, 4) };
        const scene = new Scene(device, [panel(0, winding, nz, 0)], materials, [sun], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.5, 0.6, 0.7, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 3));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(
            device,
            scene,
            [
                ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None", skyLighting: "Off" }],
                ["ForwardAlphaBlend", "Blend", { shadowMode: "None" }],
            ],
            [
                ["G.vbuffer", "Light.vbuffer"],
                ["G.viewW", "Light.viewW"],
                ["Light.color", "Blend.color"],
                ["G.depth", "Blend.depth"],
            ],
            ["Blend.dst"],
            kSize,
            kSize,
        );
        graph.execute(device.renderContext);
        const dst = await readOutput(device, graph, "Blend.dst");
        return [dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!];
    };

    const front = await renderSide(1, 1);
    const back = await renderSide(-1, -1);
    expectEq(luminance(front) > 0.2, true, `front metallic BLEND quad is lit (${front})`);
    expectEq(
        Math.abs(luminance(back) - luminance(front)) <= 1e-3 + 1e-3 * luminance(front),
        true,
        `consistent back-face BLEND quad (${back}) shades identically to front (${front})`,
    );
});

gpuTest("A189ForwardAlphaBlend.mirroredInstanceFrontAndBackFaces", async ({ device }) => {
    // glTF scene with scale = [-1, 1, 1] (negative determinant) vs [1, 1, 1], viewed from +Z (front) and -Z (back).
    const pos = Float32Array.from([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
    const nrm = Float32Array.from([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const idx = Uint32Array.from([0, 1, 2, 0, 2, 3]);
    const chunks = [new Uint8Array(pos.buffer), new Uint8Array(nrm.buffer), new Uint8Array(idx.buffer)];
    const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    let total = 0;
    for (const c of chunks) {
        views.push({ buffer: 0, byteOffset: total, byteLength: c.byteLength });
        total += (c.byteLength + 3) & ~3;
    }
    const bin = new Uint8Array(total);
    chunks.forEach((c, i) => bin.set(c, views[i]!.byteOffset));
    let rawBin = "";
    for (const byte of bin) rawBin += String.fromCharCode(byte);
    const b64 = btoa(rawBin);

    const renderMirrored = async (sx: 1 | -1, camSide: 1 | -1): Promise<number> => {
        const doc = {
            asset: { version: "2.0" },
            scene: 0,
            scenes: [{ nodes: [0] }],
            nodes: [{ mesh: 0, scale: [sx, 1, 1] }],
            meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] }],
            materials: [
                {
                    alphaMode: "BLEND",
                    doubleSided: true,
                    pbrMetallicRoughness: { baseColorFactor: [0.85, 0.85, 0.85, 0.85], metallicFactor: 1, roughnessFactor: 0.45 },
                },
            ],
            accessors: [
                { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
                { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
                { bufferView: 2, componentType: 5125, count: 6, type: "SCALAR" },
            ],
            bufferViews: views,
            buffers: [{ byteLength: total, uri: `data:application/octet-stream;base64,${b64}` }],
        };
        const scene = await GltfImporter.importFromBytes(device, new TextEncoder().encode(JSON.stringify(doc)));
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([2, 2.5, 3, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 2.5 * camSide));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);

        const g = new RenderGraph(device, "a189_mirrored_blend");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", skyLighting: "Off", envBackground: false })), "DL");
        g.addPass(createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", useAnalyticLights: false, skyLighting: "SH" })), "Blend");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("DL.color", "Blend.color");
        g.addEdge("GB.depth", "Blend.depth");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dst = await read(device, g.getOutput("Blend.dst") as Texture);
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    const unmirroredFront = await renderMirrored(1, 1);
    const mirroredFront = await renderMirrored(-1, 1);
    const mirroredBack = await renderMirrored(-1, -1);
    expectEq(unmirroredFront > 1.0, true, `unmirrored front is lit (${unmirroredFront})`);
    expectEq(Math.abs(mirroredFront - unmirroredFront) < 1e-3, true, `mirrored front (${mirroredFront}) matches unmirrored (${unmirroredFront})`);
    expectEq(Math.abs(mirroredBack - unmirroredFront) < 1e-3, true, `mirrored back (${mirroredBack}) matches unmirrored (${unmirroredFront})`);
});

gpuTest("A189ForwardAlphaBlend.twoSidedSortPreventsBackFaceOverwrite", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: {
                    baseColorFactor: [0.85, 0.85, 0.85, 0.95],
                    metallicFactor: 1.0,
                    roughnessFactor: 0.35,
                },
            },
        ],
        [],
        manager,
    );

    const frontN = new float3(0, 0.6, 0.8);
    const backN = new float3(0, 0.6, -0.8);
    const mesh = {
        materialID: 0,
        vertices: [
            { position: new float3(-1, -1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
            { position: new float3(1, -1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
            { position: new float3(1, 1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 1) },
            { position: new float3(-1, 1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
            { position: new float3(-1, -1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
            { position: new float3(1, -1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
            { position: new float3(1, 1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 1) },
            { position: new float3(-1, 1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
        ],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]),
    };

    const sun = { type: LightType.Directional, dirW: new float3(0, -0.8, -0.6), intensity: new float3(6, 6, 6) };
    const scene = new Scene(device, [mesh], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const runSort = async (twoSidedSort: boolean): Promise<number> => {
        const graph = buildGraph(
            device,
            scene,
            [
                ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None", skyLighting: "Off", envBackground: false }],
                ["ForwardAlphaBlend", "Blend", { shadowMode: "None", skyLighting: "Off", twoSidedSort }],
            ],
            [
                ["G.vbuffer", "Light.vbuffer"],
                ["G.viewW", "Light.viewW"],
                ["Light.color", "Blend.color"],
                ["G.depth", "Blend.depth"],
            ],
            ["Blend.dst"],
            kSize,
            kSize,
        );
        graph.execute(device.renderContext);
        const dst = await readOutput(device, graph, "Blend.dst");
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    const sortedLum = await runSort(true);
    const unsortedLum = await runSort(false);
    expectEq(sortedLum > 0.3, true, `twoSidedSort=true preserves bright front surface (${sortedLum})`);
    expectEq(sortedLum > unsortedLum * 2, true, `twoSidedSort=true (${sortedLum}) prevents dark underside overwrite (${unsortedLum})`);
});

gpuTest("A189ForwardAlphaBlend.envSpecularOcclusionBlocksIndoorSky", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                name: "dark_roof",
                alphaMode: "OPAQUE",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.02, 0.02, 0.02, 1], metallicFactor: 0, roughnessFactor: 1 },
            },
            {
                name: "plate_decal",
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.8, 0.95, 0.85, 0.9], metallicFactor: 1.0, roughnessFactor: 0.5 },
            },
        ],
        [],
        manager,
    );

    const horizontal = (y: number, half: number, matId: number) => ({
        materialID: matId,
        vertices: [
            new float3(-half, y, half),
            new float3(half, y, half),
            new float3(half, y, -half),
            new float3(-half, y, -half),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });

    const scene = new Scene(device, [horizontal(1.5, 8, 0), horizontal(0, 1.5, 1)], materials, [], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([80, 90, 110, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0.8, 2.0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const runBlend = async (props: Record<string, PropertyValue>): Promise<number> => {
        const g = new RenderGraph(device, "a189_blend_env_occ");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(
            createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", skyLighting: "Off", envBackground: false })),
            "DL",
        );
        g.addPass(
            createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", useAnalyticLights: false, skyLighting: "SH", ...props })),
            "Blend",
        );
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("DL.color", "Blend.color");
        g.addEdge("GB.depth", "Blend.depth");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dst = await read(device, g.getOutput("Blend.dst") as Texture);
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    const occAuto = await runBlend({ envSpecularOcclusion: "Auto" });
    const occOff = await runBlend({ envSpecularOcclusion: "Off" });
    const occCutoffLow = await runBlend({ envSpecularOcclusion: "On", envSpecularOcclusionMaxRoughness: 0.2, envSpecularOcclusionFade: false });
    const occFadeOn = await runBlend({ envSpecularOcclusion: "On", envSpecularOcclusionMaxRoughness: 0.6, envSpecularOcclusionFade: true });

    expectEq(occOff > 40, true, `unoccluded BLEND decal leaks bright sky (${occOff})`);
    expectEq(occAuto < 1e-3, true, `envSpecularOcclusion=Auto blocks indoor roof sky leak (${occAuto})`);
    expectEq(Math.abs(occCutoffLow - occOff) < 1e-3, true, `maxRoughness=0.2 < 0.5 disables mirror occlusion (${occCutoffLow})`);
    expectEq(occFadeOn > 1 && occFadeOn < occOff - 1, true, `envSpecularOcclusionFade=true partially fades occlusion (${occFadeOn})`);
});

gpuTest("A189ForwardAlphaBlend.skyVisibilityEdgeAndMissingEdgeThrow", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                name: "ceramic_base",
                alphaMode: "OPAQUE",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.05, 0.05, 0.05, 1], metallicFactor: 0, roughnessFactor: 1 },
            },
            {
                name: "dark_roof",
                alphaMode: "OPAQUE",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.01, 0.01, 0.01, 1], metallicFactor: 0, roughnessFactor: 1 },
            },
            {
                name: "plate_decal",
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.8, 0.95, 0.85, 0.5], metallicFactor: 0.0, roughnessFactor: 0.55 },
            },
        ],
        [],
        manager,
    );

    const horizontal = (y: number, half: number, matId: number) => ({
        materialID: matId,
        vertices: [
            new float3(-half, y, half),
            new float3(half, y, half),
            new float3(half, y, -half),
            new float3(-half, y, -half),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });

    const runWithSkyVisEdge = async (
        withRoof: boolean,
        blendSkyLighting: "SkyVisibility" | "Off" = "SkyVisibility",
    ): Promise<number> => {
        const meshes = withRoof
            ? [horizontal(0, 3, 0), horizontal(1.5, 100, 1), horizontal(0.01, 1.5, 2)]
            : [horizontal(0, 3, 0), horizontal(0.01, 1.5, 2)];
        const scene = new Scene(device, meshes, materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([60, 70, 80, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0.8, 2.0));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);

        const g = new RenderGraph(device, "a189_skyvis_edge");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(createPass(device, "SkyVisibility", new Properties({ brdf: "LambertGGX" })), "SkyVis");
        g.addPass(
            createPass(device, "DeferredLighting", new Properties({ brdf: "LambertGGX", shadowMode: "None", skyLighting: "SkyVisibility", envBackground: false })),
            "DL",
        );
        g.addPass(
            createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", useAnalyticLights: false, skyLighting: blendSkyLighting })),
            "Blend",
        );
        g.addEdge("GB.vbuffer", "SkyVis.vbuffer");
        g.addEdge("GB.viewW", "SkyVis.viewW");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("SkyVis.skyIndirect", "DL.skyIndirect");
        if (blendSkyLighting === "SkyVisibility") {
            g.addEdge("SkyVis.skyIndirect", "Blend.skyIndirect");
        }
        g.addEdge("DL.color", "Blend.color");
        g.addEdge("GB.depth", "Blend.depth");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dst = await read(device, g.getOutput("Blend.dst") as Texture);
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    // 1. Missing skyIndirect edge with skyLighting: "SkyVisibility" must throw on compile.
    let threwMissingEdge = false;
    try {
        const scene = new Scene(device, [horizontal(0, 1.5, 2)], materials, [], manager);
        const gBad = new RenderGraph(device, "a189_missing_skyvis_edge");
        gBad.onResize(kSize, kSize);
        gBad.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        gBad.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", skyLighting: "Off" })), "DL");
        gBad.addPass(createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", skyLighting: "SkyVisibility" })), "Blend");
        gBad.addEdge("GB.vbuffer", "DL.vbuffer");
        gBad.addEdge("DL.color", "Blend.color");
        gBad.addEdge("GB.depth", "Blend.depth");
        gBad.markOutput("Blend.dst");
        gBad.setScene(scene);
        gBad.execute(device.renderContext);
    } catch (e) {
        threwMissingEdge = /skyLighting 'SkyVisibility' requires a connected 'skyIndirect' edge/i.test(String(e));
    }
    expectEq(threwMissingEdge, true, "ForwardAlphaBlend throws when skyLighting='SkyVisibility' lacks SkyVis->Blend edge");

    // 2. With SkyVis.skyIndirect -> Blend.skyIndirect wired: open sky lights the BLEND decal, indoor ceiling occludes it.
    const openSky = await runWithSkyVisEdge(false, "SkyVisibility");
    const openSkyBlendOff = await runWithSkyVisEdge(false, "Off");
    const roofedSky = await runWithSkyVisEdge(true, "SkyVisibility");
    expectEq(openSky > openSkyBlendOff + 10, true, `SkyVis->Blend illuminates BLEND decal under open sky (${openSky} vs Off=${openSkyBlendOff})`);
    expectEq(roofedSky < 0.5, true, `SkyVis->Blend occludes BLEND diffuse+specular sky under ceiling (${roofedSky})`);
});

gpuTest("A189ForwardAlphaBlend.effectiveOpaqueBlendPopulatesGBuffer", async ({ device }) => {
    const canvas = new OffscreenCanvas(2, 2);
    const ctx2d = canvas.getContext("2d")!;
    ctx2d.fillStyle = "rgba(205, 208, 200, 1)";
    ctx2d.fillRect(0, 0, 2, 2);
    const pngOpaque = new Uint8Array(await (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer());

    const pos = Float32Array.from([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
    const nrm = Float32Array.from([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const uv = Float32Array.from([0, 0, 1, 0, 1, 1, 0, 1]);
    const idx = Uint32Array.from([0, 1, 2, 0, 2, 3]);

    const chunks = [
        new Uint8Array(pos.buffer),
        new Uint8Array(nrm.buffer),
        new Uint8Array(uv.buffer),
        new Uint8Array(idx.buffer),
        pngOpaque,
    ];
    const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    let total = 0;
    for (const c of chunks) {
        const padded = (c.byteLength + 3) & ~3;
        views.push({ buffer: 0, byteOffset: total, byteLength: c.byteLength });
        total += padded;
    }
    const bin = new Uint8Array(total);
    chunks.forEach((c, i) => bin.set(c, views[i]!.byteOffset));
    let rawBin = "";
    for (const byte of bin) rawBin += String.fromCharCode(byte);
    const b64 = btoa(rawBin);

    const doc = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        meshes: [
            {
                primitives: [
                    {
                        attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 },
                        indices: 3,
                        material: 0,
                    },
                ],
            },
        ],
        materials: [
            {
                name: "BistroStyleOpaqueBlend",
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: {
                    baseColorFactor: [0.8, 0.8, 0.8, 1],
                    baseColorTexture: { index: 0 },
                    metallicFactor: 1,
                    roughnessFactor: 0.5,
                },
            },
        ],
        textures: [{ source: 0 }],
        images: [{ bufferView: 4, mimeType: "image/png" }],
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 3, componentType: 5125, count: 6, type: "SCALAR" },
        ],
        bufferViews: views,
        buffers: [{ byteLength: total, uri: `data:application/octet-stream;base64,${b64}` }],
    };

    const scene = await GltfImporter.importFromBytes(device, new TextEncoder().encode(JSON.stringify(doc)));
    expectEq(scene.hasAlphaBlend(), false, "all-255 alphaMode BLEND material is demoted to opaque");
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const g = new RenderGraph(device, "a189_gbuf_opaque_blend");
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    g.markOutput("GB.normW");
    g.setScene(scene);
    g.execute(device.renderContext);
    const norm = await read(device, g.getOutput("GB.normW") as Texture);
    expectEq(norm[kCenter + 2]! > 0.99, true, `GBufferRaster.normW populated at center (nz=${norm[kCenter + 2]})`);
});
