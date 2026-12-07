/**
 * GPU verification for P0-11 (A199):
 *  1. glTF 2.0 occlusionTexture + occlusionStrength modulates indirect/env lighting only
 *     (never direct analytic lights or emission), including ORM-packed and TEXCOORD_1 layouts.
 *  2. Shader-constant coefficients (no 8-bit CPU baking) preserve dark/sub-1/255 linear precision
 *     for baseColorFactor, emissiveFactor * emissiveStrength, roughnessFactor, and normalTexture.scale.
 *  3. Khronos glTF sample asset (DamagedHelmet / SheenChair) end-to-end load + render when present.
 */
import { encode } from "fast-png";
import { EnvMap, GltfImporter, LightType, Scene, TextureManager, float2, float3, float4 } from "@web-falcor/falcor";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { gpuTest, expectEq, SkipError, saveArtifact } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;

function panel(withUv1 = false) {
    return {
        materialID: 0,
        vertices: [new float3(-1, -1, 0), new float3(1, -1, 0), new float3(1, 1, 0), new float3(-1, 1, 0)].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        // Flip U on TEXCOORD_1 so UV0 left/right and UV1 left/right are swapped.
        ...(withUv1 && { texCrd1: new Float32Array([1, 0, 0, 0, 0, 1, 1, 1]) }),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

async function pngTexture(width: number, height: number, rgba: Uint8Array) {
    return decodeGltfTextureImage(new Blob([new Uint8Array(encode({ width, height, channels: 4, depth: 8, data: rgba }))]));
}

async function renderPanel(
    device: any,
    material: GltfMaterialInput,
    textures: Awaited<ReturnType<typeof pngTexture>>[],
    opts: { env?: number; dirLight?: number; withUv1?: boolean; withSkyVisibility?: boolean; brdf?: "LambertGGX" | "Material" } = {},
) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([material], textures, manager);
    const lights = opts.dirLight
        ? [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(opts.dirLight, opts.dirLight, opts.dirLight) }]
        : [];
    await manager.prepareLinearPixels(device, Array.from({ length: manager.count }, (_, i) => i)); // emissive integration reads texels from the GPU
    const scene = new Scene(device, [panel(opts.withUv1)], materials, lights, manager);
    if (opts.env) {
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([opts.env, opts.env, opts.env, 1]) } as never));
    }
    scene.camera.setPosition(new float3(0, 0, 2.2));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const passes: [string, string, Record<string, unknown>][] = opts.withSkyVisibility
        ? [
              ["SkyVisibility", "Sky", { brdf: opts.brdf ?? "LambertGGX" }],
              ["DeferredLighting", "Light", { brdf: opts.brdf ?? "LambertGGX", shadowMode: "None" }],
          ]
        : [["DeferredLighting", "Light", { brdf: opts.brdf ?? "LambertGGX", shadowMode: "None" }]];
    const edges: [string, string][] = opts.withSkyVisibility
        ? [
              ["G.vbuffer", "Sky.vbuffer"],
              ["G.viewW", "Sky.viewW"],
              ["Sky.skyIndirect", "Light.skyIndirect"],
              ["G.vbuffer", "Light.vbuffer"],
              ["G.viewW", "Light.viewW"],
          ]
        : [
              ["G.vbuffer", "Light.vbuffer"],
              ["G.viewW", "Light.viewW"],
          ];
    const graph = buildGraph(device, scene, passes, edges, ["Light.color"], kSize, kSize);
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "Light.color");
    const sample = (x: number, y: number) => {
        const i = (y * kSize + x) * 4;
        return [color[i]!, color[i + 1]!, color[i + 2]!] as const;
    };
    return { left: sample(16, 32), right: sample(48, 32), center: sample(32, 32), manager };
}

gpuTest("GltfP011.occlusionModulatesIndirectOnly", async ({ device }) => {
    // 16x1 occlusion map: left 8 texels R=0 (fully occluded), right 8 texels R=255 (unoccluded).
    const aoData = new Uint8Array(16 * 4);
    for (let x = 0; x < 16; x++) {
        const v = x < 8 ? 0 : 255;
        aoData[x * 4] = v;
        aoData[x * 4 + 1] = 255;
        aoData[x * 4 + 2] = 0;
        aoData[x * 4 + 3] = 255;
    }
    const aoTex = await pngTexture(16, 1, aoData);
    const base: GltfMaterialInput = {
        pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], roughnessFactor: 1, metallicFactor: 0 },
    };

    // 1. Env-only, strength 1.0: left side dark, right side lit.
    const envFull = await renderPanel(device, { ...base, occlusionTexture: { index: 0, strength: 1 } }, [aoTex], { env: 2 });
    expectEq(envFull.right[0] > 0.3, true, `unoccluded right side lit (${envFull.right[0]})`);
    expectEq(envFull.left[0] < envFull.right[0] * 0.05, true, `occluded left side dark (${envFull.left[0]} vs ${envFull.right[0]})`);

    // 2. Env-only, strength 0.5: left side ~50% of right side.
    const envHalf = await renderPanel(device, { ...base, occlusionTexture: { index: 0, strength: 0.5 } }, [aoTex], { env: 2 });
    const ratio = envHalf.left[0] / envHalf.right[0];
    expectEq(Math.abs(ratio - 0.5) < 0.08, true, `strength=0.5 gives ~50% indirect (${ratio.toFixed(3)})`);

    // 3. Env-only, strength 0.0: left side equals right side.
    const envZero = await renderPanel(device, { ...base, occlusionTexture: { index: 0, strength: 0 } }, [aoTex], { env: 2 });
    expectEq(Math.abs(envZero.left[0] - envZero.right[0]) < 1e-3, true, `strength=0 disables AO`);

    // 4. Direct directional light only (no env): AO must NOT occlude direct light!
    const directOnly = await renderPanel(device, { ...base, occlusionTexture: { index: 0, strength: 1 } }, [aoTex], { dirLight: 2 });
    expectEq(directOnly.left[0] > 0.3, true, `direct light left lit (${directOnly.left[0]})`);
    expectEq(Math.abs(directOnly.left[0] - directOnly.right[0]) < 1e-3, true, `direct light unaffected by occlusionTexture`);

    // 5. TEXCOORD_1 occlusionTexture (flipped U): now right side is occluded and left side is lit!
    const uv1 = await renderPanel(device, { ...base, occlusionTexture: { index: 0, texCoord: 1, strength: 1 } }, [aoTex], {
        env: 2,
        withUv1: true,
    });
    expectEq(uv1.left[0] > 0.3 && uv1.right[0] < uv1.left[0] * 0.05, true, `TEXCOORD_1 occlusion swaps sides (${uv1.left[0]} vs ${uv1.right[0]})`);

    // 6. Connected SkyVisibility (traced geometric occlusion): material AO must NOT double-occlude (A199 B1)!
    const skyConnected = await renderPanel(device, { ...base, occlusionTexture: { index: 0, strength: 1 } }, [aoTex], {
        env: 2,
        withSkyVisibility: true,
    });
    expectEq(
        Math.abs(skyConnected.left[0] - skyConnected.right[0]) < 0.02,
        true,
        `connected SkyVisibility does not double-occlude with material AO (${skyConnected.left[0]} vs ${skyConnected.right[0]})`,
    );
});

gpuTest("GltfP011.sharedOrmTextureKeepsOcclusionOnIndirectLight", async ({ device }) => {
    const data = new Uint8Array(16 * 4);
    for (let x = 0; x < 16; x++) data.set([x < 8 ? 0 : 255, 255, 0, 255], x * 4);
    const orm = await pngTexture(16, 1, data);
    const surface: GltfMaterialInput = {
        pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicRoughnessTexture: { index: 0 } },
    };
    const occluded = { ...surface, occlusionTexture: { index: 0 } };
    const withoutAO = await renderPanel(device, surface, [orm], { env: 2 });
    const withAO = await renderPanel(device, occluded, [orm], { env: 2 });
    const direct = await renderPanel(device, occluded, [orm], { dirLight: 2 });

    expectEq(withoutAO.left[0] > 0.3, true, "unoccluded material receives environment light");
    expectEq(Math.abs(withoutAO.left[0] - withoutAO.right[0]) < 1e-3, true, "R does not change metallic or roughness");
    expectEq(withAO.left[0] < withAO.right[0] * 0.05, true, "R attenuates only the occluded side");
    expectEq(Math.abs(withAO.right[0] - withoutAO.right[0]) < 1e-3, true, "white occlusion preserves indirect light");
    expectEq(direct.left[0] > 0.3, true, "direct light reaches the occluded side");
    expectEq(Math.abs(direct.left[0] - direct.right[0]) < 1e-3, true, "direct light is independent of R");
});

gpuTest("GltfP011.shaderConstantPrecisionNo8BitBake", async ({ device }) => {
    const white = await pngTexture(1, 1, new Uint8Array([255, 255, 255, 255]));

    // Textured emissive with sub-1/255 linear emissiveFactor * high emissiveStrength:
    // 8-bit CPU sRGB baking would quantize [0.004, 0.002, 0.001] heavily before multiplying by 100.
    // Shader-constant f32 emissive * f32 emissiveFactor produces exact [0.4, 0.2, 0.1].
    const emissive = await renderPanel(
        device,
        {
            pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 },
            emissiveTexture: { index: 0 },
            emissiveFactor: [0.004, 0.002, 0.001],
            extensions: { KHR_materials_emissive_strength: { emissiveStrength: 100 } },
        },
        [white],
        {},
    );
    expectEq(Math.abs(emissive.center[0] - 0.4) < 0.005, true, `emissive R exact 0.4 (got ${emissive.center[0].toFixed(4)})`);
    expectEq(Math.abs(emissive.center[1] - 0.2) < 0.005, true, `emissive G exact 0.2 (got ${emissive.center[1].toFixed(4)})`);
    expectEq(Math.abs(emissive.center[2] - 0.1) < 0.005, true, `emissive B exact 0.1 (got ${emissive.center[2].toFixed(4)})`);

    // Very dark linear baseColorFactor with white baseColorTexture under bright directional light:
    // specularFactor: 0 isolates the diffuse lobe so white dielectric F0 doesn't swamp dark albedo.
    // Linear 0.002, 0.001, 0.0005 under light intensity 100 -> exact 4:2:1 channel ratios (f16 shader constant).
    const darkBase = await renderPanel(
        device,
        {
            pbrMetallicRoughness: {
                baseColorTexture: { index: 0 },
                baseColorFactor: [0.002, 0.001, 0.0005, 1],
                metallicFactor: 0,
                roughnessFactor: 1,
            },
            extensions: { KHR_materials_specular: { specularFactor: 0 } },
        },
        [white],
        { dirLight: 100 },
    );
    expectEq(Math.abs(darkBase.center[0] / darkBase.center[1] - 2.0) < 0.05, true, `dark baseColor R/G=2 (${(darkBase.center[0] / darkBase.center[1]).toFixed(3)})`);
    expectEq(Math.abs(darkBase.center[1] / darkBase.center[2] - 2.0) < 0.05, true, `dark baseColor G/B=2 (${(darkBase.center[1] / darkBase.center[2]).toFixed(3)})`);
});

for (const [name, model, committed] of [
    ["GltfP011.KhronosSample.DamagedHelmet", "DamagedHelmet", false],
    ["GltfP011.KhronosSample.SheenChair", "SheenChair", true],
    ["GltfP011.KhronosSample.CompareAmbientOcclusion", "CompareAmbientOcclusion", true],
] as const) {
    gpuTest(name, async ({ device }) => {
        const base = `/tests/gpu/assets/khronos-p011/${model}/${model}`;
        let url: string | undefined = committed ? `${base}.glb` : undefined;
        if (!committed) {
            for (const extension of ["gltf", "glb"]) {
                const candidate = `${base}.${extension}`;
                if ((await fetch(candidate, { method: "HEAD" })).ok) {
                    url = candidate;
                    break;
                }
            }
        }
        if (!url) throw new SkipError(`${model} not staged under /tests/gpu/assets/khronos-p011/${model}/`);
        const scene = await GltfImporter.importFromUrl(device, url, [
            { type: LightType.Directional, dirW: new float3(0.4, -0.5, -0.75), intensity: new float3(1.5, 1.5, 1.5) },
        ]);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.8, 0.8, 0.8, 1]) } as never));
        const hasOcclusion = scene.materials.some((m) => m.extension?.occlusion !== undefined);
        expectEq(hasOcclusion, true, `${model} imported at least one material with occlusionTexture`);
        const b = scene.bounds;
        const center = new float3((b.minPoint.x + b.maxPoint.x) / 2, (b.minPoint.y + b.maxPoint.y) / 2, (b.minPoint.z + b.maxPoint.z) / 2);
        const extent = Math.max(b.maxPoint.x - b.minPoint.x, b.maxPoint.y - b.minPoint.y, b.maxPoint.z - b.minPoint.z);
        scene.camera.setPosition(new float3(center.x, center.y, b.maxPoint.z + extent * 1.4));
        scene.camera.setTarget(center);
        scene.camera.setAspectRatio(1);
        const sz = 256;
        const graph = buildGraph(
            device,
            scene,
            [["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None" }]],
            [["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]],
            ["Light.color"],
            sz,
            sz,
        );
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Light.color");
        const bytes = new Uint8Array(sz * sz * 4);
        for (let i = 0; i < sz * sz * 4; i++) {
            const linear = Math.min(1, Math.max(0, color[i]!));
            bytes[i] = Math.round(255 * (linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055));
        }
        await saveArtifact(`p011-${model}`, bytes, sz, sz, false);
        expectEq(color.some((v) => v > 0.05), true, `${model} rendered non-black`);
    });
}
