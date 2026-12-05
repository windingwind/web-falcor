/** Actual browser bitmap conversion, material packing and geometry alpha tests. */
import { encode } from "fast-png";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { LightType, Scene, TextureManager, float2, float3, float4 } from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

// The packed handle reserves its low 29 bits for the texture-manager index.
const kTextureIDMask = 0x1fffffff;

/** One opaque plane with standard tangent/UV orientation, viewed from +Z. */
function panel() {
    return {
        materialID: 0,
        vertices: [new float3(-1, -1, 0), new float3(1, -1, 0), new float3(1, 1, 0), new float3(-1, 1, 0)].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

gpuTest("GltfMaterialTextures.rolesFactorsAndIgnoredAlpha", async ({ device }) => {
    // Transparent source alpha must not erase the RGB used by normal/MR/emission.
    const texture = await decodeGltfTextureImage(
        new Blob([new Uint8Array(encode({ width: 1, height: 1, channels: 4, depth: 8, data: new Uint8Array([255, 128, 240, 0]) }))]),
    );
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                pbrMetallicRoughness: {
                    baseColorTexture: { index: 0 },
                    baseColorFactor: [0.5, 1, 1, 1],
                    metallicRoughnessTexture: { index: 0 },
                    roughnessFactor: 0.5,
                    metallicFactor: 0.25,
                },
                normalTexture: { index: 0, scale: 0 },
                emissiveTexture: { index: 0 },
                emissiveFactor: [0.5, 1, 1],
            },
        ],
        [texture],
        manager,
    );
    const basic = materials[0]!.basic!;
    expectEq(manager.getSource(basic.texBaseColor! & kTextureIDMask)!.srgb, true, "base color is sRGB");
    expectEq(manager.getSource(basic.texEmissive! & kTextureIDMask)!.srgb, true, "emission is sRGB");
    expectEq(manager.getSource(basic.texSpecular! & kTextureIDMask)!.srgb, false, "metal/rough is linear");
    expectEq(manager.getSource(basic.texNormalMap! & kTextureIDMask)!.srgb, false, "normal data is linear");
    await manager.prepareLinearPixels(device, [basic.texSpecular! & kTextureIDMask, basic.texEmissive! & kTextureIDMask]);
    const rough = manager.readLinearPixels(basic.texSpecular! & kTextureIDMask)!;
    expectEq(Math.abs(rough.rgb[1]! - 128 / 255) < 1e-5, true, "roughness texture stays unfactored in linear space (shader applies roughnessFactor)");
    expectEq(Math.abs(rough.rgb[2]! - 240 / 255) < 1e-5, true, "metallic blue channel is preserved unfactored behind ignored alpha");
    expectEq(basic.applyMetalRoughFactors, true, "metal/rough shader-constant multiplier flag is set");
    const scene = new Scene(device, [panel()], materials, [], manager);
    scene.camera.setPosition(new float3(0, 0, 5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity", "G.emissive", "G.specRough", "G.normW"], 64, 64);
    graph.execute(device.renderContext);
    const emission = await readOutput(device, graph, "G.emissive");
    const center = (32 * 64 + 32) * 4;
    expectEq(Math.abs(emission[center]! - 0.5) < 0.01, true, "emission texture and color factor reach the real material shader");
    const packedMaterial = await readOutput(device, graph, "G.specRough");
    expectEq(Math.abs(packedMaterial[center + 3]! - 64 / 255) < 0.01, true, "roughness map reaches the actual material shader");
    const worldNormal = await readOutput(device, graph, "G.normW");
    expectEq(worldNormal[center + 2]! > 0.99, true, "normal scale zero leaves the rendered normal facing +Z");
    expectEq(materials[0]!.extension?.normalScale, 0, "normal scale zero is carried as a shader constant, not baked into 8-bit pixels");
});

gpuTest("GltfMaterialTextures.maskDiscardsGeometry", async ({ device }) => {
    const manager = new TextureManager();
    const texture = await decodeGltfTextureImage(
        new Blob([
            new Uint8Array(
                encode({ width: 2, height: 1, channels: 4, depth: 8, data: new Uint8Array([255, 255, 255, 0, 255, 255, 255, 255]) }),
            ),
        ]),
    );
    const materials = await buildGltfMaterials(
        [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0 }, alphaMode: "MASK", alphaCutoff: 0.5 }],
        [texture],
        manager,
    );
    const scene = new Scene(device, [panel()], materials, [], manager);
    scene.camera.setPosition(new float3(0, 0, 5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [], [], ["G.posW"], 64, 64);
    graph.execute(device.renderContext);
    const position = await readOutput(device, graph, "G.posW");
    let left = 0,
        right = 0;
    for (let pixel = 0; pixel < 64 * 64; pixel++) {
        if (position[pixel * 4 + 3] === 0) continue;
        if (pixel % 64 < 32) left++;
        else right++;
    }
    expectEq(
        Math.min(left, right) < Math.max(left, right) * 0.1 && Math.max(left, right) > 100,
        true,
        "alpha cutout removes half the actual surface",
    );
});

gpuTest("GltfMaterialTextures.normalMapChangesActualLighting", async ({ device }) => {
    const texture = await decodeGltfTextureImage(
        new Blob([new Uint8Array(encode({ width: 1, height: 1, channels: 4, depth: 8, data: new Uint8Array([255, 128, 240, 0]) }))]),
    );
    // A frontal directional light has a known response: tilting +Z away from it
    // must lower diffuse lighting. GBuffer.normW alone is geometric, so it cannot
    // establish that the material actually sampled its normal map.
    const renderNormalScale = async (scale: number): Promise<number> => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials(
            [
                {
                    pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 },
                    normalTexture: { index: 0, scale },
                },
            ],
            [texture],
            manager,
        );
        const scene = new Scene(
            device,
            [panel()],
            materials,
            [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(3, 3, 3) }],
            manager,
        );
        scene.camera.setPosition(new float3(0, 0, 5));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(
            device,
            scene,
            [["DeferredLighting", "Lighting", { brdf: "Material", shadowMode: "None", envLighting: false, emissive: false }]],
            [
                ["G.vbuffer", "Lighting.vbuffer"],
                ["G.viewW", "Lighting.viewW"],
            ],
            ["Lighting.color"],
            64,
            64,
        );
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Lighting.color");
        return color[(32 * 64 + 32) * 4]!;
    };
    const flat = await renderNormalScale(0);
    const tilted = await renderNormalScale(1);
    expectEq(flat > 0.1 && tilted > flat * 0.3 && tilted < flat * 0.9, true, "mapped normal changes the actual material-light response");
});
