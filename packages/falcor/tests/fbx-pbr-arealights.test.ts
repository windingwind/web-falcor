/** CPU unit tests for A216 Fix 1: FbxImporter/Assimp OBJ-MTL PBR, FBX PBR, and aiLightSource_AREA -> LightType.Rect. */
import { describe, expect, it } from "vitest";
import {
    aiTextureType,
    buildAssimpLights,
    buildAssimpMaterialDesc,
    hasAssimpPbrProperties,
    type AiLight,
} from "../src/Scene/Importer/FbxImporter.js";
import { ShadingModel, TextureHandleMode, packTextureHandle } from "../src/Scene/Material/MaterialData.js";
import { LightType, packLights } from "../src/Scene/SceneData.js";
import { float4x4, matrixFromTranslation } from "../src/Utils/Math/Matrix.js";
import { float3 } from "../src/Utils/Math/Vector.js";

const prop = (key: string, value: unknown, semantic = 0, index = 0, type = 1) => ({ key, semantic, index, type, value });
const tex = (aiType: number, file: string) => prop("$tex.file", file, aiType, 0, 3);

describe("A216 Fix 1: OBJ/MTL PBR & FBX PBR material mapping", () => {
    const makeLoaders = () => {
        const loaded: { file: string; srgb: boolean; id: number }[] = [];
        const packed: { rough?: string; metal?: string; id: number }[] = [];
        let nextId = 1;
        return {
            loaded,
            packed,
            loadSlotTexture: async (file: string, srgb: boolean) => {
                const id = nextId++;
                loaded.push({ file, srgb, id });
                return id;
            },
            packMetalRoughFiles: async (rough?: string, metal?: string) => {
                const id = nextId++;
                packed.push({ rough, metal, id });
                return id;
            },
        };
    };

    it("keeps classic Phong OBJ/MTL in SpecGloss mode (backward compatible)", async () => {
        const mat = {
            properties: [
                prop("?mat.name", "ClassicPhong", 0, 0, 3),
                prop("$clr.diffuse", [0.6, 0.4, 0.2]),
                prop("$clr.specular", [0.04, 0.04, 0.04]),
                prop("$mat.shininess", 30),
                prop("$mat.anisotropyFactor", 0), // Assimp 5.2.5 always emits 0 on classic Phong OBJ materials
                tex(aiTextureType.DIFFUSE, "albedo.png"),
            ],
        };
        expect(hasAssimpPbrProperties(mat, true)).toBe(false);
        const l = makeLoaders();
        const { desc } = await buildAssimpMaterialDesc(mat, true, ShadingModel.SpecGloss, false, l.loadSlotTexture, l.packMetalRoughFiles);
        expect(desc.basic.shadingModel).toBe(ShadingModel.SpecGloss);
        expect(desc.basic.specular!.x).toBeCloseTo(0.04, 6);
        expect(desc.basic.specular!.w).toBeCloseTo(0.75, 6); // 1 - sqrt(2/32)
        expect(desc.basic.applyBaseColorFactor).toBeUndefined();
    });

    it("maps Wavefront OBJ/MTL PBR extensions (Pr/Pm/Ke/Ni/Tf/Pc/Pcr/Ps/norm/map_Pr/map_Pm/map_ao) to MetalRough", async () => {
        const mat = {
            properties: [
                prop("?mat.name", "PbrMetal", 0, 0, 3),
                prop("$clr.diffuse", [0.9, 0.7, 0.2]),
                prop("$mat.roughnessFactor", 0.35),
                prop("$mat.metallicFactor", 0.9),
                prop("$clr.emissive", [0, 0, 0]),
                prop("$mat.refracti", 1.45),
                prop("$mat.opacity", 0.4),
                prop("$clr.transparent", [0.2, 0.8, 0.9]),
                prop("$mat.clearcoatFactor", 0.6),
                prop("$mat.clearcoatRoughnessFactor", 0.15),
                prop("$mat.sheenFactor", 0.3),
                tex(aiTextureType.DIFFUSE, "base.png"),
                tex(aiTextureType.DIFFUSE_ROUGHNESS, "rough.png"),
                tex(aiTextureType.METALNESS, "metal.png"),
                tex(aiTextureType.EMISSIVE, "emit.png"),
                tex(aiTextureType.NORMALS, "normal.png"),
                tex(aiTextureType.AMBIENT_OCCLUSION, "ao.png"),
            ],
        };
        expect(hasAssimpPbrProperties(mat, true)).toBe(true);
        const l = makeLoaders();
        const { desc } = await buildAssimpMaterialDesc(mat, true, ShadingModel.SpecGloss, false, l.loadSlotTexture, l.packMetalRoughFiles);
        expect(desc.basic.shadingModel).toBe(ShadingModel.MetalRough);
        expect(desc.basic.specular!.y).toBeCloseTo(0.35, 6);
        expect(desc.basic.specular!.z).toBeCloseTo(0.9, 6);
        expect(desc.basic.applyBaseColorFactor).toBe(true);
        expect(desc.basic.applyMetalRoughFactors).toBe(true);
        expect(desc.basic.applyEmissiveFactor).toBe(true);
        // map_Ke with Ke=[0,0,0] defaults emissive factor to [1,1,1]
        expect([desc.basic.emissive!.x, desc.basic.emissive!.y, desc.basic.emissive!.z]).toEqual([1, 1, 1]);
        expect(desc.header?.emissive).toBe(true);
        expect(desc.header?.ior).toBeCloseTo(1.45, 6);
        expect(desc.basic.specularTransmission).toBeCloseTo(0.6, 6);
        expect([desc.basic.transmission!.x, desc.basic.transmission!.y, desc.basic.transmission!.z]).toEqual([0.2, 0.8, 0.9]);
        expect(desc.extension?.clearcoat).toEqual({ factor: 0.6, roughness: 0.15 });
        expect(desc.extension?.sheen?.color).toEqual([0.3, 0.3, 0.3]);
        expect(desc.extension?.occlusion?.strength).toBe(1);
        expect(desc.extension?.occlusion?.texture).toBe(packTextureHandle(TextureHandleMode.Texture, l.loaded.find((x) => x.file === "ao.png")!.id));
        expect(l.packed).toEqual([{ rough: "rough.png", metal: "metal.png", id: expect.any(Number) }]);
    });

    it("maps FBX PBR properties ($clr.base, BASE_COLOR, NORMAL_CAMERA, EMISSION_COLOR, transmissionFactor) while leaving legacy FBX unchanged", async () => {
        const fbxPbr = {
            properties: [
                prop("?mat.name", "FbxStingray", 0, 0, 3),
                prop("$clr.diffuse", [0.1, 0.1, 0.1]),
                prop("$clr.base", [0.8, 0.2, 0.1]),
                prop("$mat.roughnessFactor", 0.2),
                prop("$mat.metallicFactor", 0.0),
                prop("$mat.transmissionFactor", 0.85),
                tex(aiTextureType.DIFFUSE, "old_diff.png"),
                tex(aiTextureType.BASE_COLOR, "pbr_base.png"),
                tex(aiTextureType.NORMAL_CAMERA, "pbr_norm.png"),
                tex(aiTextureType.EMISSION_COLOR, "pbr_emit.png"),
            ],
        };
        const l = makeLoaders();
        const { desc } = await buildAssimpMaterialDesc(fbxPbr, false, ShadingModel.MetalRough, false, l.loadSlotTexture, l.packMetalRoughFiles);
        expect(desc.basic.shadingModel).toBe(ShadingModel.MetalRough);
        expect([desc.basic.baseColor!.x, desc.basic.baseColor!.y, desc.basic.baseColor!.z]).toEqual([0.8, 0.2, 0.1]);
        expect(desc.basic.specular!.y).toBeCloseTo(0.2, 6);
        expect(desc.basic.specular!.z).toBeCloseTo(0.0, 6);
        expect(desc.basic.specularTransmission).toBeCloseTo(0.85, 6);
        expect(desc.header?.thinSurface).toBe(true);
        expect(l.loaded.map((x) => x.file)).toEqual(["pbr_base.png", "pbr_emit.png", "pbr_norm.png"]);

        // Legacy ORCA FBX material (no PBR keys/textures) stays untouched
        const legacyFbx = {
            properties: [
                prop("?mat.name", "OrcaBrick", 0, 0, 3),
                prop("$clr.diffuse", [0.5, 0.5, 0.5]),
                prop("$clr.specular", [0, 0.8, 0.1]),
                tex(aiTextureType.DIFFUSE, "brick_d.dds"),
                tex(aiTextureType.SPECULAR, "brick_s.dds"),
            ],
        };
        expect(hasAssimpPbrProperties(legacyFbx, false)).toBe(false);
    });
});

describe("A216 Fix 1: Assimp area lights (aiLightSource_AREA -> LightType.Rect)", () => {
    it("maps aiLightSource_AREA with nodeWorld, direction, up, and size to LightType.Rect with exact surface area", () => {
        const aiLights: AiLight[] = [
            {
                name: "CeilingPanel",
                type: 5,
                diffusecolor: [10, 8, 6],
                position: [0, 0, 0],
                direction: [0, -1, 0],
                up: [0, 0, 1],
                size: [4, 2],
            },
            {
                name: "UnsupportedAmbient",
                type: 4,
                diffusecolor: [1, 1, 1],
            },
        ];
        const world = new Map<string, float4x4>([["CeilingPanel", matrixFromTranslation(new float3(1, 5, -2))]]);
        const lights = buildAssimpLights(aiLights, world, true);
        expect(lights).toHaveLength(1);
        const rect = lights[0]!;
        expect(rect.type).toBe(LightType.Rect);
        expect(rect.name).toBe("CeilingPanel");
        expect([rect.posW!.x, rect.posW!.y, rect.posW!.z]).toEqual([1, 5, -2]);
        expect([rect.dirW!.x, rect.dirW!.y, rect.dirW!.z]).toEqual([0, -1, 0]);
        expect([rect.intensity.x, rect.intensity.y, rect.intensity.z]).toEqual([10, 8, 6]);
        // Pack through SceneData.packLights and verify surfaceArea == width * height == 8.0
        const packed = packLights([rect]);
        const dv = new DataView(packed);
        const surfaceArea = dv.getFloat32(76, true);
        expect(surfaceArea).toBeCloseTo(8.0, 5);
    });
});
