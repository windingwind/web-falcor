/** CPU unit tests for A216 Fix 1: FbxImporter/Assimp OBJ-MTL PBR, FBX PBR, and aiLightSource_AREA -> LightType.Rect. */
import { describe, expect, it } from "vitest";
import {
    FbxImporter,
    aiTextureType,
    buildAssimpLights,
    buildAssimpMaterialDesc,
    hasAssimpPbrProperties,
    type AiLight,
} from "../src/Scene/Importer/FbxImporter.js";
import { ShadingModel, TextureHandleMode, packTextureHandle } from "../src/Scene/Material/MaterialData.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";
import { LightType, packLights } from "../src/Scene/SceneData.js";
import { float4x4, matrixFromScaling, matrixFromTranslation, mulMat } from "../src/Utils/Math/Matrix.js";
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

    it("keeps classic Phong OBJ/MTL in SpecGloss mode (even with norm or default anisotropyFactor=0)", async () => {
        const mat = {
            properties: [
                prop("?mat.name", "ClassicPhong", 0, 0, 3),
                prop("$clr.diffuse", [0.6, 0.4, 0.2]),
                prop("$clr.specular", [0.04, 0.04, 0.04]),
                prop("$mat.shininess", 30),
                prop("$mat.anisotropyFactor", 0), // Assimp 5.2.5 always emits 0 on classic Phong OBJ
                tex(aiTextureType.NORMALS, "normal.png"), // norm alone must NOT flip classic OBJ to MetalRough (R6)
            ],
        };
        expect(hasAssimpPbrProperties(mat, true)).toBe(false);
        const loaders = makeLoaders();
        const { desc } = await buildAssimpMaterialDesc(mat, true, ShadingModel.SpecGloss, false, loaders.loadSlotTexture, loaders.packMetalRoughFiles);
        expect(desc.basic.shadingModel).toBe(ShadingModel.SpecGloss);
        expect(desc.basic.specular?.w).toBeCloseTo(0.75, 5);
    });

    it("parses REAL assimp.wasm OBJ+MTL PBR output (Pr/Pm/Pc/Pcr/Ps/Ke/Ni/Tf/d) end-to-end without tautology", async () => {
        const enc = new TextEncoder();
        const obj = [
            "mtllib full_pbr.mtl",
            "v 0 0 0",
            "v 1 0 0",
            "v 0 1 0",
            "usemtl FullPBR",
            "f 1 2 3",
        ].join("\n");
        const mtl = [
            "newmtl FullPBR",
            "Kd 0.8 0.5 0.2",
            "Pr 0.3",
            "Pm 0.85",
            "Pc 0.6",
            "Pcr 0.15",
            "Ps 0.4 0.3 0.2",
            "Ke 0.1 0.2 0.3",
            "Ni 1.5",
            "Tf 0.9 0.8 0.7",
            "d 0.8",
        ].join("\n");
        const manager = new TextureManager();
        const parsed = await FbxImporter.parseToDescs(enc.encode(obj), "", manager, {
            fileName: "full_pbr.obj",
            extraFiles: [{ name: "full_pbr.mtl", bytes: enc.encode(mtl) }],
        });
        const mat = parsed.materials.find((m) => m.name === "FullPBR")!;
        expect(mat).toBeDefined();
        expect(mat.basic.shadingModel).toBe(ShadingModel.MetalRough);
        expect(mat.basic.specular?.y).toBeCloseTo(0.3, 5);
        expect(mat.basic.specular?.z).toBeCloseTo(0.85, 5);
        expect(mat.basic.emissive?.x).toBeCloseTo(0.1, 5);
        expect(mat.basic.specularTransmission).toBeCloseTo(0.2, 5);
        expect(mat.basic.transmission?.x).toBeCloseTo(0.9, 5);
        expect(mat.header?.ior).toBeCloseTo(1.5, 5);
        expect(mat.extension?.clearcoat?.factor).toBeCloseTo(0.6, 5);
        expect(mat.extension?.clearcoat?.roughness).toBeCloseTo(0.15, 5);
        expect(mat.extension?.sheen?.color).toEqual([
            expect.closeTo(0.4, 5),
            expect.closeTo(0.3, 5),
            expect.closeTo(0.2, 5),
        ]);
    });

    it("keeps legacy Phong FBX with Assimp-synthesized $mat.roughnessFactor and ReflectionFactor->METALNESS on legacy path (R6)", async () => {
        const legacyFbx = {
            properties: [
                prop("?mat.name", "LegacyPhongFbx", 0, 0, 3),
                prop("$clr.diffuse", [0.5, 0.5, 0.5]),
                prop("$clr.specular", [0.2, 0.2, 0.2]),
                prop("$mat.shininess", 32),
                // Assimp FBXConverter synthesizes these on Phong FBX, and unmapped $raw.* keys must NOT flip to MetalRough (F2):
                prop("$mat.roughnessFactor", 0.4343),
                prop("$raw.3dsMax|Parameters|base_color", [0.8, 0.2, 0.1]),
                prop("$raw.Maya|metalness", 1.0),
                tex(aiTextureType.METALNESS, "reflection_factor.dds"),
            ],
        };
        expect(hasAssimpPbrProperties(legacyFbx, false)).toBe(false);
        const loaders = makeLoaders();
        const { desc } = await buildAssimpMaterialDesc(legacyFbx, false, ShadingModel.MetalRough, false, loaders.loadSlotTexture, loaders.packMetalRoughFiles);
        expect(desc.basic.shadingModel).toBe(ShadingModel.MetalRough);
        expect(desc.basic.specular?.x).toBeCloseTo(0.2, 5);
        expect(desc.basic.specular?.w).toBe(32);
    });

    it("maps explicitly authored FBX PBR ($clr.base, $mat.transmission.factor, BASE_COLOR, NORMAL_CAMERA) to MetalRough", async () => {
        const fbxPbr = {
            properties: [
                prop("?mat.name", "StingrayGlass", 0, 0, 3),
                prop("$clr.base", [0.9, 0.95, 1.0]),
                prop("$mat.roughnessFactor", 0.08),
                prop("$mat.metallicFactor", 0.0),
                prop("$mat.transmission.factor", 0.9),
                prop("$mat.refracti", 1.52),
                tex(aiTextureType.BASE_COLOR, "glass_base.png"),
                tex(aiTextureType.NORMAL_CAMERA, "glass_norm.png"),
                tex(aiTextureType.EMISSION_COLOR, "glass_emit.png"),
                tex(aiTextureType.AMBIENT_OCCLUSION, "glass_ao.png"),
            ],
        };
        expect(hasAssimpPbrProperties(fbxPbr, false)).toBe(true);
        const loaders = makeLoaders();
        const { desc } = await buildAssimpMaterialDesc(fbxPbr, false, ShadingModel.MetalRough, false, loaders.loadSlotTexture, loaders.packMetalRoughFiles);
        expect(desc.basic.shadingModel).toBe(ShadingModel.MetalRough);
        expect(desc.basic.specularTransmission).toBeCloseTo(0.9, 5);
        expect(desc.header?.ior).toBeCloseTo(1.52, 5);
        expect(desc.header?.emissive).toBe(true);
        expect(desc.basic.emissive?.x).toBe(1);
        expect(desc.extension?.occlusion?.texture).toBe(packTextureHandle(TextureHandleMode.Texture, 4));
    });
});

describe("A216 Fix 1: Assimp area lights (aiLightSource_AREA -> LightType.Rect)", () => {
    it("maps aiLightSource_AREA with nodeWorld (incl. scale), direction, up, and size to LightType.Rect", () => {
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
        const world = new Map<string, float4x4>([
            ["CeilingPanel", mulMat(matrixFromTranslation(new float3(1, 5, -2)), matrixFromScaling(new float3(2, 1, 3)))],
        ]);
        const lights = buildAssimpLights(aiLights, world, false);
        expect(lights).toHaveLength(1);
        const rect = lights[0]!;
        expect(rect.type).toBe(LightType.Rect);
        expect(rect.name).toBe("CeilingPanel");
        expect([rect.posW!.x, rect.posW!.y, rect.posW!.z]).toEqual([1, 5, -2]);
        expect([rect.dirW!.x, rect.dirW!.y, rect.dirW!.z]).toEqual([0, -1, 0]);
        // World scale (2 along X, 3 along Z) scales 4x2 -> 8x6 = area 48.0
        const packed = packLights([rect]);
        const dv = new DataView(packed);
        expect(dv.getFloat32(76, true)).toBeCloseTo(48.0, 4);
    });

    it("throws RuntimeError when aiLightSource_AREA is missing valid positive size (R7/P9)", () => {
        const missingSize: AiLight[] = [{ name: "BadRect", type: 5, diffusecolor: [1, 1, 1], direction: [0, -1, 0] }];
        expect(() => buildAssimpLights(missingSize, new Map(), false)).toThrow(/missing valid positive size/);
        const zeroSize: AiLight[] = [{ name: "ZeroRect", type: 5, diffusecolor: [1, 1, 1], size: [0, 2] }];
        expect(() => buildAssimpLights(zeroSize, new Map(), false)).toThrow(/missing valid positive size/);
    });

    it("exercises mandatory _ai_light_blob export on the real rebuilt assimp.wasm via COLLADA light import (F1)", async () => {
        const dae = `<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_lights>
    <light id="Spot-light" name="Spot">
      <technique_common><spot><color>2 3 4</color><falloff_angle>45</falloff_angle></spot></technique_common>
    </light>
  </library_lights>
  <library_geometries>
    <geometry id="Tri">
      <mesh>
        <source id="pos"><float_array id="pos-a" count="9">0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor source="#pos-a" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
        <vertices id="v"><input semantic="POSITION" source="#pos"/></vertices>
        <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="SpotNode" name="Spot"><translate>1 2 3</translate><instance_light url="#Spot-light"/></node>
      <node id="TriNode" name="Tri"><instance_geometry url="#Tri"/></node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>`;
        const manager = new TextureManager();
        const parsed = await FbxImporter.parseToDescs(new TextEncoder().encode(dae), "", manager, { fileName: "spot.dae" });
        expect(parsed.lights).toHaveLength(1);
        expect(parsed.lights[0]!.type).toBe(LightType.Point);
        expect(parsed.lights[0]!.intensity.x).toBeCloseTo(2, 5);
    });
});
