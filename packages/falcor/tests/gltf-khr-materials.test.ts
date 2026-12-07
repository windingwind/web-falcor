/** glTF material extensions, checked against the material definitions of the Khronos sample models. */
import { describe, expect, it } from "vitest";
import samples from "./fixtures/khronos/materials.json" with { type: "json" };
import {
    buildGltfMaterials,
    convertGltfTexturePixels,
    getGltfMaterialUvTransform,
    getGltfTransmission,
    GltfTextureRole,
    hasEffectiveGltfAlphaBlend,
    planGltfMaterialUv,
    type GltfMaterialInput,
} from "../src/Scene/Importer/GltfMaterialTextures.js";
import { AlphaMode, MaterialType, packBasicMaterialBlob, packMaterialHeader } from "../src/Scene/Material/MaterialData.js";
import { float16ToFloat32 } from "../src/Utils/Math/Float16.js";
import { float3, float4 } from "../src/Utils/Math/Vector.js";
import {
    TextureSlot,
    kAnisotropySectionBytes,
    kAnisotropySectionOffset,
    kClearcoatSectionOffset,
    kDiffuseTransmissionSectionBytes,
    kDiffuseTransmissionSectionOffset,
    kDispersionSectionBytes,
    kDispersionSectionOffset,
    kIridescenceSectionBytes,
    kIridescenceSectionOffset,
    kMaterialExtensionDiffuseTransmission,
    kMaterialExtensionDispersion,
    kMaterialExtensionIridescence,
    kMaterialExtensionNormalScale,
    kMaterialExtensionOcclusion,
    kOcclusionSectionBytes,
    kOcclusionSectionOffset,
    kTextureSlotCount,
    packMaterialExtension,
    textureSlotAffine,
} from "../src/Scene/Material/MaterialExtension.js";
import { kBasicMaterialPackedBytes, kBasicMaterialSpareBytes } from "../src/Scene/Material/MaterialData.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";
import { optimizeMaterialTextures } from "../src/Scene/Material/MaterialOptimizer.js";
import { validateGltfExtensionsRequired } from "../src/Scene/Importer/GltfImporter.js";
import { SceneMaterial } from "../src/Scene/Material/SceneMaterial.js";

const build = (materials: readonly GltfMaterialInput[]) => buildGltfMaterials(materials, [], new TextureManager());
/** KHR_materials_transmission / volume / ior are always mapped (render-fix step 8). */
const buildWithTransmission = (materials: readonly GltfMaterialInput[], notes: Record<string, number> = {}) =>
    buildGltfMaterials(materials, [], new TextureManager(), false, notes);
/** KHR_materials_specular is always mapped (render-fix step 6). */
const buildWithSpecular = build;

describe("KHR_materials_unlit (UnlitTest)", () => {
    it("emits the base colour over a black, non-light BSDF", async () => {
        const [orange, blue] = await build(samples.UnlitTest as GltfMaterialInput[]);
        for (const [material, colour] of [[orange!, [1, 0.217637640824031, 0]], [blue!, [0, 0.217637640824031, 1]]] as const) {
            expect(material.header?.emissive).toBe(false);
            // No lobes: Schlick's grazing reflection would otherwise survive a zero reflectance.
            expect(material.header?.activeLobes).toBe(0);
            // Explicit unlit flag: consumers that need the base colour (PointCloudLayer Albedo) read it, not the black BSDF.
            expect(material.header?.unlit).toBe(true);
            expect(material.header?.alphaMode).toBe(AlphaMode.Opaque);
            expect([material.basic.emissive!.x, material.basic.emissive!.y, material.basic.emissive!.z]).toEqual(colour);
            expect(material.basic.emissiveFactor).toBe(1);
            const base = material.basic.baseColor!;
            expect([base.x, base.y, base.z, base.w]).toEqual([0, 0, 0, 1]);
            // Metal-rough: zero base colour with metallic 1 leaves no diffuse and no specular reflectance.
            expect([material.basic.specular!.y, material.basic.specular!.z]).toEqual([1, 1]);
        }
    });
    it("keeps doubleSided, which also lets the back face emit", async () => {
        const [front, both] = await build([samples.UnlitTest[0]!, { ...samples.UnlitTest[0]!, doubleSided: true }] as GltfMaterialInput[]);
        expect(front!.header?.doubleSided).toBe(false);
        expect(both!.header?.doubleSided).toBe(true);
    });
    it("leaves the same material lit without the extension", async () => {
        const [lit] = await build([{ ...samples.UnlitTest[0]!, extensions: undefined }]);
        expect(lit!.basic.baseColor!.y).toBeCloseTo(0.217637640824031, 6);
        expect(lit!.basic.emissive).toEqual(expect.objectContaining({ x: 0, y: 0, z: 0 }));
        expect(lit!.header?.unlit).toBeFalsy();
        // A371: preserves authored doubleSided=false for culling while enabling twoSidedShading on opaque PBR only.
        expect(lit!.header?.doubleSided).toBe(false);
        expect(lit!.header?.twoSidedShading).toBe(true);
    });
    it("restricts A371 twoSidedShading to single-sided opaque non-transmissive PBR materials", async () => {
        const [opaque, mask, blend, trans, ds] = await build([
            { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1] }, doubleSided: false },
            { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1] }, alphaMode: "MASK", doubleSided: false },
            { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 0.5] }, alphaMode: "BLEND", doubleSided: false },
            {
                pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1] },
                doubleSided: false,
                extensions: { KHR_materials_transmission: { transmissionFactor: 0.8 } },
            },
            { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1] }, doubleSided: true },
        ] as GltfMaterialInput[]);
        expect(opaque!.header?.doubleSided).toBe(false);
        expect(opaque!.header?.twoSidedShading).toBe(true);
        expect(mask!.header?.doubleSided).toBe(false);
        expect(mask!.header?.twoSidedShading).toBeFalsy();
        expect(blend!.header?.doubleSided).toBe(false);
        expect(blend!.header?.twoSidedShading).toBeFalsy();
        expect(trans!.header?.doubleSided).toBe(false);
        expect(trans!.header?.twoSidedShading).toBeFalsy();
        expect(ds!.header?.doubleSided).toBe(true);
        expect(ds!.header?.twoSidedShading).toBeFalsy();
    });
    it("keeps texture alpha for coverage while blacking out its colour", () => {
        const coverage = convertGltfTexturePixels(new Uint8Array([200, 100, 50, 128]), GltfTextureRole.BaseColor, [0, 0, 0, 0.5], true);
        expect(Array.from(coverage)).toEqual([0, 0, 0, 64]);
    });
});

/** A sample material by name, with texture references dropped (only the factors are under test here). */
const byName = (materials: readonly GltfMaterialInput[], name: string): GltfMaterialInput => {
    const material = materials.find((candidate) => candidate.name === name)!;
    const { baseColorTexture: _b, metallicRoughnessTexture: _m, ...factors } = material.pbrMetallicRoughness ?? {};
    return { ...material, pbrMetallicRoughness: factors, normalTexture: undefined, occlusionTexture: undefined, emissiveTexture: undefined };
};
const xyz = (value: { x: number; y: number; z: number } | undefined) => (value ? [value.x, value.y, value.z] : undefined);

describe("KHR_materials_transmission (TransmissionTest)", () => {
    const sample = samples.TransmissionTest as GltfMaterialInput[];
    it("makes a thin, base-colour-tinted specular transmitter", async () => {
        const yellow = byName(sample, "YellowTrans");
        const [material] = await buildWithTransmission([yellow]);
        expect(material!.basic.specularTransmission).toBe(1);
        expect(material!.header?.thinSurface).toBe(true);
        expect(xyz(material!.basic.transmission)).toEqual(yellow.pbrMetallicRoughness!.baseColorFactor!.slice(0, 3));
        expect(xyz(material!.basic.volumeAbsorption)).toEqual([0, 0, 0]);
    });
    it("leaves metals opaque and opaque materials untouched", async () => {
        const [metal, backdrop] = await buildWithTransmission([byName(sample, "YellowTransMetal"), byName(sample, "LabelMaterial")]);
        // metallicFactor defaults to 1: glTF transmission only replaces the dielectric's diffuse lobe.
        expect(metal!.basic.specularTransmission).toBe(0);
        expect(backdrop!.basic.specularTransmission).toBeUndefined();
        expect(backdrop!.header?.thinSurface).toBeUndefined();
    });
});

describe("KHR_materials_volume (AttenuationTest)", () => {
    const sample = samples.AttenuationTest as GltfMaterialInput[];
    it("turns thickness into a medium with Blender 4.4's absorption (1 - colour) / distance (the COMPAT oracle)", async () => {
        const [thick, halfDistance] = await buildWithTransmission([byName(sample, "R2_and_R4_ThicknessFac_1.0"), byName(sample, "R5_Attenuation_2.0")]);
        expect(thick!.header?.thinSurface).toBe(false);
        const expected = [0.1, 0.5, 0.9].map((colour) => 1 - colour);
        xyz(thick!.basic.volumeAbsorption)!.forEach((value, index) => expect(value).toBeCloseTo(expected[index]!, 6));
        // attenuationDistance 0.5 doubles the coefficient.
        xyz(halfDistance!.basic.volumeAbsorption)!.forEach((value, index) => expect(value).toBeCloseTo(2 * expected[index]!, 6));
    });
    it("keeps transmission without a volume thin and unabsorbed", async () => {
        const [sampleOne] = await buildWithTransmission([byName(sample, "R1_Sample_1.0")]);
        expect(sampleOne!.header?.thinSurface).toBe(true);
        expect(xyz(sampleOne!.basic.volumeAbsorption)).toEqual([0, 0, 0]);
        expect(xyz(sampleOne!.basic.transmission)).toEqual([0.1, 0.5, 0.9]);
    });
    it("supports explicit volumeAbsorptionMode ('GltfSpec' vs 'Cycles') and rejects unknown modes (A186)", async () => {
        const thick = byName(sample, "R2_and_R4_ThicknessFac_1.0");
        const [gltfSpec] = await buildGltfMaterials([thick], [], new TextureManager(), false, {}, { volumeAbsorptionMode: "GltfSpec" });
        const expectedLog = [0.1, 0.5, 0.9].map((c) => -Math.log(Math.max(c, 1e-4)));
        xyz(gltfSpec!.basic.volumeAbsorption)!.forEach((v, i) => expect(v).toBeCloseTo(expectedLog[i]!, 6));
        await expect(
            buildGltfMaterials([thick], [], new TextureManager(), false, {}, { volumeAbsorptionMode: "Bogus" as never }),
        ).rejects.toThrow(/unknown volumeAbsorptionMode/i);
    });
    it("preserves transmissionFactor when metallicRoughnessTexture is present for per-texel metallic modulation (A186)", () => {
        const texturedMetalGlass: GltfMaterialInput = {
            pbrMetallicRoughness: { metallicFactor: 1, metallicRoughnessTexture: { index: 0 } },
            extensions: { KHR_materials_transmission: { transmissionFactor: 0.8 } },
        };
        // Per-texel (1 - spec.b) runs in StandardMaterial.slang, so import must not zero out weight when metallicFactor=1.
        expect(getGltfTransmission(texturedMetalGlass, 1)!.weight).toBe(0.8);
    });
    it("resolves nestedPriority from material.extras and import-option overrides, rejecting out-of-range values (A186)", async () => {
        const glass: GltfMaterialInput = {
            name: "WineGlass",
            pbrMetallicRoughness: { metallicFactor: 0 },
            extras: { nestedPriority: 5 },
            extensions: { KHR_materials_transmission: { transmissionFactor: 1 }, KHR_materials_volume: { thicknessFactor: 0.1 } },
        };
        const wine: GltfMaterialInput = {
            name: "RedWine",
            pbrMetallicRoughness: { metallicFactor: 0 },
            extensions: { KHR_materials_transmission: { transmissionFactor: 1 }, KHR_materials_volume: { thicknessFactor: 0.1 } },
        };
        const [fromExtras, plain] = await buildGltfMaterials([glass, wine], [], new TextureManager());
        expect(fromExtras!.header?.nestedPriority).toBe(5);
        expect(plain!.header?.nestedPriority).toBeUndefined();

        const [overriddenGlass, overriddenWine] = await buildGltfMaterials(
            [glass, wine],
            [],
            new TextureManager(),
            false,
            {},
            { nestedPriorities: { WineGlass: 4, RedWine: 10 } },
        );
        expect(overriddenGlass!.header?.nestedPriority).toBe(4);
        expect(overriddenWine!.header?.nestedPriority).toBe(10);

        await expect(
            buildGltfMaterials([wine], [], new TextureManager(), false, {}, { nestedPriorities: { RedWine: 16 } }),
        ).rejects.toThrow(/nestedPriority/);
    });
});

describe("KHR_materials_ior (IORTestGrid)", () => {
    const sample = samples.IORTestGrid as GltfMaterialInput[];
    it("sets the header IoR, and leaves the default when the extension is absent", async () => {
        const names = ["IOR1.0_Black_R0_M0_T0_S0.25", "IOR1.33_Black_R0_M0_T0_S0.25", "IOR1.5_Black_R0_M0_T0_S0.25", "IOR2.42_Black_R0_M0_T0_S1"];
        const materials = await buildWithTransmission(names.map((name) => byName(sample, name)));
        expect(materials.map((material) => material.header?.ior)).toEqual([1, 1.33, undefined, 2.42]);
    });
    it("maps the infinite index 0 to 1000 and rejects indices below 1", async () => {
        const [infinite] = await buildWithTransmission([{ extensions: { KHR_materials_ior: { ior: 0 } } }]);
        expect(infinite!.header?.ior).toBe(1000);
        // The header stores the IoR as fp16 (packedData.z); 1000 survives exactly, so F0 = (999/1001)^2 ~ 0.996.
        const stored = float16ToFloat32(packMaterialHeader({ materialType: MaterialType.Standard, ior: 1000 })[2]! & 0xffff);
        expect(stored).toBe(1000);
        expect(((stored - 1) / (stored + 1)) ** 2).toBeCloseTo(0.996, 3);
        await expect(buildWithTransmission([{ extensions: { KHR_materials_ior: { ior: 0.5 } } }])).rejects.toThrow("at least 1");
    });
});

describe("KHR_materials_transmission texture (TransmissionTest textured cases)", () => {
    const sample = samples.TransmissionTest as GltfMaterialInput[];
    const red = sample.find((material) => material.name === "RedTransTexture")!;
    it("keeps the transmissionTexture for a per-texel weight on top of the factor product", () => {
        const transmission = getGltfTransmission(red, red.pbrMetallicRoughness?.metallicFactor ?? 1)!;
        expect(transmission.weight).toBe(1);
        expect(transmission.texture).toEqual(red.extensions!.KHR_materials_transmission!.transmissionTexture);
    });
    it("bakes R times the weight, linearly, and drops the other channels", () => {
        // An opaque frame (R 0) stays weight 0, i.e. opaque, not black glass.
        const pixels = convertGltfTexturePixels(new Uint8Array([255, 9, 9, 7, 0, 200, 200, 255, 128, 0, 0, 0]), GltfTextureRole.TransmissionWeight, [0.5, 0, 0, 1], false);
        expect(Array.from(pixels)).toEqual([128, 0, 0, 255, 0, 0, 0, 255, 64, 0, 0, 255]);
    });
    it("keeps a transmissionTexture on another UV set or transform, mapped per slot", () => {
        const onSecondSet = { extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: { index: 0, texCoord: 1 } } } };
        expect(getGltfTransmission(onSecondSet, 0)!.texture).toEqual({ index: 0, texCoord: 1 });
        expect(planGltfMaterialUv(onSecondSet).extension!.textureSlots![TextureSlot.TransmissionWeight]!.uvSet).toBe(1);
        const scaled = { index: 0, extensions: { KHR_texture_transform: { scale: [2, 3] } } };
        const sole = { extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: scaled } } };
        expect(getGltfMaterialUvTransform(sole).scale).toEqual([2, 3]);
    });
    it("drops and counts only textures on TEXCOORD_2 or higher", async () => {
        const notes: Record<string, number> = {};
        const third = { extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: { index: 0, texCoord: 2 } } } };
        expect(getGltfTransmission(third, 0)!.texture).toBeUndefined();
        await buildWithTransmission([third, third, { pbrMetallicRoughness: { metallicFactor: 0 } }], notes);
        expect(notes).toEqual({ droppedTextureSlots: 2 });
    });
    it("packs the weight handle into the former padding without moving any field", () => {
        const plain = packBasicMaterialBlob({ materialType: MaterialType.Standard }, { specularTransmission: 1 });
        const textured = packBasicMaterialBlob({ materialType: MaterialType.Standard }, { specularTransmission: 1, texSpecularTransmission: 0x20000005 });
        expect(Array.from(textured.subarray(0, 112))).toEqual(Array.from(plain.subarray(0, 112)));
        expect(new DataView(textured.buffer).getUint32(112, true)).toBe(0x20000005);
        expect(Array.from(plain.subarray(112))).toEqual(new Array(16).fill(0));
    });
});

describe("Per-slot UV sets and transforms (A3)", () => {
    const sheenChair = { name: "fabric", pbrMetallicRoughness: { baseColorTexture: { index: 0, extensions: { KHR_texture_transform: { offset: [-3, 3], scale: [7, 7] } } } }, normalTexture: { index: 1, extensions: { KHR_texture_transform: { offset: [-0.5, 0.5], scale: [2, 2] } } } };
    it("maps SheenChair's fabric slots to their own transforms instead of failing", () => {
        const plan = planGltfMaterialUv(sheenChair as GltfMaterialInput);
        expect(plan.bake).toEqual({ offset: [0, 0], scale: [1, 1], rotation: 0 });
        expect(plan.needsUv1).toBe(false);
        const slots = plan.extension!.textureSlots!;
        expect(slots[TextureSlot.BaseColor]).toEqual({ uvSet: 0, offset: [-3, 3], scale: [7, 7], rotation: 0 });
        expect(slots[TextureSlot.Normal]).toEqual({ uvSet: 0, offset: [-0.5, 0.5], scale: [2, 2], rotation: 0 });
        expect(slots[TextureSlot.Specular]).toBeUndefined();
    });
    it("keeps agreeing materials on the baked path without a record", () => {
        const same = { pbrMetallicRoughness: { baseColorTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [3, 3] } } }, metallicRoughnessTexture: { index: 1, extensions: { KHR_texture_transform: { scale: [3, 3] } } } } };
        const plan = planGltfMaterialUv(same as GltfMaterialInput);
        expect(plan.extension).toBeUndefined();
        expect(plan.bake.scale).toEqual([3, 3]);
    });
    it("reads TEXCOORD_1 for an X02-like emissive", () => {
        const plan = planGltfMaterialUv({ pbrMetallicRoughness: { baseColorTexture: { index: 0 } }, emissiveTexture: { index: 1, texCoord: 1 } });
        expect(plan.needsUv1).toBe(true);
        expect(plan.extension!.textureSlots![TextureSlot.Emissive]!.uvSet).toBe(1);
        expect(plan.extension!.textureSlots![TextureSlot.BaseColor]!.uvSet).toBe(0);
    });
    it("packs the record header and slots in the documented layout", () => {
        const record = packMaterialExtension(planGltfMaterialUv(sheenChair as GltfMaterialInput).extension)!;
        const view = new DataView(record.buffer);
        expect([view.getUint16(0, true), view.getUint16(2, true), view.getUint32(4, true)]).toEqual([1, 1, 16 + kTextureSlotCount * 32]);
        const base = Array.from({ length: 6 }, (_v, i) => view.getFloat32(16 + i * 4, true));
        textureSlotAffine({ uvSet: 0, offset: [-3, 3], scale: [7, 7], rotation: 0 }).forEach((value, i) => expect(base[i]).toBeCloseTo(value, 6));
        // An absent slot packs the identity on TEXCOORD_0.
        const specular = Array.from({ length: 7 }, (_v, i) => view.getFloat32(16 + 32 + i * 4, true));
        expect(specular.slice(0, 6).map((value) => value + 0)).toEqual([1, 0, 0, 0, 1, 0]);
        expect(packMaterialExtension(undefined)).toBeUndefined();
    });
    it("applies KHR_texture_transform in scale, rotation, offset order like the baked path", () => {
        const mapping = { uvSet: 0 as const, offset: [1, 2] as const, scale: [2, 3] as const, rotation: Math.PI / 2 };
        const m = textureSlotAffine(mapping);
        // Same expectation as the baked transform test: (1, 1) -> (4, 0).
        expect(m[0] * 1 + m[1] * 1 + m[2]).toBeCloseTo(4, 6);
        expect(m[3] * 1 + m[4] * 1 + m[5]).toBeCloseTo(0, 6);
    });
    it("retains glTF volume thickness, its texture and UV mapping", async () => {
        const manager = new TextureManager();
        const material: GltfMaterialInput = {
            extensions: {
                KHR_materials_transmission: { transmissionFactor: 1 },
                KHR_materials_volume: { thicknessFactor: 0.125, thicknessTexture: { index: 0, texCoord: 1 } },
            },
            pbrMetallicRoughness: { metallicFactor: 0 },
        };
        const textures = [{ bitmap: {} as ImageBitmap, pixels: new Uint8Array([0, 128, 0, 255]) }];
        const [solid] = await buildGltfMaterials([material], textures, manager);
        expect(solid!.header?.thinSurface).toBe(false);
        const section = solid!.extension!.volumeThickness!;
        expect(section.factor).toBe(0.125);
        expect(section.texture).toBeDefined();
        expect(solid!.extension!.textureSlots![TextureSlot.VolumeThickness]!.uvSet).toBe(1);

        const record = packMaterialExtension(solid!.extension)!;
        const view = new DataView(record.buffer);
        const at = kOcclusionSectionOffset + kOcclusionSectionBytes;
        expect(record.byteLength).toBe(at + 48);
        expect(view.getUint16(2, true) & 0x80).toBe(0x80);
        expect(view.getFloat32(at, true)).toBe(section.factor);
        expect(view.getUint32(at + 4, true)).toBe(section.texture);
        expect(view.getUint32(at + 16 + 24, true)).toBe(1);
    });
    it("leaves the 128-byte blob of a material without a record unchanged, with 8 spare bytes", () => {
        const blob = packBasicMaterialBlob({ materialType: MaterialType.Standard }, { specularTransmission: 0.5 });
        expect(kBasicMaterialPackedBytes).toBe(120);
        expect(kBasicMaterialSpareBytes).toBe(8);
        expect(Array.from(blob.subarray(112))).toEqual(new Array(16).fill(0));
    });
});

describe("Material blob byte-identity against aaa13c12 (no extension record)", () => {
    // Blobs packed by aaa13c12's packBasicMaterialBlob for the same descriptions (generated once, pinned here).
    const kAaa13c12 = ["0100f09f66360100523d0000030000200200000000008040333b00380034003a0000cd38663200000000803f00000040000040400038662e6632cd3400000000000000000000003c0038003400000000000000000000000003000020040000200600002005000020030000200000000000000000000000000000000000000000", "0100f08f00380000003e000000000000000000000000803f003c003c003c003c00000038000000000000000000000000000000000000003c003c003c0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"];
    const cases: [Parameters<typeof packBasicMaterialBlob>[0], Parameters<typeof packBasicMaterialBlob>[1]][] = [
        [
            { materialType: MaterialType.Standard, doubleSided: true, alphaMode: AlphaMode.Mask, alphaThreshold: 0.4, ior: 1.33 },
            {
                baseColor: new float4(0.9, 0.5, 0.25, 0.75), specular: new float4(0, 0.6, 0.2, 0), emissive: new float3(1, 2, 3), emissiveFactor: 4,
                texBaseColor: 0x20000003, texSpecular: 0x20000004, texNormalMap: 0x20000005, texEmissive: 0x20000006,
                specularTransmission: 0.5, transmission: new float3(0.1, 0.2, 0.3), volumeAbsorption: new float3(1, 0.5, 0.25), texTransmission: 0x20000003,
            },
        ],
        [{ materialType: MaterialType.Standard }, {}],
    ];
    it("packs exactly as before", () => {
        cases.forEach(([header, basic], index) => expect(Buffer.from(packBasicMaterialBlob(header, basic)).toString("hex")).toBe(kAaa13c12[index]));
    });
});

describe("SceneMaterial keeps the extension (A3)", () => {
    it("carries the per-slot record data through the Scene's material wrapper", async () => {
        const { SceneMaterial } = await import("../src/Scene/Material/SceneMaterial.js");
        const extension = { textureSlots: [{ uvSet: 1 as const, offset: [0, 0] as const, scale: [2, 2] as const, rotation: 0 }] };
        expect(new SceneMaterial({ basic: {}, extension }).extension).toBe(extension);
    });
});

describe("KHR_materials_specular (A5)", () => {
    it("is mapped by default (render-fix step 6, no switch): the specular record is built and its UV set is planned", async () => {
        const material: GltfMaterialInput = {
            pbrMetallicRoughness: { metallicFactor: 0 },
            extensions: { KHR_materials_specular: { specularFactor: 0.5, specularColorFactor: [1, 0.5, 0.25], specularColorTexture: { index: 0, texCoord: 1 } } },
        };
        const factorsOnly: GltfMaterialInput = { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_specular: { specularFactor: 0.5, specularColorFactor: [1, 0.5, 0.25] } } };
        const [mapped] = await build([factorsOnly]);
        const [plain] = await build([{ pbrMetallicRoughness: { metallicFactor: 0 } }]);
        expect(mapped!.extension?.specular).toBeDefined();
        expect(mapped).not.toEqual(plain);
        expect(planGltfMaterialUv(material).needsUv1).toBe(true);
    });
    it("records factor and colour, and leaves default specular without a record", async () => {
        const [tinted, neutral] = await buildWithSpecular([
            { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_specular: { specularFactor: 0.5, specularColorFactor: [1, 0.5, 0.25] } } },
            { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_specular: {} } },
        ]);
        expect(tinted!.extension!.specular).toEqual({ factor: 0.5, color: [1, 0.5, 0.25], texFactor: undefined, texColor: undefined });
        expect(neutral!.extension).toBeUndefined();
    });
    it("packs the specular section after the texture slots", () => {
        const record = packMaterialExtension({ specular: { factor: 0.5, color: [1, 0.5, 0.25], texColor: 0x20000007 } })!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true)).toBe(0x3);
        expect(record.byteLength).toBe(16 + kTextureSlotCount * 32 + 32);
        const at = 16 + kTextureSlotCount * 32;
        expect([0, 1, 2, 3].map((i) => view.getFloat32(at + i * 4, true))).toEqual([0.5, 1, 0.5, 0.25]);
        expect([view.getUint32(at + 16, true), view.getUint32(at + 20, true)]).toEqual([0, 0x20000007]);
    });
    it("puts the specular textures under the per-slot UV rules", () => {
        const plan = planGltfMaterialUv({ pbrMetallicRoughness: { baseColorTexture: { index: 0 } }, extensions: { KHR_materials_specular: { specularColorTexture: { index: 1, texCoord: 1 } } } });
        expect(plan.extension!.textureSlots![TextureSlot.SpecularColor]!.uvSet).toBe(1);
    });
    it("bakes the specularTexture alpha times the factor into RGB", () => {
        expect(Array.from(convertGltfTexturePixels(new Uint8Array([9, 9, 9, 255]), GltfTextureRole.SpecularFactor, [0.5, 1, 1, 1], false))).toEqual([128, 128, 128, 255]);
    });
});

describe("KHR_materials_clearcoat (A5)", () => {
    it("records factor and roughness, and keeps no record for a zero coat", async () => {
        const [coated, none] = await build([
            { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_clearcoat: { clearcoatFactor: 0.8, clearcoatRoughnessFactor: 0.2 } } },
            { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_clearcoat: { clearcoatRoughnessFactor: 0.2 } } },
        ]);
        expect(coated!.extension!.clearcoat).toEqual({ factor: 0.8, roughness: 0.2, texFactor: undefined, texRoughness: undefined, texNormal: undefined });
        expect(none!.extension).toBeUndefined();
    });
    it("packs the clearcoat section after the specular section", () => {
        const record = packMaterialExtension({ clearcoat: { factor: 0.8, roughness: 0.2, texNormal: 0x20000009 } })!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true)).toBe(0x1 | 0x4);
        const at = 16 + kTextureSlotCount * 32 + 32;
        expect(record.byteLength).toBe(at + 32);
        expect(view.getFloat32(at, true)).toBeCloseTo(0.8, 6);
        expect(view.getFloat32(at + 4, true)).toBeCloseTo(0.2, 6);
        expect(view.getUint32(at + 24, true)).toBe(0x20000009);
    });
    it("bakes the coat factor (R) and roughness (G) channels", () => {
        const texel = new Uint8Array([200, 100, 50, 255]);
        expect(Array.from(convertGltfTexturePixels(texel, GltfTextureRole.ClearcoatFactor, [0.5, 1, 1, 1], false))).toEqual([100, 100, 100, 255]);
        expect(Array.from(convertGltfTexturePixels(texel, GltfTextureRole.ClearcoatRoughness, [0.5, 1, 1, 1], false))).toEqual([50, 50, 50, 255]);
    });
});

describe("Transmission is mapped by default (render-fix step 8, no gate)", () => {
    const transmission = samples.TransmissionTest as GltfMaterialInput[];
    it("packs transmissive glass with its transmission weight, ior and volume", async () => {
        const [yellow, thick] = await build([byName(transmission, "YellowTrans"), byName(samples.AttenuationTest as GltfMaterialInput[], "R2_and_R4_ThicknessFac_1.0")]);
        expect(yellow!.basic.specularTransmission).toBeGreaterThan(0);
        expect(thick!.header?.thinSurface).toBe(false);
    });
    it("keeps KHR_materials_ior on non-transmissive materials", async () => {
        const [opaque] = await build([{ pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_ior: { ior: 1.33 } } }]);
        expect(opaque!.header?.ior).toBe(1.33);
    });
});

describe("Factor-only alpha MASK (A7)", () => {
    it("lets the alpha test use baseColorFactor.a when there is no base colour texture", async () => {
        const [masked, opaque, blended] = await build([
            { pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.3] }, alphaMode: "MASK", alphaCutoff: 0.5 },
            { pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.3] } },
            { pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.3] }, alphaMode: "BLEND" },
        ]);
        expect(masked!.basic.applyBaseColorFactor).toBe(true);
        expect(masked!.basic.baseColor!.w).toBeCloseTo(0.3, 6);
        expect(opaque!.basic.applyBaseColorFactor).toBeUndefined();
        // Since render-fix step 11 (I10 BLEND), factor-only BLEND also carries its factor alpha via applyBaseColorFactor.
        expect(blended!.basic.applyBaseColorFactor).toBe(true);
        expect(blended!.header?.alphaBlend).toBe(true);
    });
});

describe("MaterialHeader unlit flag (packedData.y bit 27, MaterialData.slang kUnlitFlagOffset)", () => {
    it("sets only its own bit; materials without it pack exactly as before", () => {
        const base = { materialType: MaterialType.Standard, deltaSpecular: true, lightProfileEnabled: true };
        const off = packMaterialHeader(base);
        const on = packMaterialHeader({ ...base, unlit: true });
        expect(Array.from(packMaterialHeader({ ...base, unlit: false }))).toEqual(Array.from(off));
        expect(on[1]! ^ off[1]!).toBe(1 << 27);
        expect([on[0], on[2], on[3]]).toEqual([off[0], off[2], off[3]]);
    });
});

describe("MaterialHeader twoSidedEmission flag (packedData.y bit 28, A90)", () => {
    it("sets only bit 28; glTF unlit and emissive materials set it, non-emissive glTF materials do not", async () => {
        const base = { materialType: MaterialType.Standard, unlit: true };
        const off = packMaterialHeader(base);
        const on = packMaterialHeader({ ...base, twoSidedEmission: true });
        expect(Array.from(packMaterialHeader({ ...base, twoSidedEmission: false }))).toEqual(Array.from(off));
        expect(on[1]! ^ off[1]!).toBe(1 << 28);
        expect([on[0], on[2], on[3]]).toEqual([off[0], off[2], off[3]]);

        const [unlit, litEmissive, plain] = await build([
            { pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 1] }, extensions: { KHR_materials_unlit: {} } },
            { pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1] }, emissiveFactor: [1, 0.5, 0] },
            { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1] } },
        ]);
        expect(unlit!.header?.twoSidedEmission).toBe(true);
        expect(litEmissive!.header?.twoSidedEmission).toBe(true);
        expect(plain!.header?.twoSidedEmission).toBeUndefined();
    });
});

describe("KHR_materials_sheen (A4, SheenChair)", () => {
    const chair = samples.SheenChair as GltfMaterialInput[];
    it("records the fabric's sheen colour and roughness", async () => {
        const [mango] = await build([byName(chair, "fabric Mystere Mango Velvet")]);
        expect(mango!.extension!.sheen).toEqual({ color: [1, 0.329, 0.1], roughness: 0.8, texColor: undefined, texRoughness: undefined });
    });
    it("keeps no record for a black sheen and packs the section after the clearcoat", async () => {
        const [none] = await build([{ pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_sheen: { sheenRoughnessFactor: 0.5 } } }]);
        expect(none!.extension).toBeUndefined();
        const record = packMaterialExtension({ sheen: { color: [1, 0.5, 0.25], roughness: 0.8, texRoughness: 0x2000000b } })!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true)).toBe(0x1 | 0x8);
        const at = 16 + kTextureSlotCount * 32 + 64;
        expect(record.byteLength).toBe(at + 32);
        expect([0, 1, 2, 3].map((i) => view.getFloat32(at + i * 4, true))).toEqual([1, 0.5, 0.25, Math.fround(0.8)]);
        expect(view.getUint32(at + 20, true)).toBe(0x2000000b);
    });
    it("bakes the sheen roughness from the alpha channel", () => {
        expect(Array.from(convertGltfTexturePixels(new Uint8Array([1, 2, 3, 200]), GltfTextureRole.SheenRoughness, [0.5, 1, 1, 1], false))).toEqual([100, 100, 100, 255]);
    });
});

describe("KHR_materials_anisotropy (render-fix step 10)", () => {
    it("records strength, rotation and texture, and keeps no record at strength 0", async () => {
        const [aniso, none] = await build([
            { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.6, anisotropyRotation: 0.5 } } },
            { pbrMetallicRoughness: { metallicFactor: 0 }, extensions: { KHR_materials_anisotropy: { anisotropyRotation: 0.5 } } },
        ]);
        expect(aniso!.extension!.anisotropy).toEqual({ strength: 0.6, rotation: 0.5, texture: undefined });
        expect(none!.extension).toBeUndefined();
    });
    it("packs the anisotropy section after the sheen section", () => {
        const record = packMaterialExtension({ anisotropy: { strength: 0.6, rotation: 0.5, texture: 0x2000000c } })!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true)).toBe(0x1 | 0x10);
        const at = 16 + kTextureSlotCount * 32 + 96;
        expect(record.byteLength).toBe(at + 16);
        expect([view.getFloat32(at, true), view.getFloat32(at + 4, true)]).toEqual([Math.fround(0.6), Math.fround(0.5)]);
        expect(view.getUint32(at + 8, true)).toBe(0x2000000c);
    });
    it("maps the anisotropy texture through the per-slot rules", () => {
        const plan = planGltfMaterialUv({ pbrMetallicRoughness: { baseColorTexture: { index: 0 } }, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 1, anisotropyTexture: { index: 1, texCoord: 1 } } } });
        expect(plan.extension!.textureSlots![TextureSlot.Anisotropy]!.uvSet).toBe(1);
    });
});

describe("alphaMode BLEND (render-fix step 11)", () => {
    it("sets header.alphaBlend (packedData.y bit 29), keeps AlphaMode.Opaque, and flags factor-only alpha", async () => {
        const [blendFactor, opaque] = await build([
            { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [0.8, 0.2, 0.1, 0.5], metallicFactor: 0, roughnessFactor: 1 } },
            { alphaMode: "OPAQUE", pbrMetallicRoughness: { baseColorFactor: [0.8, 0.2, 0.1, 0.5], metallicFactor: 0, roughnessFactor: 1 } },
        ]);
        expect(blendFactor!.header?.alphaBlend).toBe(true);
        expect(blendFactor!.header?.alphaMode).toBe(AlphaMode.Opaque);
        expect(blendFactor!.basic.applyBaseColorFactor).toBe(true);
        expect(blendFactor!.basic.baseColor.w).toBeCloseTo(0.5, 6);
        expect(opaque!.header?.alphaBlend).toBeUndefined();
        const packedBlend = packMaterialHeader({ materialType: MaterialType.Standard, alphaBlend: true });
        const packedOpaque = packMaterialHeader({ materialType: MaterialType.Standard });
        expect(((packedBlend[1]! >>> 29) & 1)).toBe(1);
        expect(((packedOpaque[1]! >>> 29) & 1)).toBe(0);
    });

    it("demotes provably opaque alphaMode BLEND (factor alpha 1 and absent or all-255 texture alpha, A189)", async () => {
        const [factorOne, factorDefault, unlitOne] = await build([
            { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 1, roughnessFactor: 0.5 } },
            { alphaMode: "BLEND", pbrMetallicRoughness: { metallicFactor: 1, roughnessFactor: 0.5 } },
            { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1] }, extensions: { KHR_materials_unlit: {} } },
        ]);
        expect(factorOne!.header?.alphaBlend).toBeUndefined();
        expect(factorOne!.basic.applyBaseColorFactor).toBeUndefined();
        expect(factorDefault!.header?.alphaBlend).toBeUndefined();
        expect(unlitOne!.header?.alphaBlend).toBeUndefined();

        const opaqueTex = { bitmap: {} as ImageBitmap, pixels: new Uint8Array([205, 208, 200, 255, 205, 208, 200, 255]) };
        const cutoutTex = { bitmap: {} as ImageBitmap, pixels: new Uint8Array([205, 208, 200, 255, 82, 121, 90, 0]) };
        const partialTex = { bitmap: {} as ImageBitmap, pixels: new Uint8Array([205, 208, 200, 255, 205, 208, 200, 254]) };
        const matWithTex: GltfMaterialInput = { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorTexture: { index: 0 } } };
        expect(hasEffectiveGltfAlphaBlend(matWithTex, [1, 1, 1, 1], [opaqueTex])).toBe(false);
        expect(hasEffectiveGltfAlphaBlend(matWithTex, [1, 1, 1, 0.99], [opaqueTex])).toBe(true);
        expect(hasEffectiveGltfAlphaBlend(matWithTex, [1, 1, 1, 1], [cutoutTex])).toBe(true);
        expect(hasEffectiveGltfAlphaBlend(matWithTex, [1, 1, 1, 1], [partialTex])).toBe(true);
    });
});

describe("P0-11 glTF occlusionTexture and shader-constant coefficients (A199)", () => {
    const fakeTexture = (id: number) => ({
        bitmap: { width: 2, height: 2, close() {}, _id: id } as unknown as ImageBitmap,
        pixels: new Uint8Array(16).fill(255),
    });

    it("reads occlusionTexture and strength, packs occlusion section, and validates strength range", async () => {
        const manager = new TextureManager();
        const textures = [fakeTexture(0)];
        const [full, half, zero] = await buildGltfMaterials(
            [
                { occlusionTexture: { index: 0 } },
                { occlusionTexture: { index: 0, strength: 0.5 } },
                { occlusionTexture: { index: 0, strength: 0 } },
            ],
            textures,
            manager,
        );
        expect(full!.extension?.occlusion?.strength).toBe(1);
        expect(full!.extension?.occlusion?.texture).toBeDefined();
        expect(half!.extension?.occlusion?.strength).toBe(0.5);
        expect(half!.extension?.occlusion?.texture).toBe(full!.extension!.occlusion!.texture);
        expect(zero!.extension).toBeUndefined();

        const record = packMaterialExtension(half!.extension)!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true) & kMaterialExtensionOcclusion).toBe(kMaterialExtensionOcclusion);
        expect(kOcclusionSectionOffset).toBe(kAnisotropySectionOffset + kAnisotropySectionBytes);
        expect(record.byteLength).toBe(kOcclusionSectionOffset + kOcclusionSectionBytes);
        expect(view.getFloat32(kOcclusionSectionOffset, true)).toBeCloseTo(0.5, 6);
        expect(view.getUint32(kOcclusionSectionOffset + 4, true)).toBe(half!.extension!.occlusion!.texture);

        await expect(buildGltfMaterials([{ occlusionTexture: { index: 0, strength: 1.5 } }], textures, manager)).rejects.toThrow("occlusionTexture strength");
        await expect(buildGltfMaterials([{ occlusionTexture: { index: 0, strength: -0.1 } }], textures, manager)).rejects.toThrow("occlusionTexture strength");
    });

    it("shares one GPU texture handle for ORM-packed metallicRoughnessTexture + occlusionTexture", async () => {
        const manager = new TextureManager();
        const [mat] = await buildGltfMaterials(
            [
                {
                    pbrMetallicRoughness: {
                        roughnessFactor: 0.4,
                        metallicFactor: 0.8,
                        metallicRoughnessTexture: { index: 0 },
                    },
                    occlusionTexture: { index: 0, strength: 0.75 },
                },
            ],
            [fakeTexture(0)],
            manager,
        );
        expect(mat!.basic.applyMetalRoughFactors).toBe(true);
        expect(mat!.basic.texSpecular).toBeDefined();
        expect(mat!.extension?.occlusion?.texture).toBe(mat!.basic.texSpecular);
        expect(mat!.basic.unfactoredMetalRough).toBe(mat!.basic.texSpecular);
        expect(manager.count).toBe(1);
    });

    it("maps SheenChair occlusionTexture on TEXCOORD_1 and normalTexture.scale without CPU baking", async () => {
        const chair = samples.SheenChair as GltfMaterialInput[];
        const mangoRaw = chair.find((m) => m.name === "fabric Mystere Mango Velvet")!;
        const textures = Array.from({ length: 7 }, (_, i) => fakeTexture(i));
        const manager = new TextureManager();
        const [mango] = await buildGltfMaterials([mangoRaw], textures, manager);

        expect(mango!.extension?.occlusion?.strength).toBe(1);
        expect(mango!.extension?.occlusion?.texture).toBeDefined();
        expect(mango!.extension?.textureSlots?.[TextureSlot.Occlusion]?.uvSet).toBe(1);
        expect(mango!.extension?.normalScale).toBeCloseTo(0.6, 6);
        expect(mango!.basic.applyBaseColorFactor).toBe(true);

        const record = packMaterialExtension(mango!.extension)!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true) & kMaterialExtensionNormalScale).toBe(kMaterialExtensionNormalScale);
        expect(view.getFloat32(8, true)).toBeCloseTo(0.6, 6);
    });

    it("reuses raw unfactored GPU textures across materials with different shader-constant factors", async () => {
        const manager = new TextureManager();
        const textures = [fakeTexture(0), fakeTexture(1), fakeTexture(2)];
        const [matA, matB] = await buildGltfMaterials(
            [
                {
                    pbrMetallicRoughness: {
                        baseColorFactor: [0.02, 0.01, 0.005, 1],
                        roughnessFactor: 0.05,
                        metallicFactor: 0.9,
                        baseColorTexture: { index: 0 },
                        metallicRoughnessTexture: { index: 1 },
                    },
                    emissiveFactor: [0.1, 0.2, 0.3],
                    emissiveTexture: { index: 2 },
                    extensions: {
                        KHR_materials_emissive_strength: { emissiveStrength: 10 },
                        KHR_materials_clearcoat: {
                            clearcoatFactor: 0.3,
                            clearcoatRoughnessFactor: 0.15,
                            clearcoatTexture: { index: 1 },
                            clearcoatRoughnessTexture: { index: 1 },
                            clearcoatNormalTexture: { index: 1, scale: 0.4 },
                        },
                    },
                },
                {
                    pbrMetallicRoughness: {
                        baseColorFactor: [0.9, 0.8, 0.7, 1],
                        roughnessFactor: 0.85,
                        metallicFactor: 0.1,
                        baseColorTexture: { index: 0 },
                        metallicRoughnessTexture: { index: 1 },
                    },
                    emissiveFactor: [0.8, 0.6, 0.4],
                    emissiveTexture: { index: 2 },
                },
            ],
            textures,
            manager,
        );
        // Same raw image handles reused across both materials (no per-factor 8-bit CPU baking duplicates).
        expect(matA!.basic.texBaseColor).toBe(matB!.basic.texBaseColor);
        expect(matA!.basic.texSpecular).toBe(matB!.basic.texSpecular);
        expect(matA!.basic.texEmissive).toBe(matB!.basic.texEmissive);
        expect(matA!.basic.applyBaseColorFactor).toBe(true);
        expect(matA!.basic.applyMetalRoughFactors).toBe(true);
        expect(matA!.basic.applyEmissiveFactor).toBe(true);
        // Only 3 textures total (index 0 sRGB, index 1 linear, index 2 sRGB), shared by all slots.
        expect(manager.count).toBe(3);

        // Clearcoat normalScale packs into kClearcoatSectionOffset + 8.
        const record = packMaterialExtension(matA!.extension)!;
        const view = new DataView(record.buffer);
        expect(view.getFloat32(kClearcoatSectionOffset + 8, true)).toBeCloseTo(0.4, 6);
    });

    it("drops occlusionTexture on TEXCOORD_2+ and counts it in droppedTextureSlots", async () => {
        const notes: Record<string, number> = {};
        const [mat] = await buildGltfMaterials(
            [{ occlusionTexture: { index: 0, texCoord: 2 } }],
            [fakeTexture(0)],
            new TextureManager(),
            false,
            notes,
        );
        expect(mat!.extension?.occlusion).toBeUndefined();
        expect(notes.droppedTextureSlots).toBe(1);
    });

    it("preserves baseColorFactor on transmission tint when MaterialOptimizer folds a constant baseColorTexture (B2)", async () => {
        const manager = new TextureManager();
        const [mat] = await buildGltfMaterials(
            [
                {
                    pbrMetallicRoughness: {
                        baseColorFactor: [0.5, 0.25, 1, 1],
                        baseColorTexture: { index: 0 },
                        metallicFactor: 0,
                        roughnessFactor: 0.1,
                    },
                    extensions: { KHR_materials_transmission: { transmissionFactor: 1 } },
                },
            ],
            [fakeTexture(0)],
            manager,
        );
        // Stub TextureManager.analyze to return a constant texel [0.8, 0.4, 0.2, 1.0].
        const texel: [number, number, number, number] = [0.8, 0.4, 0.2, 1];
        manager.analyze = () => ({
            value: texel,
            minAlpha: 1,
            maxAlpha: 1,
            hasAlpha: false,
            isConstant: () => true,
        });
        const removed = optimizeMaterialTextures([mat!], manager);
        expect(removed).toBe(2); // both texBaseColor and texTransmission folded
        expect(mat!.basic.texBaseColor).toBeUndefined();
        expect(mat!.basic.texTransmission).toBeUndefined();
        expect(mat!.basic.applyBaseColorFactor).toBe(false);
        expect(mat!.basic.baseColor!.x).toBeCloseTo(0.8 * 0.5, 6);
        expect(mat!.basic.baseColor!.y).toBeCloseTo(0.4 * 0.25, 6);
        expect(mat!.basic.baseColor!.z).toBeCloseTo(0.2 * 1.0, 6);
        // Transmission tint MUST equal texel * baseColorFactor (not bare texel!).
        expect(mat!.basic.transmission!.x).toBeCloseTo(0.8 * 0.5, 6);
        expect(mat!.basic.transmission!.y).toBeCloseTo(0.4 * 0.25, 6);
        expect(mat!.basic.transmission!.z).toBeCloseTo(0.2 * 1.0, 6);
    });
});

describe("KHR_materials_diffuse_transmission (DiffuseTransmissionTest, A351)", () => {
    const sample = samples.DiffuseTransmissionTest as GltfMaterialInput[];
    const named = (name: string) => sample.find((material) => material.name === name)!;
    it("records factor and colour of a thin-walled, diffuse-transmitting dielectric", async () => {
        const [half, red] = await build([named("Factor 0.5"), named("ColorFactor 0.75")]);
        expect(half!.extension!.diffuseTransmission).toEqual({ factor: 0.5, color: [1, 1, 1], texFactor: undefined, texColor: undefined });
        expect(half!.basic.diffuseTransmission).toBe(0.5);
        expect(half!.basic.specularTransmission).toBeUndefined();
        // No KHR_materials_volume thickness: the surface is a thin sheet (no medium).
        expect(half!.header?.thinSurface).toBe(true);
        // The tint of the transmitted light is the colour factor, not the base colour.
        expect(red!.extension!.diffuseTransmission).toEqual({ factor: 0.75, color: [1, 0, 0], texFactor: undefined, texColor: undefined });
        expect([red!.basic.transmission!.x, red!.basic.transmission!.y, red!.basic.transmission!.z]).toEqual([1, 0, 0]);
        // A371 flips the shading normal of opaque single-sided PBR only; a transmitting surface is lit from both sides.
        expect(half!.header?.twoSidedShading).toBeFalsy();
    });
    it("keeps no record for factor 0 (the extension then adds nothing)", async () => {
        const [zero, plain] = await build([named("Factor 0.0"), { ...named("Factor 0.0"), extensions: undefined }]);
        expect(zero!.extension).toBeUndefined();
        expect(zero!.basic.diffuseTransmission).toBeUndefined();
        expect(zero!.header?.thinSurface).toBeUndefined();
        expect(zero).toEqual(plain);
    });
    it("makes the surface the boundary of a medium when KHR_materials_volume gives it a thickness", async () => {
        const volumetric: GltfMaterialInput = {
            ...named("Factor 0.5"),
            extensions: { ...named("Factor 0.5").extensions, KHR_materials_volume: { thicknessFactor: 0.2 } },
        };
        const [thick] = await build([volumetric]);
        expect(thick!.header?.thinSurface).toBe(false);
    });
    it("combines with specular transmission: the base-colour tint stays (one tint field)", async () => {
        const both: GltfMaterialInput = {
            ...named("ColorFactor 0.5"),
            pbrMetallicRoughness: { baseColorFactor: [0.2, 0.4, 0.6, 1], metallicFactor: 0 },
            extensions: { ...named("ColorFactor 0.5").extensions, KHR_materials_transmission: { transmissionFactor: 0.5 } },
        };
        const [mixed] = await build([both]);
        expect(mixed!.basic.specularTransmission).toBe(0.5);
        const tint = mixed!.basic.transmission!;
        [tint.x, tint.y, tint.z].forEach((v, i) => expect(v).toBeCloseTo([0.2, 0.4, 0.6][i]!, 6));
        expect(mixed!.extension!.diffuseTransmission!.factor).toBe(0.5);
    });
    it("rejects factors outside [0, 1]", async () => {
        await expect(build([{ extensions: { KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 1.5 } } }])).rejects.toThrow(/diffuse_transmission/);
        await expect(build([{ extensions: { KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 0.5, diffuseTransmissionColorFactor: [1, 2, 1] } } }])).rejects.toThrow(/diffuse_transmission/);
    });
    it("maps the factor and colour textures under the per-slot UV rules", () => {
        const plan = planGltfMaterialUv({
            pbrMetallicRoughness: { baseColorTexture: { index: 0 } },
            extensions: { KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 1, diffuseTransmissionTexture: { index: 1, texCoord: 1 }, diffuseTransmissionColorTexture: { index: 2, extensions: { KHR_texture_transform: { scale: [2, 2] } } } } },
        });
        expect(plan.needsUv1).toBe(true);
        expect(plan.extension!.textureSlots![TextureSlot.DiffuseTransmissionFactor]!.uvSet).toBe(1);
        expect(plan.extension!.textureSlots![TextureSlot.DiffuseTransmissionColor]!.scale).toEqual([2, 2]);
    });
    it("bakes the diffuseTransmissionTexture alpha, linearly, and the colour texture in sRGB", () => {
        expect(Array.from(convertGltfTexturePixels(new Uint8Array([9, 9, 9, 255]), GltfTextureRole.DiffuseTransmissionFactor, [1, 1, 1, 1], false))).toEqual([255, 255, 255, 255]);
        expect(Array.from(convertGltfTexturePixels(new Uint8Array([9, 9, 9, 64]), GltfTextureRole.DiffuseTransmissionFactor, [1, 1, 1, 1], false))).toEqual([64, 64, 64, 255]);
    });
    it("packs the section after the volume section without moving any other section", () => {
        const without = packMaterialExtension({ sheen: { color: [1, 1, 1], roughness: 0.5 } })!;
        const record = packMaterialExtension({
            sheen: { color: [1, 1, 1], roughness: 0.5 },
            diffuseTransmission: { factor: 0.5, color: [1, 0.5, 0.25], texFactor: 0x20000003, texColor: 0x20000004 },
            textureSlots: (() => {
                const slots = new Array(TextureSlot.DiffuseTransmissionColor + 1).fill(undefined);
                slots[TextureSlot.DiffuseTransmissionFactor] = { uvSet: 1, offset: [0, 0], scale: [1, 1], rotation: 0 };
                slots[TextureSlot.DiffuseTransmissionColor] = { uvSet: 0, offset: [0.5, 0], scale: [2, 2], rotation: 0 };
                return slots;
            })(),
        })!;
        const view = new DataView(record.buffer);
        expect(view.getUint16(2, true) & kMaterialExtensionDiffuseTransmission).toBe(kMaterialExtensionDiffuseTransmission);
        expect(record.byteLength).toBe(kDiffuseTransmissionSectionOffset + kDiffuseTransmissionSectionBytes);
        // Everything below the new section is byte-identical to the record without it (sheen section etc. keep their offsets).
        expect(Array.from(record.subarray(kClearcoatSectionOffset, kAnisotropySectionOffset))).toEqual(Array.from(without.subarray(kClearcoatSectionOffset, kAnisotropySectionOffset)));
        const at = kDiffuseTransmissionSectionOffset;
        expect([0, 1, 2, 3].map((i) => view.getFloat32(at + i * 4, true))).toEqual([0.5, 1, 0.5, 0.25]);
        expect([view.getUint32(at + 16, true), view.getUint32(at + 20, true)]).toEqual([0x20000003, 0x20000004]);
        // Mapping 0 (factor): uvSet at +24 of the mapping; mapping 1 (colour): scale 2 and offset 0.5.
        expect(view.getUint32(at + 32 + 24, true)).toBe(1);
        expect([view.getFloat32(at + 64, true), view.getFloat32(at + 64 + 8, true)]).toEqual([2, 0.5]);
    });
    it("builds the Khronos teacup and plant materials (textures on one UV set, MASK leaves, colour texture)", async () => {
        const cups = samples.DiffuseTransmissionTeacup as GltfMaterialInput[];
        expect(cups.every((cup) => cup.extensions!.KHR_materials_diffuse_transmission!.diffuseTransmissionFactor === 1)).toBe(true);
        const leaves = (samples.DiffuseTransmissionPlant as GltfMaterialInput[]).find((material) => material.name === "leaves")!;
        const plan = planGltfMaterialUv(leaves);
        expect(plan.droppedSlots).toEqual([]);
    });
});

describe("KHR_materials_iridescence & KHR_materials_dispersion (A408)", () => {
    it("imports KHR_materials_iridescence defaults and custom parameters", async () => {
        const [defaults, custom, zero] = await build([
            { extensions: { KHR_materials_iridescence: { iridescenceFactor: 1 } } },
            {
                extensions: {
                    KHR_materials_iridescence: {
                        iridescenceFactor: 0.75,
                        iridescenceIor: 1.8,
                        iridescenceThicknessMinimum: 200,
                        iridescenceThicknessMaximum: 600,
                    },
                },
            },
            { extensions: { KHR_materials_iridescence: { iridescenceFactor: 0, iridescenceIor: 1.5 } } },
        ]);
        expect(defaults!.extension!.iridescence).toEqual({
            factor: 1,
            ior: 1.3,
            thicknessMinimum: 100,
            thicknessMaximum: 400,
            texFactor: undefined,
            texThickness: undefined,
        });
        expect(custom!.extension!.iridescence).toEqual({
            factor: 0.75,
            ior: 1.8,
            thicknessMinimum: 200,
            thicknessMaximum: 600,
            texFactor: undefined,
            texThickness: undefined,
        });
        // Factor 0 omits the extension record completely (bitwise identity with no extension).
        expect(zero!.extension).toBeUndefined();
    });

    it("rejects out-of-range KHR_materials_iridescence values", async () => {
        await expect(build([{ extensions: { KHR_materials_iridescence: { iridescenceFactor: 1.2 } } }])).rejects.toThrow(/iridescence/);
        await expect(build([{ extensions: { KHR_materials_iridescence: { iridescenceFactor: 1, iridescenceIor: 0.9 } } }])).rejects.toThrow(/iridescence/);
        await expect(build([{ extensions: { KHR_materials_iridescence: { iridescenceFactor: 1, iridescenceThicknessMaximum: -10 } } }])).rejects.toThrow(/iridescence/);
    });

    it("imports KHR_materials_dispersion and omits zero dispersion", async () => {
        const [disp, zero] = await build([
            { extensions: { KHR_materials_dispersion: { dispersion: 1.5 } } },
            { extensions: { KHR_materials_dispersion: { dispersion: 0 } } },
        ]);
        expect(disp!.extension!.dispersion).toBe(1.5);
        expect(zero!.extension).toBeUndefined();
        await expect(build([{ extensions: { KHR_materials_dispersion: { dispersion: -0.1 } } }])).rejects.toThrow(/dispersion/);
    });

    it("accepts KHR_materials_iridescence and KHR_materials_dispersion in extensionsRequired", () => {
        expect(() => validateGltfExtensionsRequired(["KHR_materials_iridescence", "KHR_materials_dispersion"])).not.toThrow();
    });

    it("maps iridescence textures under per-slot UV rules", () => {
        const plan = planGltfMaterialUv({
            pbrMetallicRoughness: { baseColorTexture: { index: 0 } },
            extensions: {
                KHR_materials_iridescence: {
                    iridescenceFactor: 1,
                    iridescenceTexture: { index: 1, texCoord: 1 },
                    iridescenceThicknessTexture: { index: 2, extensions: { KHR_texture_transform: { scale: [3, 3] } } },
                },
            },
        });
        expect(plan.needsUv1).toBe(true);
        expect(plan.extension!.textureSlots![TextureSlot.IridescenceFactor]!.uvSet).toBe(1);
        expect(plan.extension!.textureSlots![TextureSlot.IridescenceThickness]!.scale).toEqual([3, 3]);
    });

    it("packs iridescence and dispersion sections without shifting earlier sections", () => {
        const without = packMaterialExtension({
            diffuseTransmission: { factor: 0.5, color: [1, 0.5, 0.25] },
        })!;
        const record = packMaterialExtension({
            diffuseTransmission: { factor: 0.5, color: [1, 0.5, 0.25] },
            iridescence: { factor: 0.8, ior: 1.5, thicknessMinimum: 150, thicknessMaximum: 550, texFactor: 0x20000005, texThickness: 0x20000006 },
            dispersion: 2.5,
            textureSlots: (() => {
                const slots = new Array(TextureSlot.IridescenceThickness + 1).fill(undefined);
                slots[TextureSlot.IridescenceFactor] = { uvSet: 1, offset: [0, 0], scale: [1, 1], rotation: 0 };
                slots[TextureSlot.IridescenceThickness] = { uvSet: 0, offset: [0.25, 0], scale: [2, 2], rotation: 0 };
                return slots;
            })(),
        })!;
        const view = new DataView(record.buffer);
        const flags = view.getUint16(2, true);
        expect(flags & kMaterialExtensionIridescence).toBe(kMaterialExtensionIridescence);
        expect(flags & kMaterialExtensionDispersion).toBe(kMaterialExtensionDispersion);
        expect(record.byteLength).toBe(kDispersionSectionOffset + kDispersionSectionBytes);
        // Earlier sections stay byte-identical.
        expect(Array.from(record.subarray(kClearcoatSectionOffset, kDiffuseTransmissionSectionOffset + kDiffuseTransmissionSectionBytes))).toEqual(
            Array.from(without.subarray(kClearcoatSectionOffset, kDiffuseTransmissionSectionOffset + kDiffuseTransmissionSectionBytes)),
        );
        const atIrid = kIridescenceSectionOffset;
        expect([0, 1, 2, 3].map((i) => view.getFloat32(atIrid + i * 4, true))).toEqual([0.800000011920929, 1.5, 150, 550]);
        expect([view.getUint32(atIrid + 16, true), view.getUint32(atIrid + 20, true)]).toEqual([0x20000005, 0x20000006]);
        expect(view.getUint32(atIrid + 32 + 24, true)).toBe(1);
        expect([view.getFloat32(atIrid + 64, true), view.getFloat32(atIrid + 64 + 8, true)]).toEqual([2, 0.25]);
        expect(view.getFloat32(kDispersionSectionOffset, true)).toBe(2.5);
        // Zero factor & zero dispersion pack to undefined when no other extension is set.
        expect(packMaterialExtension({ iridescence: { factor: 0, ior: 1.3, thicknessMinimum: 100, thicknessMaximum: 400 }, dispersion: 0 })).toBeUndefined();
    });

    it("exposes editable iridescence and dispersion properties on SceneMaterial with range validation", () => {
        let updates = 0;
        const mat = new SceneMaterial({ basic: {} }, () => { updates++; });
        expect(mat.iridescenceFactor).toBe(0);
        expect(mat.iridescenceIor).toBe(1.3);
        expect(mat.iridescenceThicknessMinimum).toBe(100);
        expect(mat.iridescenceThicknessMaximum).toBe(400);
        expect(mat.dispersion).toBe(0);

        mat.iridescenceFactor = 0.9;
        mat.iridescenceIor = 1.6;
        mat.iridescenceThicknessMinimum = 180;
        mat.iridescenceThicknessMaximum = 520;
        mat.dispersion = 1.25;
        expect(updates).toBe(5);
        expect(mat.iridescenceFactor).toBe(0.9);
        expect(mat.iridescenceIor).toBe(1.6);
        expect(mat.iridescenceThicknessMinimum).toBe(180);
        expect(mat.iridescenceThicknessMaximum).toBe(520);
        expect(mat.dispersion).toBe(1.25);

        expect(() => { mat.iridescenceFactor = 1.5; }).toThrow(RangeError);
        expect(() => { mat.iridescenceIor = 0.5; }).toThrow(RangeError);
        expect(() => { mat.iridescenceThicknessMinimum = -1; }).toThrow(RangeError);
        expect(() => { mat.iridescenceThicknessMaximum = -1; }).toThrow(RangeError);
        expect(() => { mat.dispersion = -0.5; }).toThrow(RangeError);
    });
});
