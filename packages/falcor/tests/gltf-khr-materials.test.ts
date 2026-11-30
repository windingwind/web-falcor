/** glTF material extensions, checked against the material definitions of the Khronos sample models. */
import { describe, expect, it } from "vitest";
import samples from "./fixtures/khronos/materials.json" with { type: "json" };
import {
    buildGltfMaterials,
    convertGltfTexturePixels,
    getGltfMaterialUvTransform,
    getGltfTransmission,
    GltfTextureRole,
    type GltfMaterialInput,
} from "../src/Scene/Importer/GltfMaterialTextures.js";
import { AlphaMode, MaterialType, packBasicMaterialBlob, packMaterialHeader } from "../src/Scene/Material/MaterialData.js";
import { float16ToFloat32 } from "../src/Utils/Math/Float16.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

const build = (materials: readonly GltfMaterialInput[]) => buildGltfMaterials(materials, [], new TextureManager());

describe("KHR_materials_unlit (UnlitTest)", () => {
    it("emits the base colour over a black, non-light BSDF", async () => {
        const [orange, blue] = await build(samples.UnlitTest as GltfMaterialInput[]);
        for (const [material, colour] of [[orange!, [1, 0.217637640824031, 0]], [blue!, [0, 0.217637640824031, 1]]] as const) {
            expect(material.header?.emissive).toBe(false);
            // No lobes: Schlick's grazing reflection would otherwise survive a zero reflectance.
            expect(material.header?.activeLobes).toBe(0);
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
    return { ...material, pbrMetallicRoughness: factors, normalTexture: undefined, emissiveTexture: undefined };
};
const xyz = (value: { x: number; y: number; z: number } | undefined) => (value ? [value.x, value.y, value.z] : undefined);

describe("KHR_materials_transmission (TransmissionTest)", () => {
    const sample = samples.TransmissionTest as GltfMaterialInput[];
    it("makes a thin, base-colour-tinted specular transmitter", async () => {
        const yellow = byName(sample, "YellowTrans");
        const [material] = await build([yellow]);
        expect(material!.basic.specularTransmission).toBe(1);
        expect(material!.header?.thinSurface).toBe(true);
        expect(xyz(material!.basic.transmission)).toEqual(yellow.pbrMetallicRoughness!.baseColorFactor!.slice(0, 3));
        expect(xyz(material!.basic.volumeAbsorption)).toEqual([0, 0, 0]);
    });
    it("leaves metals opaque and opaque materials untouched", async () => {
        const [metal, backdrop] = await build([byName(sample, "YellowTransMetal"), byName(sample, "LabelMaterial")]);
        // metallicFactor defaults to 1: glTF transmission only replaces the dielectric's diffuse lobe.
        expect(metal!.basic.specularTransmission).toBe(0);
        expect(backdrop!.basic.specularTransmission).toBeUndefined();
        expect(backdrop!.header?.thinSurface).toBeUndefined();
    });
});

describe("KHR_materials_volume (AttenuationTest)", () => {
    const sample = samples.AttenuationTest as GltfMaterialInput[];
    it("turns thickness into a medium with Beer-Lambert absorption", async () => {
        const [thick, halfDistance] = await build([byName(sample, "R2_and_R4_ThicknessFac_1.0"), byName(sample, "R5_Attenuation_2.0")]);
        expect(thick!.header?.thinSurface).toBe(false);
        const expected = [0.1, 0.5, 0.9].map((colour) => -Math.log(colour));
        xyz(thick!.basic.volumeAbsorption)!.forEach((value, index) => expect(value).toBeCloseTo(expected[index]!, 6));
        // attenuationDistance 0.5 doubles the coefficient.
        xyz(halfDistance!.basic.volumeAbsorption)!.forEach((value, index) => expect(value).toBeCloseTo(2 * expected[index]!, 6));
    });
    it("keeps transmission without a volume thin and unabsorbed", async () => {
        const [sampleOne] = await build([byName(sample, "R1_Sample_1.0")]);
        expect(sampleOne!.header?.thinSurface).toBe(true);
        expect(xyz(sampleOne!.basic.volumeAbsorption)).toEqual([0, 0, 0]);
        expect(xyz(sampleOne!.basic.transmission)).toEqual([0.1, 0.5, 0.9]);
    });
});

describe("KHR_materials_ior (IORTestGrid)", () => {
    const sample = samples.IORTestGrid as GltfMaterialInput[];
    it("sets the header IoR, and leaves the default when the extension is absent", async () => {
        const names = ["IOR1.0_Black_R0_M0_T0_S0.25", "IOR1.33_Black_R0_M0_T0_S0.25", "IOR1.5_Black_R0_M0_T0_S0.25", "IOR2.42_Black_R0_M0_T0_S1"];
        const materials = await build(names.map((name) => byName(sample, name)));
        expect(materials.map((material) => material.header?.ior)).toEqual([1, 1.33, undefined, 2.42]);
    });
    it("maps the infinite index 0 to 1000 and rejects indices below 1", async () => {
        const [infinite] = await build([{ extensions: { KHR_materials_ior: { ior: 0 } } }]);
        expect(infinite!.header?.ior).toBe(1000);
        // The header stores the IoR as fp16 (packedData.z); 1000 survives exactly, so F0 = (999/1001)^2 ~ 0.996.
        const stored = float16ToFloat32(packMaterialHeader({ materialType: MaterialType.Standard, ior: 1000 })[2]! & 0xffff);
        expect(stored).toBe(1000);
        expect(((stored - 1) / (stored + 1)) ** 2).toBeCloseTo(0.996, 3);
        await expect(build([{ extensions: { KHR_materials_ior: { ior: 0.5 } } }])).rejects.toThrow("at least 1");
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
    it("drops a texture on another UV set or transform instead of failing the import", () => {
        const onSecondSet = { extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: { index: 0, texCoord: 1 } } } };
        expect(() => getGltfMaterialUvTransform(onSecondSet)).not.toThrow();
        expect(getGltfTransmission(onSecondSet, 0)!.texture).toBeUndefined();
        const scaled = { index: 0, extensions: { KHR_texture_transform: { scale: [2, 2] } } };
        const otherTransform = { pbrMetallicRoughness: { baseColorTexture: { index: 1 } }, extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: scaled } } };
        expect(getGltfTransmission(otherTransform, 0)!.texture).toBeUndefined();
        const sameTransform = { pbrMetallicRoughness: { baseColorTexture: { ...scaled, index: 1 } }, extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: scaled } } };
        expect(getGltfTransmission(sameTransform, 0)!.texture).toBe(scaled);
    });
    it("bakes the transform of a transmissionTexture that is the only textured slot", () => {
        const scaled = { index: 0, extensions: { KHR_texture_transform: { scale: [2, 3] } } };
        const sole = { extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: scaled } } };
        expect(getGltfMaterialUvTransform(sole).scale).toEqual([2, 3]);
        expect(getGltfTransmission(sole, 0)!.texture).toBe(scaled);
    });
    it("counts dropped transmissionTextures in the import notes", async () => {
        const notes: Record<string, number> = {};
        const dropped = { extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: { index: 0, texCoord: 1 } } } };
        await buildGltfMaterials([dropped, dropped, { pbrMetallicRoughness: { metallicFactor: 0 } }], [], new TextureManager(), false, notes);
        expect(notes).toEqual({ droppedTransmissionTextures: 2 });
    });
    it("packs the weight handle into the former padding without moving any field", () => {
        const plain = packBasicMaterialBlob({ materialType: MaterialType.Standard }, { specularTransmission: 1 });
        const textured = packBasicMaterialBlob({ materialType: MaterialType.Standard }, { specularTransmission: 1, texSpecularTransmission: 0x20000005 });
        expect(Array.from(textured.subarray(0, 112))).toEqual(Array.from(plain.subarray(0, 112)));
        expect(new DataView(textured.buffer).getUint32(112, true)).toBe(0x20000005);
        expect(Array.from(plain.subarray(112))).toEqual(new Array(16).fill(0));
    });
});
