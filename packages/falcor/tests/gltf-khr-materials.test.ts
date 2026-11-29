/** glTF material extensions, checked against the material definitions of the Khronos sample models. */
import { describe, expect, it } from "vitest";
import samples from "./fixtures/khronos/materials.json" with { type: "json" };
import { buildGltfMaterials, convertGltfTexturePixels, GltfTextureRole, type GltfMaterialInput } from "../src/Scene/Importer/GltfMaterialTextures.js";
import { AlphaMode } from "../src/Scene/Material/MaterialData.js";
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
