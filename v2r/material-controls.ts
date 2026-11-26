/** Edits existing glTF metal-rough factors, preserving textures and material identity. */

import { MaterialType, ShadingModel, float4, type Scene, type SceneMaterialDesc } from "@web-falcor/falcor";

type Color = readonly [number, number, number, number];

/** Replace a material's factors by scene index. Indices are stable within a loaded scene. */
export interface ItemMaterialEdit {
    readonly index: number;
    readonly baseColor?: Color;
    readonly metallic?: number;
    readonly roughness?: number;
}

const kOriginals = new WeakMap<Scene, Map<number, SceneMaterialDesc["basic"]>>();

function unit(value: number, label: string): number {
    if (!Number.isFinite(value) || value < 0 || value > 1) throw new Error(`${label} must be in [0, 1].`);
    return value;
}

function isMetalRough(material: SceneMaterialDesc): boolean {
    return (material.header?.materialType ?? MaterialType.Standard) === MaterialType.Standard &&
        (material.basic.shadingModel ?? ShadingModel.MetalRough) === ShadingModel.MetalRough;
}

/** Model-facing list of material indices and editable factors. */
export function listItemMaterials(scene: Scene) {
    return scene.materials.map((material, index) => {
        const color = material.basic.baseColor;
        return {
            index, name: material.name ?? "", metalRough: isMetalRough(material),
            baseColor: color ? [color.x, color.y, color.z, color.w] : [1, 1, 1, 1],
            roughness: material.basic.specular?.y ?? 0.5,
            metallic: material.basic.specular?.z ?? 0,
        };
    });
}

/** Validate all edits before writing any. An empty list restores the imported factors. */
export function setItemMaterials(scene: Scene, edits: readonly ItemMaterialEdit[]): number[] {
    if (!Array.isArray(edits)) throw new Error("Material edits must be an array.");
    const originals = kOriginals.get(scene) ?? new Map();
    const prepared = new Map<number, SceneMaterialDesc["basic"]>();
    for (const edit of edits) {
        if (!edit || !Number.isInteger(edit.index) || edit.index < 0 || edit.index >= scene.getMaterialCount() ||
            prepared.has(edit.index)) throw new Error("Material indices must be valid and unique.");
        const material = scene.getMaterial(edit.index);
        if (!isMetalRough(material)) throw new Error(`Material ${edit.index} is not a standard metal-rough surface.`);
        const original = originals.get(edit.index) ?? material.basic;
        const basic = { ...original };
        const specular = original.specular ?? new float4(0, 0.5, 0, 0);
        if (edit.baseColor !== undefined) {
            if (!Array.isArray(edit.baseColor) || edit.baseColor.length !== 4) throw new Error("baseColor requires RGBA.");
            const [r, g, b, a] = edit.baseColor;
            basic.baseColor = new float4(unit(r, "red"), unit(g, "green"), unit(b, "blue"), unit(a, "alpha"));
            basic.texBaseColor = original.unfactoredBaseColor ?? original.texBaseColor;
            basic.applyBaseColorFactor = true;
        }
        if (edit.roughness !== undefined || edit.metallic !== undefined) {
            basic.texSpecular = original.unfactoredMetalRough ?? original.texSpecular;
            basic.applyMetalRoughFactors = true;
            basic.specular = new float4(
                specular.x, edit.roughness === undefined ? specular.y : unit(edit.roughness, "roughness"),
                edit.metallic === undefined ? specular.z : unit(edit.metallic, "metallic"), specular.w,
            );
        }
        prepared.set(edit.index, basic);
    }
    for (const index of new Set([...originals.keys(), ...prepared.keys()])) {
        const material = scene.getMaterial(index);
        if (!originals.has(index)) originals.set(index, material.basic);
        material.basic = prepared.get(index) ?? originals.get(index)!;
        scene.updateMaterial(index);
    }
    kOriginals.set(scene, originals);
    return [...prepared.keys()];
}
