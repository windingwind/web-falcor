/** Edits existing glTF metal-rough factors, preserving textures and material identity. */

import { MaterialType, ShadingModel, float4, type Scene, type SceneMaterialDesc } from "@web-falcor/falcor";
import type { ObjectMaterials } from "./material-objects.js";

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

/** Closed rejection codes of the name-based material call (6.1 material transfer). */
export type MaterialErrorCode =
    | "unknown_object" | "unknown_material" | "ambiguous_material" | "unsupported_material"
    | "unsupported_param" | "param_out_of_range";

export class MaterialInputError extends Error {
    constructor(readonly code: MaterialErrorCode, readonly materials?: readonly string[]) {
        super(code);
    }
}

/** A material addressed by its object (glTF node name) and/or its own name or scene index. */
export interface MaterialTarget {
    readonly object?: string;
    readonly material?: string | number;
}

/** Factor edit of one material; baseColor is RGB, alpha keeps the imported value. */
export interface MaterialFactors {
    readonly baseColor?: readonly [number, number, number];
    readonly roughness?: number;
    readonly metallic?: number;
}

const kObjects = new WeakMap<Scene, ObjectMaterials>();
const kCurrent = new WeakMap<Scene, Map<number, ItemMaterialEdit>>();

/** Record the named objects of a freshly loaded glTF scene and forget earlier edits. */
export function rememberObjectMaterials(scene: Scene, objects: ObjectMaterials): void {
    kObjects.set(scene, objects);
    kCurrent.delete(scene);
}

/** Scene material names in index order (an unnamed material is ""). */
export function materialNames(scene: Scene): string[] {
    return scene.materials.map((material) => material.name ?? "");
}

/** Model-facing view: named objects, their materials and current factors, and whether a material is shared. */
export function listObjectMaterials(scene: Scene) {
    const objects = kObjects.get(scene);
    const factors = listItemMaterials(scene);
    return [...(objects?.objects ?? new Map<string, readonly number[]>())].map(([object, ids]) => ({
        object,
        materials: ids.map((index) => {
            const { name, metalRough, baseColor, roughness, metallic } = factors[index]!;
            return { name, editable: metalRough, shared: (objects!.users.get(index) ?? 0) > 1,
                baseColor: baseColor.slice(0, 3), roughness, metallic };
        }),
    }));
}

function resolveTarget(scene: Scene, target: MaterialTarget): number {
    if (!target || typeof target !== "object" || Array.isArray(target)) throw new MaterialInputError("unknown_material");
    const names = materialNames(scene);
    const byRef = (pool: readonly number[], ref: string | number): number => {
        const hits = typeof ref === "number" ? pool.filter((i) => i === ref) : pool.filter((i) => names[i] === ref);
        if (hits.length === 0) throw new MaterialInputError("unknown_material");
        if (hits.length > 1) throw new MaterialInputError("ambiguous_material", hits.map((i) => names[i]!));
        return hits[0]!;
    };
    if (target.object !== undefined) {
        const ids = kObjects.get(scene)?.objects.get(String(target.object));
        if (!ids) throw new MaterialInputError("unknown_object");
        if (target.material !== undefined) return byRef(ids, target.material);
        if (ids.length > 1) throw new MaterialInputError("ambiguous_material", ids.map((i) => names[i]!));
        return ids[0]!;
    }
    if (target.material === undefined) throw new MaterialInputError("unknown_material");
    return byRef([...names.keys()], target.material);
}

function factor(value: unknown): number {
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) {
        throw new MaterialInputError("param_out_of_range");
    }
    return value;
}

/** Edit one material's factors on top of the current edits; returns the factors before and after. */
export function setMaterial(scene: Scene, target: MaterialTarget, factors: MaterialFactors) {
    const index = resolveTarget(scene, target);
    if (!factors || typeof factors !== "object" || Array.isArray(factors)) throw new MaterialInputError("unsupported_param");
    const keys = Object.keys(factors);
    if (!keys.length || keys.some((key) => !["baseColor", "roughness", "metallic"].includes(key))) {
        throw new MaterialInputError("unsupported_param");
    }
    const before = listItemMaterials(scene)[index]!;
    if (!before.metalRough) throw new MaterialInputError("unsupported_material");
    const current = new Map(kCurrent.get(scene) ?? []);
    const previous = current.get(index) ?? { index };
    let baseColor = previous.baseColor;
    if (factors.baseColor !== undefined) {
        if (!Array.isArray(factors.baseColor) || factors.baseColor.length !== 3) throw new MaterialInputError("param_out_of_range");
        const original = scene.getMaterial(index).basic.baseColor;
        baseColor = [factor(factors.baseColor[0]), factor(factors.baseColor[1]), factor(factors.baseColor[2]), previous.baseColor?.[3] ?? original?.w ?? 1];
    }
    const edit: ItemMaterialEdit = {
        index,
        ...(baseColor !== undefined ? { baseColor } : {}),
        ...(factors.roughness !== undefined ? { roughness: factor(factors.roughness) } : previous.roughness !== undefined ? { roughness: previous.roughness } : {}),
        ...(factors.metallic !== undefined ? { metallic: factor(factors.metallic) } : previous.metallic !== undefined ? { metallic: previous.metallic } : {}),
    };
    current.set(index, edit);
    setItemMaterials(scene, [...current.values()]);
    kCurrent.set(scene, current);
    const after = listItemMaterials(scene)[index]!;
    const view = (m: typeof before) => ({ baseColor: m.baseColor.slice(0, 3), roughness: m.roughness, metallic: m.metallic });
    return { index, name: before.name, before: view(before), after: view(after) };
}

/** Restore every imported factor (the start state of an episode). */
export function resetMaterials(scene: Scene): void {
    setItemMaterials(scene, []);
    kCurrent.delete(scene);
}

/** The index-based whole-list call; keeps the name-based call's current edits in step with it. */
export function setMaterialList(scene: Scene, edits: readonly ItemMaterialEdit[]): number[] {
    const indices = setItemMaterials(scene, edits);
    kCurrent.set(scene, new Map(edits.map((edit) => [edit.index, edit])));
    return indices;
}

// ---- Program edits (ir.materials): a replayable list applied on top of the item edits at every render ----

/** A rejected material program; the driver answers { ok: false, errors: [message] } like a rejected lighting program. */
export class MaterialProgramError extends Error {}

const kMaterialId = /^material:(0|[1-9][0-9]*)$/;
const kPatchKeys = ["baseColor", "roughness", "metallic"];

function programFactor(value: unknown, label: string): number {
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) {
        throw new MaterialProgramError(`${label} must be a number in [0, 1].`);
    }
    return value;
}

/** Item edits plus the program's ops, in order; validates everything and writes nothing. */
export function resolveMaterialProgram(scene: Scene, ops: unknown): Map<number, ItemMaterialEdit> {
    const merged = new Map(kCurrent.get(scene) ?? []);
    if (ops === undefined) return merged;
    if (!Array.isArray(ops)) throw new MaterialProgramError("materials: expected an ordered array.");
    const editable = listItemMaterials(scene);
    for (const op of ops) {
        if (!op || typeof op !== "object" || Array.isArray(op) || (op as { op?: unknown }).op !== "set_material") {
            throw new MaterialProgramError("materials: unknown operation.");
        }
        const { material_id: id, patch } = op as { material_id?: unknown; patch?: unknown };
        const match = typeof id === "string" ? kMaterialId.exec(id) : null;
        const index = match ? Number(match[1]) : -1;
        if (!match || index >= editable.length) throw new MaterialProgramError(`materials: unknown material id ${JSON.stringify(id)}.`);
        if (!editable[index]!.metalRough) throw new MaterialProgramError(`materials: ${id} is not a standard metal-rough material.`);
        if (!patch || typeof patch !== "object" || Array.isArray(patch)) throw new MaterialProgramError("materials: patch must be an object.");
        const keys = Object.keys(patch);
        if (!keys.length || keys.some((key) => !kPatchKeys.includes(key))) {
            throw new MaterialProgramError("materials: patch takes baseColor, roughness and/or metallic.");
        }
        const p = patch as { baseColor?: unknown; roughness?: unknown; metallic?: unknown };
        const previous = merged.get(index) ?? { index };
        let baseColor = previous.baseColor;
        if (p.baseColor !== undefined) {
            if (!Array.isArray(p.baseColor) || p.baseColor.length !== 3) throw new MaterialProgramError("baseColor must be RGB.");
            const alpha = previous.baseColor?.[3] ?? editable[index]!.baseColor[3]!;
            baseColor = [programFactor(p.baseColor[0], "red"), programFactor(p.baseColor[1], "green"), programFactor(p.baseColor[2], "blue"), alpha];
        }
        merged.set(index, {
            index,
            ...(baseColor !== undefined ? { baseColor } : {}),
            ...(p.roughness !== undefined ? { roughness: programFactor(p.roughness, "roughness") } : previous.roughness !== undefined ? { roughness: previous.roughness } : {}),
            ...(p.metallic !== undefined ? { metallic: programFactor(p.metallic, "metallic") } : previous.metallic !== undefined ? { metallic: previous.metallic } : {}),
        });
    }
    return merged;
}

/** Write a resolved plan: materials outside it go back to their imported factors. No write when nothing was ever edited. */
export function applyMaterialPlan(scene: Scene, plan: ReadonlyMap<number, ItemMaterialEdit>): void {
    if (!plan.size && !kOriginals.has(scene)) return;
    setItemMaterials(scene, [...plan.values()]);
}

/** Read-only listing after a program (the material tools' query): one entry per scene material. */
export function listMaterialProgram(scene: Scene, ops: unknown) {
    const plan = resolveMaterialProgram(scene, ops);
    const originals = kOriginals.get(scene);
    const objects = kObjects.get(scene);
    const owners = new Map<number, string[]>();
    for (const [object, ids] of objects?.objects ?? []) for (const id of ids) owners.set(id, [...(owners.get(id) ?? []), object]);
    return scene.materials.map((material, index) => {
        const imported = originals?.get(index) ?? material.basic;
        const edit = plan.get(index);
        const color = edit?.baseColor ?? (imported.baseColor ? [imported.baseColor.x, imported.baseColor.y, imported.baseColor.z, imported.baseColor.w] : [1, 1, 1, 1]);
        return {
            id: `material:${index}`, name: material.name ?? "", objects: owners.get(index) ?? [],
            shared: (objects?.users.get(index) ?? 0) > 1, editable: isMetalRough(material),
            baseColor: color.slice(0, 3),
            roughness: edit?.roughness ?? imported.specular?.y ?? 0.5,
            metallic: edit?.metallic ?? imported.specular?.z ?? 0,
        };
    });
}
