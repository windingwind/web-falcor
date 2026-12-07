/**
 * Graph-controlled material parameter override node (A223 / D146 / G42).
 * Targets one material (by index, name, or object) or all materials ("All" for clay-look / global overrides).
 * Reads the scene's documented read-only `scene.importedBaseline` (no module-level globals) and chains
 * deterministically via `inState -> state` into downstream lighting/shading passes.
 */
import {
    FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection, ResourceFormat,
    float3, float4, registerRenderPass, type BasicMaterialDesc, type CompileData, type Device,
    type ImportedMaterialBaseline, type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

export type MaterialTargetMode = "Index" | "Name" | "Object" | "All";

const kPassName = "MaterialEdit";
const kTargetModes = ["Index", "Name", "Object", "All"] as const;
const kMaxColor = 1e6;

interface MaterialEditParams {
    enabled: boolean;
    targetMode: MaterialTargetMode;
    materialIndex: number;
    materialName: string;
    objectName: string;
    preserveTextures: boolean;
    baseColor?: [number, number, number] | [number, number, number, number];
    metallic?: number;
    roughness?: number;
    ior?: number;
    specularTransmission?: number;
    diffuseTransmission?: number;
    transmissionColor?: [number, number, number];
    emissiveColor?: [number, number, number];
    emissiveFactor?: number;
    doubleSided?: boolean;
    thinSurface?: boolean;
    iridescenceFactor?: number;
    iridescenceIor?: number;
    iridescenceThicknessMinimum?: number;
    iridescenceThicknessMaximum?: number;
    dispersion?: number;
}

const kDefaults: MaterialEditParams = {
    enabled: true,
    targetMode: "Index",
    materialIndex: 0,
    materialName: "",
    objectName: "",
    preserveTextures: true,
};

function readOptionalNumber(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: number | undefined,
    min: number,
    max: number,
): number | undefined {
    if (!props.has(key)) return current;
    return reader.number(key, current ?? min, min, max);
}

function readOptionalBoolean(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: boolean | undefined,
): boolean | undefined {
    if (!props.has(key)) return current;
    return reader.boolean(key, current ?? false);
}

function readOptionalVec3(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: [number, number, number] | undefined,
    min: number,
    max: number,
): [number, number, number] | undefined {
    if (!props.has(key)) return current;
    return [...reader.vector3(key, (current ?? [0, 0, 0]) as Vector3, min, max)] as [number, number, number];
}

function readOptionalColor(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: [number, number, number] | [number, number, number, number] | undefined,
): [number, number, number] | [number, number, number, number] | undefined {
    if (!props.has(key)) return current;
    const list = reader.numberList(key, current ?? [1, 1, 1], 0, 1, 3, 4);
    return (list.length === 4 ? [list[0]!, list[1]!, list[2]!, list[3]!] : [list[0]!, list[1]!, list[2]!]) as
        | [number, number, number]
        | [number, number, number, number];
}

function readString(reader: PropertyReader, key: string, current: string): string {
    return reader.structured(key, current, (v) => {
        if (typeof v !== "string") throw new Error(`expected a string, got ${JSON.stringify(v)}`);
        return v;
    });
}

function readStringEnum<T extends string>(reader: PropertyReader, key: string, current: T, allowed: readonly T[]): T {
    return reader.structured(key, current, (v) => {
        if (typeof v !== "string" || !(allowed as readonly string[]).includes(v)) {
            throw new Error(`expected one of ${allowed.join(", ")}, got ${JSON.stringify(v)}`);
        }
        return v as T;
    });
}

function cloneBaselineBasic(src: Readonly<BasicMaterialDesc>): BasicMaterialDesc {
    return {
        ...src,
        ...(src.baseColor && { baseColor: new float4(src.baseColor.x, src.baseColor.y, src.baseColor.z, src.baseColor.w) }),
        ...(src.specular && { specular: new float4(src.specular.x, src.specular.y, src.specular.z, src.specular.w) }),
        ...(src.emissive && { emissive: new float3(src.emissive.x, src.emissive.y, src.emissive.z) }),
        ...(src.transmission && { transmission: new float3(src.transmission.x, src.transmission.y, src.transmission.z) }),
        ...(src.volumeAbsorption && { volumeAbsorption: new float3(src.volumeAbsorption.x, src.volumeAbsorption.y, src.volumeAbsorption.z) }),
        ...(src.volumeScattering && { volumeScattering: new float3(src.volumeScattering.x, src.volumeScattering.y, src.volumeScattering.z) }),
    };
}

function restoreAllMaterialsFromBaseline(scene: Scene): void {
    const baseline = scene.importedBaseline.materials;
    for (let i = 0; i < baseline.length && i < scene.getMaterialCount(); i++) {
        const snap: ImportedMaterialBaseline = baseline[i]!;
        const mat = scene.getMaterial(i);
        mat.header = { ...snap.header };
        mat.basic = cloneBaselineBasic(snap.basic);
        mat.extension = snap.extension ? { ...snap.extension } : undefined;
        scene.updateMaterial(i);
    }
}

export class MaterialEdit extends RenderPass {
    private mParams: MaterialEditParams = { ...kDefaults };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: MaterialEditParams = {
            enabled: reader.boolean("enabled", cur.enabled),
            targetMode: readStringEnum(reader, "targetMode", cur.targetMode, kTargetModes),
            materialIndex: reader.integer("materialIndex", cur.materialIndex, 0, 1_000_000),
            materialName: readString(reader, "materialName", cur.materialName),
            objectName: readString(reader, "objectName", cur.objectName),
            preserveTextures: reader.boolean("preserveTextures", cur.preserveTextures),
            baseColor: readOptionalColor(reader, properties, "baseColor", cur.baseColor),
            metallic: readOptionalNumber(reader, properties, "metallic", cur.metallic, 0, 1),
            roughness: readOptionalNumber(reader, properties, "roughness", cur.roughness, 0, 1),
            ior: readOptionalNumber(reader, properties, "ior", cur.ior, 1, 10),
            specularTransmission: readOptionalNumber(reader, properties, "specularTransmission", cur.specularTransmission, 0, 1),
            diffuseTransmission: readOptionalNumber(reader, properties, "diffuseTransmission", cur.diffuseTransmission, 0, 1),
            transmissionColor: readOptionalVec3(reader, properties, "transmissionColor", cur.transmissionColor, 0, 1),
            emissiveColor: readOptionalVec3(reader, properties, "emissiveColor", cur.emissiveColor, 0, kMaxColor),
            emissiveFactor: readOptionalNumber(reader, properties, "emissiveFactor", cur.emissiveFactor, 0, kMaxColor),
            doubleSided: readOptionalBoolean(reader, properties, "doubleSided", cur.doubleSided),
            thinSurface: readOptionalBoolean(reader, properties, "thinSurface", cur.thinSurface),
            iridescenceFactor: readOptionalNumber(reader, properties, "iridescenceFactor", cur.iridescenceFactor, 0, 1),
            iridescenceIor: readOptionalNumber(reader, properties, "iridescenceIor", cur.iridescenceIor, 1, 10),
            iridescenceThicknessMinimum: readOptionalNumber(reader, properties, "iridescenceThicknessMinimum", cur.iridescenceThicknessMinimum, 0, 1e4),
            iridescenceThicknessMaximum: readOptionalNumber(reader, properties, "iridescenceThicknessMaximum", cur.iridescenceThicknessMaximum, 0, 1e4),
            dispersion: readOptionalNumber(reader, properties, "dispersion", cur.dispersion, 0, 100),
        };
        reader.rejectUnknown();
        this.mParams = next;
    }

    override getProperties(): Properties {
        const out: Record<string, unknown> = {
            enabled: this.mParams.enabled,
            targetMode: this.mParams.targetMode,
            materialIndex: this.mParams.materialIndex,
            materialName: this.mParams.materialName,
            objectName: this.mParams.objectName,
            preserveTextures: this.mParams.preserveTextures,
        };
        const optionalKeys: (keyof MaterialEditParams)[] = [
            "baseColor", "metallic", "roughness", "ior", "specularTransmission", "diffuseTransmission",
            "transmissionColor", "emissiveColor", "emissiveFactor", "doubleSided", "thinSurface",
            "iridescenceFactor", "iridescenceIor", "iridescenceThicknessMinimum", "iridescenceThicknessMaximum", "dispersion",
        ];
        for (const key of optionalKeys) {
            const val = this.mParams[key];
            if (val !== undefined) out[key] = Array.isArray(val) ? [...val] : val;
        }
        return new Properties(out as Record<string, PropertyValue>);
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inState", "Optional upstream MaterialEdit state for deterministic edit chaining")
            .format(ResourceFormat.RGBA32Float)
            .flags(FieldFlags.Optional);
        r.addOutput("state", "MaterialEdit ordering token (editedCount, enabled, 0, 1)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float);
        return r;
    }

    private resolveTargets(scene: Scene): number[] {
        const p = this.mParams;
        const count = scene.getMaterialCount();
        switch (p.targetMode) {
            case "All":
                return Array.from({ length: count }, (_, i) => i);
            case "Index":
                if (p.materialIndex < 0 || p.materialIndex >= count) {
                    throw new Error(`${kPassName}: materialIndex ${p.materialIndex} out of range [0, ${count - 1}]`);
                }
                return [p.materialIndex];
            case "Name": {
                if (!p.materialName) throw new Error(`${kPassName}: materialName must be non-empty when targetMode is 'Name'`);
                const matches: number[] = [];
                for (let i = 0; i < count; i++) {
                    if (scene.getMaterial(i).name === p.materialName) matches.push(i);
                }
                if (matches.length === 0) throw new Error(`${kPassName}: unknown materialName '${p.materialName}'`);
                return matches;
            }
            case "Object": {
                if (!p.objectName) throw new Error(`${kPassName}: objectName must be non-empty when targetMode is 'Object'`);
                const objects = scene.getObjectMaterials().objects;
                const ids = objects.get(p.objectName);
                if (!ids || ids.length === 0) throw new Error(`${kPassName}: unknown objectName '${p.objectName}'`);
                return [...ids];
            }
        }
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error(`${kPassName} requires a scene.`);
        const scene = this.scene;
        const chained = data.getTexture("inState") !== undefined;
        // Head of chain restores imported baseline first so removing/disabling nodes never leaves stale edits.
        if (!chained) restoreAllMaterialsFromBaseline(scene);

        let editedCount = 0;
        const p = this.mParams;
        if (p.enabled) {
            const targets = this.resolveTargets(scene);
            for (const index of targets) {
                const mat = scene.getMaterial(index);
                const basic = mat.basic;
                const header = (mat.header ??= {});
                const snap = scene.importedBaseline.materials[index];

                if (p.baseColor !== undefined) {
                    const alpha = p.baseColor.length === 4 ? p.baseColor[3]! : (basic.baseColor?.w ?? 1);
                    basic.baseColor = new float4(p.baseColor[0], p.baseColor[1], p.baseColor[2], alpha);
                    if (p.preserveTextures) {
                        basic.texBaseColor = snap?.basic.unfactoredBaseColor ?? snap?.basic.texBaseColor ?? basic.texBaseColor;
                        basic.applyBaseColorFactor = true;
                    } else {
                        basic.texBaseColor = undefined;
                        basic.applyBaseColorFactor = false;
                    }
                }
                if (p.roughness !== undefined || p.metallic !== undefined) {
                    const sp = basic.specular ?? new float4(0, 0.5, 0, 0);
                    basic.specular = new float4(
                        sp.x,
                        p.roughness ?? sp.y,
                        p.metallic ?? sp.z,
                        sp.w,
                    );
                    if (p.preserveTextures) {
                        basic.texSpecular = snap?.basic.unfactoredMetalRough ?? snap?.basic.texSpecular ?? basic.texSpecular;
                        basic.applyMetalRoughFactors = true;
                    } else {
                        basic.texSpecular = undefined;
                        basic.applyMetalRoughFactors = false;
                    }
                }
                if (p.ior !== undefined) header.ior = p.ior;
                if (p.specularTransmission !== undefined) basic.specularTransmission = p.specularTransmission;
                if (p.diffuseTransmission !== undefined) basic.diffuseTransmission = p.diffuseTransmission;
                if (p.transmissionColor !== undefined) {
                    basic.transmission = new float3(p.transmissionColor[0], p.transmissionColor[1], p.transmissionColor[2]);
                    if (!p.preserveTextures) basic.texTransmission = undefined;
                }
                if (p.emissiveColor !== undefined) {
                    basic.emissive = new float3(p.emissiveColor[0], p.emissiveColor[1], p.emissiveColor[2]);
                    if (!p.preserveTextures) basic.texEmissive = undefined;
                }
                if (p.emissiveFactor !== undefined) basic.emissiveFactor = p.emissiveFactor;
                if (p.emissiveColor !== undefined || p.emissiveFactor !== undefined) {
                    const e = basic.emissive;
                    const k = basic.emissiveFactor ?? 1;
                    header.emissive = basic.texEmissive !== undefined || (!!e && k > 0 && (e.x > 0 || e.y > 0 || e.z > 0));
                }
                if (p.doubleSided !== undefined) header.doubleSided = p.doubleSided;
                if (p.thinSurface !== undefined) header.thinSurface = p.thinSurface;
                if (
                    p.iridescenceFactor !== undefined ||
                    p.iridescenceIor !== undefined ||
                    p.iridescenceThicknessMinimum !== undefined ||
                    p.iridescenceThicknessMaximum !== undefined ||
                    p.dispersion !== undefined
                ) {
                    const ext = { ...(mat.extension as Record<string, unknown> | undefined) };
                    if (
                        p.iridescenceFactor !== undefined ||
                        p.iridescenceIor !== undefined ||
                        p.iridescenceThicknessMinimum !== undefined ||
                        p.iridescenceThicknessMaximum !== undefined
                    ) {
                        const prev = (ext["iridescence"] as Record<string, unknown> | undefined) ?? {
                            factor: 0, ior: 1.3, thicknessMinimum: 100, thicknessMaximum: 400,
                        };
                        ext["iridescence"] = {
                            ...prev,
                            ...(p.iridescenceFactor !== undefined && { factor: p.iridescenceFactor }),
                            ...(p.iridescenceIor !== undefined && { ior: p.iridescenceIor }),
                            ...(p.iridescenceThicknessMinimum !== undefined && { thicknessMinimum: p.iridescenceThicknessMinimum }),
                            ...(p.iridescenceThicknessMaximum !== undefined && { thicknessMaximum: p.iridescenceThicknessMaximum }),
                        };
                    }
                    if (p.dispersion !== undefined) ext["dispersion"] = p.dispersion;
                    mat.extension = ext as typeof mat.extension;
                }
                scene.updateMaterial(index);
                editedCount++;
            }
        }

        const out = data.getTexture("state");
        if (out) context.clearTexture(out, [editedCount, p.enabled ? 1 : 0, 0, 1]);
    }
}

registerRenderPass("MaterialEdit", (device, properties) => new MaterialEdit(device, properties), {
    desc: "Graph-controlled non-destructive material parameter override (index/name/object/all, clay-look via preserveTextures=false)",
});
