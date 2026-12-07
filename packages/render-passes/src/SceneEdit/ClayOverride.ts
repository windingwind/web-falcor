/**
 * Graph-controlled ClayOverride material node (A429 / N6).
 *
 * Mirrors Blender/Cycles' `view_layer.material_override` clay render workflow: replaces all scene
 * materials with a texture-independent matte clay Principled BSDF (uniform albedo, high roughness,
 * zero metallic/specular-transmission/clearcoat/sheen/iridescence) while preserving alpha-cutout
 * silhouettes (`AlphaMode.Mask` via `header.alphaTextureHandle`) and optionally preserving emissive
 * light sources, glass/transmissive materials, and normal maps.
 *
 * Chains deterministically with `MaterialEdit` via `inState -> state -> materialState`, and uses
 * `Scene.markMaterialEditApplied()` / `Scene.restoreImportedMaterials()` so disabling or removing
 * the node cleanly restores the imported scene baseline.
 */
import {
    AlphaMode, FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection, ResourceFormat,
    float3, float4, registerRenderPass, type CompileData, type Device,
    type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

const kPassName = "ClayOverride";

export interface ClayOverrideParams {
    enabled: boolean;
    albedo: [number, number, number];
    roughness: number;
    metallic: number;
    ior: number;
    preserveCutouts: boolean;
    preserveEmissives: boolean;
    preserveGlass: boolean;
    preserveNormals: boolean;
    excludeMaterials: string[];
}

const kDefaults: ClayOverrideParams = {
    enabled: true,
    albedo: [0.65, 0.65, 0.65],
    roughness: 0.85,
    metallic: 0.0,
    ior: 1.45,
    preserveCutouts: true,
    preserveEmissives: true,
    preserveGlass: false,
    preserveNormals: false,
    excludeMaterials: [],
};

function parseStringList(value: unknown): string[] {
    if (!Array.isArray(value)) throw new Error(`expected an array of strings, got ${JSON.stringify(value)}`);
    const out: string[] = [];
    for (let i = 0; i < value.length; i++) {
        const item = value[i];
        if (typeof item !== "string" || item.length === 0) {
            throw new Error(`excludeMaterials[${i}] must be a non-empty string`);
        }
        out.push(item);
    }
    return out;
}

export class ClayOverride extends RenderPass {
    private mParams: ClayOverrideParams = {
        ...kDefaults,
        albedo: [...kDefaults.albedo],
        excludeMaterials: [],
    };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: ClayOverrideParams = {
            enabled: reader.boolean("enabled", cur.enabled),
            albedo: [...reader.vector3("albedo", cur.albedo as Vector3, 0, 1)] as [number, number, number],
            roughness: reader.number("roughness", cur.roughness, 0, 1),
            metallic: reader.number("metallic", cur.metallic, 0, 1),
            ior: reader.number("ior", cur.ior, 1, 10),
            preserveCutouts: reader.boolean("preserveCutouts", cur.preserveCutouts),
            preserveEmissives: reader.boolean("preserveEmissives", cur.preserveEmissives),
            preserveGlass: reader.boolean("preserveGlass", cur.preserveGlass),
            preserveNormals: reader.boolean("preserveNormals", cur.preserveNormals),
            excludeMaterials: reader.structured("excludeMaterials", cur.excludeMaterials, parseStringList),
        };
        reader.rejectUnknown();
        this.mParams = next;
    }

    override getProperties(): Properties {
        return new Properties({
            enabled: this.mParams.enabled,
            albedo: [...this.mParams.albedo],
            roughness: this.mParams.roughness,
            metallic: this.mParams.metallic,
            ior: this.mParams.ior,
            preserveCutouts: this.mParams.preserveCutouts,
            preserveEmissives: this.mParams.preserveEmissives,
            preserveGlass: this.mParams.preserveGlass,
            preserveNormals: this.mParams.preserveNormals,
            excludeMaterials: [...this.mParams.excludeMaterials],
        } as Record<string, PropertyValue>);
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inState", "Optional upstream MaterialEdit / ClayOverride state for deterministic chaining")
            .format(ResourceFormat.RGBA32Float)
            .flags(FieldFlags.Optional);
        r.addOutput("state", "ClayOverride ordering token (overriddenCount, enabled, 0, 1)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float);
        return r;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error(`${kPassName} requires a scene.`);
        const scene = this.scene;
        const chained = data.getTexture("inState") !== undefined;
        if (!chained) scene.restoreImportedMaterials();

        let overriddenCount = 0;
        const p = this.mParams;
        if (p.enabled) {
            const excluded = p.excludeMaterials.length > 0 ? new Set(p.excludeMaterials) : null;
            const count = scene.getMaterialCount();
            for (let index = 0; index < count; index++) {
                const mat = scene.getMaterial(index);
                if (excluded && mat.name && excluded.has(mat.name)) continue;

                const basic = mat.basic;
                const header = (mat.header ??= {});
                const snap = scene.importedBaseline.materials[index];
                const snapBasic = snap?.basic ?? basic;
                const snapHeader = snap?.header ?? header;

                const isGlass = (snapBasic.specularTransmission ?? 0) > 0 || Boolean(snapHeader.alphaBlend);
                if (p.preserveGlass && isGlass) continue;

                const origAlphaMode = snapHeader.alphaMode ?? header.alphaMode ?? AlphaMode.Opaque;
                const origAlphaTex = snapHeader.alphaTextureHandle ?? snapBasic.texBaseColor;

                // Preserve cutout alpha channel via header.alphaTextureHandle while stripping RGB baseColor texture.
                if (p.preserveCutouts && origAlphaMode === AlphaMode.Mask && origAlphaTex !== undefined) {
                    header.alphaMode = AlphaMode.Mask;
                    header.alphaTextureHandle = origAlphaTex;
                    if (snapHeader.alphaThreshold !== undefined) header.alphaThreshold = snapHeader.alphaThreshold;
                } else if (!p.preserveCutouts) {
                    header.alphaMode = AlphaMode.Opaque;
                    header.alphaTextureHandle = 0;
                    header.alphaBlend = false;
                }

                const origAlpha = snapBasic.baseColor?.w ?? 1;
                basic.baseColor = new float4(p.albedo[0], p.albedo[1], p.albedo[2], origAlpha);
                basic.texBaseColor = undefined;
                basic.applyBaseColorFactor = false;

                basic.specular = new float4(0, p.roughness, p.metallic, 0);
                basic.texSpecular = undefined;
                basic.applyMetalRoughFactors = false;

                basic.specularTransmission = 0;
                basic.diffuseTransmission = 0;
                basic.texTransmission = undefined;
                basic.transmission = new float3(0, 0, 0);

                if (!p.preserveNormals) {
                    basic.texNormalMap = undefined;
                }

                const isEmissive = Boolean(snapHeader.emissive)
                    || snapBasic.texEmissive !== undefined
                    || (snapBasic.emissive !== undefined
                        && (snapBasic.emissiveFactor ?? 1) > 0
                        && (snapBasic.emissive.x > 0 || snapBasic.emissive.y > 0 || snapBasic.emissive.z > 0));
                if (!p.preserveEmissives || !isEmissive) {
                    basic.texEmissive = undefined;
                    basic.emissive = new float3(0, 0, 0);
                    basic.emissiveFactor = 0;
                    header.emissive = false;
                }

                header.ior = p.ior;
                // Clear glossy/coat/sheen/iridescence extensions while keeping BaseColor UV transform for cutouts.
                const prevExt = mat.extension as Record<string, unknown> | undefined;
                if (p.preserveCutouts && prevExt && prevExt["uvTransform"] !== undefined) {
                    mat.extension = { uvTransform: prevExt["uvTransform"] } as typeof mat.extension;
                } else {
                    mat.extension = undefined;
                }

                scene.updateMaterial(index);
                scene.markMaterialEditApplied(index);
                overriddenCount++;
            }
        }

        const out = data.getTexture("state");
        if (out) context.clearTexture(out, [overriddenCount, p.enabled ? 1 : 0, 0, 1]);
    }
}

registerRenderPass(kPassName, (device, properties) => new ClayOverride(device, properties), {
    desc: "Texture-independent matte clay material override preserving alpha-cutout silhouettes and optional emissives/glass.",
});
