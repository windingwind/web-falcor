/**
 * glTF material texture roles mapped to Falcor's texture-or-constant slots.
 * Textures are uploaded unfactored (raw sRGB/linear) and glTF multipliers are
 * applied as floating-point shader constants (BasicMaterialData / MaterialExtension),
 * avoiding CPU 8-bit quantization loss and duplicate texture allocations (A199).
 */
import type { GltfDecodedTexture } from "./GltfTextureImage.js";
import { float3, float4 } from "../../Utils/Math/Vector.js";
import { Logger } from "../../Utils/Logger.js";
import {
    TextureSlot,
    kTextureSlotCount,
    type MaterialExtensionDesc,
    type TextureSlotMapping,
} from "../Material/MaterialExtension.js";
import { AlphaMode, ShadingModel, TextureHandleMode, packTextureHandle } from "../Material/MaterialData.js";
import type { TextureManager } from "../Material/TextureManager.js";
import type { SceneMaterialDesc } from "../Scene.js";

/** Single texture reference; the renderer currently retains one vertex UV set. */
export interface GltfMaterialTextureInfo {
    readonly index: number;
    readonly texCoord?: number;
    readonly scale?: number;
    /** glTF 2.0 occlusionTexture.strength in [0, 1] (default 1). */
    readonly strength?: number;
    readonly extensions?: { KHR_texture_transform?: { offset?: number[]; scale?: number[]; rotation?: number; texCoord?: number } };
}

/** Core metallic/roughness material fields supported by this adapter. */
export interface GltfMaterialInput {
    readonly name?: string;
    readonly pbrMetallicRoughness?: {
        baseColorFactor?: number[];
        roughnessFactor?: number;
        metallicFactor?: number;
        baseColorTexture?: GltfMaterialTextureInfo;
        metallicRoughnessTexture?: GltfMaterialTextureInfo;
    };
    readonly normalTexture?: GltfMaterialTextureInfo;
    readonly occlusionTexture?: GltfMaterialTextureInfo;
    readonly emissiveTexture?: GltfMaterialTextureInfo;
    readonly emissiveFactor?: number[];
    readonly doubleSided?: boolean;
    readonly alphaMode?: "OPAQUE" | "MASK" | "BLEND";
    readonly alphaCutoff?: number;
    readonly extras?: { readonly nestedPriority?: number };
    readonly extensions?: {
        KHR_materials_emissive_strength?: { emissiveStrength?: number };
        KHR_materials_unlit?: Record<string, never>;
        KHR_materials_ior?: { ior?: number };
        KHR_materials_anisotropy?: {
            anisotropyStrength?: number;
            anisotropyRotation?: number;
            anisotropyTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_sheen?: {
            sheenColorFactor?: number[];
            sheenColorTexture?: GltfMaterialTextureInfo;
            sheenRoughnessFactor?: number;
            sheenRoughnessTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_clearcoat?: {
            clearcoatFactor?: number;
            clearcoatTexture?: GltfMaterialTextureInfo;
            clearcoatRoughnessFactor?: number;
            clearcoatRoughnessTexture?: GltfMaterialTextureInfo;
            clearcoatNormalTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_pbrSpecularGlossiness?: {
            diffuseFactor?: number[];
            diffuseTexture?: GltfMaterialTextureInfo;
            specularFactor?: number[];
            glossinessFactor?: number;
            specularGlossinessTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_specular?: {
            specularFactor?: number;
            specularTexture?: GltfMaterialTextureInfo;
            specularColorFactor?: number[];
            specularColorTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_transmission?: { transmissionFactor?: number; transmissionTexture?: GltfMaterialTextureInfo };
        KHR_materials_diffuse_transmission?: {
            diffuseTransmissionFactor?: number;
            diffuseTransmissionTexture?: GltfMaterialTextureInfo;
            diffuseTransmissionColorFactor?: number[];
            diffuseTransmissionColorTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_volume?: {
            thicknessFactor?: number;
            thicknessTexture?: GltfMaterialTextureInfo;
            attenuationDistance?: number;
            attenuationColor?: number[];
        };
        KHR_materials_iridescence?: {
            iridescenceFactor?: number;
            iridescenceTexture?: GltfMaterialTextureInfo;
            iridescenceIor?: number;
            iridescenceThicknessMinimum?: number;
            iridescenceThicknessMaximum?: number;
            iridescenceThicknessTexture?: GltfMaterialTextureInfo;
        };
        KHR_materials_dispersion?: {
            dispersion?: number;
        };
    };
}

/** Sampling semantics are explicit, including linear data versus encoded color. */
export enum GltfTextureRole {
    BaseColor,
    MetalRough,
    Emissive,
    Normal,
    /** KHR_materials_transmission weight: linear R times the factor. */
    TransmissionWeight,
    /** KHR_materials_specular specularTexture: linear A times the factor, written to RGB. */
    SpecularFactor,
    /** KHR_materials_specular specularColorTexture: sRGB colour times the factor. */
    SpecularColor,
    /** KHR_materials_clearcoat clearcoatTexture: linear R times the factor, written to RGB. */
    ClearcoatFactor,
    /** KHR_materials_clearcoat clearcoatRoughnessTexture: linear G times the factor, written to RGB. */
    ClearcoatRoughness,
    /** KHR_materials_sheen sheenRoughnessTexture: linear A times the factor, written to RGB. */
    SheenRoughness,
    /** KHR_materials_anisotropy anisotropyTexture: linear RGB unchanged (RG direction, B strength). */
    AnisotropyData,
    /** glTF 2.0 occlusionTexture: linear R channel, modulated by occlusionStrength in shader. */
    Occlusion,
    /** KHR_materials_volume thicknessTexture: linear G times thicknessFactor. */
    VolumeThickness,
    /** KHR_materials_diffuse_transmission diffuseTransmissionTexture: linear A times the factor (shader side). */
    DiffuseTransmissionFactor,
    /** KHR_materials_diffuse_transmission diffuseTransmissionColorTexture (sRGB RGB times the factor (shader side). */
    DiffuseTransmissionColor,
    /** KHR_materials_iridescence iridescenceTexture: linear R times iridescenceFactor (shader side). */
    IridescenceFactor,
    /** KHR_materials_iridescence iridescenceThicknessTexture: linear G interpolating thickness min..max (shader side). */
    IridescenceThickness,
    /** Legacy glTF specular-glossiness: sRGB F0 in RGB with linear glossiness in A. */
    SpecGloss,
}

/** A common UV transform can be baked into the renderer's one retained UV set. */
export interface GltfMaterialUvTransform {
    readonly offset: readonly [number, number];
    readonly scale: readonly [number, number];
    readonly rotation: number;
}

const kByteMaximum = 255;
// IEC sRGB transfer breakpoints; glTF 2.0 defines base/emissive textures as sRGB.
const kSrgbEncodedBreakpoint = 0.04045;
const kSrgbLinearBreakpoint = 0.0031308;

// KHR_materials_transmission / volume / ior are always mapped (render-fix step 8; the stack/6 gate kImportGltfTransmission
// is gone): Blender, three.js, Filament and Babylon import them by default. Hits seen through glass are shaded exactly as
// DeferredLighting shades them directly (GlassSceneRadiance + SkyVisibility.slangh), and DeferredLighting's glass
// composite is on by default.

// KHR_materials_specular is always mapped (render-fix step 6; the stack/6 gate kImportGltfSpecular is gone): Blender,
// three.js, Filament and Babylon import it by default. The rc4 COMPAT failure that gated it was the tone-curve metric plus
// the missing Principled layering (P0/P1, render-fix ROOT_CAUSE_PLAN); the importer follows Cycles: F0 =
// saturate(F0(ior) * specularFactor * specularColor), F90 = 1, no dielectric lobe for specularFactor 0.


/** How a material's texture slots map onto the mesh UVs. */
export interface GltfMaterialUvPlan {
    /** Transform baked into the vertices' TEXCOORD_0 (identity when the slots disagree). */
    readonly bake: GltfMaterialUvTransform;
    /** Per-slot UV set and transform when the slots disagree; undefined when baking alone represents them. */
    readonly extension?: MaterialExtensionDesc;
    /** Some slot reads TEXCOORD_1, so the mesh must carry it. */
    readonly needsUv1: boolean;
    /** Slots on a UV set the engine does not carry (TEXCOORD_2+); their textures are dropped. */
    readonly droppedSlots: readonly TextureSlot[];
}

const kIdentityUvTransform: GltfMaterialUvTransform = { offset: [0, 0], scale: [1, 1], rotation: 0 };

function getSpecGloss(material: GltfMaterialInput) {
    return material.extensions?.KHR_materials_unlit ? undefined : material.extensions?.KHR_materials_pbrSpecularGlossiness;
}

/** The material's texture references by engine slot. */
function gltfTextureSlots(material: GltfMaterialInput): [TextureSlot, GltfMaterialTextureInfo | undefined][] {
    const specGloss = getSpecGloss(material);
    return [
        [TextureSlot.BaseColor, specGloss ? specGloss.diffuseTexture : material.pbrMetallicRoughness?.baseColorTexture],
        [TextureSlot.Specular, specGloss ? specGloss.specularGlossinessTexture : material.pbrMetallicRoughness?.metallicRoughnessTexture],
        [TextureSlot.Normal, material.normalTexture],
        [TextureSlot.Emissive, material.emissiveTexture],
        [TextureSlot.TransmissionWeight, material.extensions?.KHR_materials_transmission?.transmissionTexture],
        [TextureSlot.SpecularFactor, material.extensions?.KHR_materials_specular?.specularTexture],
        [TextureSlot.SpecularColor, material.extensions?.KHR_materials_specular?.specularColorTexture],
        [TextureSlot.ClearcoatFactor, material.extensions?.KHR_materials_clearcoat?.clearcoatTexture],
        [TextureSlot.ClearcoatRoughness, material.extensions?.KHR_materials_clearcoat?.clearcoatRoughnessTexture],
        [TextureSlot.ClearcoatNormal, material.extensions?.KHR_materials_clearcoat?.clearcoatNormalTexture],
        [TextureSlot.SheenColor, material.extensions?.KHR_materials_sheen?.sheenColorTexture],
        [TextureSlot.SheenRoughness, material.extensions?.KHR_materials_sheen?.sheenRoughnessTexture],
        [TextureSlot.Anisotropy, material.extensions?.KHR_materials_anisotropy?.anisotropyTexture],
        [TextureSlot.Occlusion, material.occlusionTexture],
        [TextureSlot.VolumeThickness, material.extensions?.KHR_materials_volume?.thicknessTexture],
        [TextureSlot.DiffuseTransmissionFactor, material.extensions?.KHR_materials_diffuse_transmission?.diffuseTransmissionTexture],
        [TextureSlot.DiffuseTransmissionColor, material.extensions?.KHR_materials_diffuse_transmission?.diffuseTransmissionColorTexture],
        [TextureSlot.IridescenceFactor, material.extensions?.KHR_materials_iridescence?.iridescenceTexture],
        [TextureSlot.IridescenceThickness, material.extensions?.KHR_materials_iridescence?.iridescenceThicknessTexture],
    ];
}

/** A reference's UV set and KHR_texture_transform (the extension's texCoord overrides the reference's). */
function gltfSlotMapping(reference: GltfMaterialTextureInfo): { uvSet: number; transform: GltfMaterialUvTransform } {
    const transform = reference.extensions?.KHR_texture_transform;
    const uvSet = transform?.texCoord ?? reference.texCoord ?? 0;
    const offset = transform?.offset ?? [0, 0];
    const scale = transform?.scale ?? [1, 1];
    const rotation = transform?.rotation ?? 0;
    if (!Number.isInteger(uvSet) || uvSet < 0) throw new Error("glTF texCoord must be a nonnegative integer");
    if (offset.length !== 2 || scale.length !== 2 || ![...offset, ...scale, rotation].every(Number.isFinite)) {
        throw new Error("glTF texture transform must contain finite offset, scale and rotation");
    }
    return { uvSet, transform: { offset: [offset[0]!, offset[1]!], scale: [scale[0]!, scale[1]!], rotation } };
}

/**
 * Plan a material's UV mapping. When every textured slot reads TEXCOORD_0 with one common KHR_texture_transform, that
 * transform is baked into the vertices exactly as before (no extension record, byte-identical). Otherwise the vertices
 * keep raw TEXCOORD_0 (and TEXCOORD_1 if read) and each slot gets its own UV set and transform in the material's
 * extension record, applied in the shader (three.js does the same with a per-texture matrix). Slots on TEXCOORD_2 or
 * higher have no engine stream and are dropped.
 */
export function planGltfMaterialUv(material: GltfMaterialInput): GltfMaterialUvPlan {
    const slots: { slot: TextureSlot; uvSet: number; transform: GltfMaterialUvTransform }[] = [];
    const droppedSlots: TextureSlot[] = [];
    for (const [slot, reference] of gltfTextureSlots(material)) {
        if (!reference) continue;
        const mapping = gltfSlotMapping(reference);
        if (mapping.uvSet > 1) droppedSlots.push(slot);
        else slots.push({ slot, ...mapping });
    }
    const first = slots[0];
    const agree = slots.every((entry) => entry.uvSet === 0 && JSON.stringify(entry.transform) === JSON.stringify(first!.transform));
    if (agree) return { bake: first?.transform ?? kIdentityUvTransform, needsUv1: false, droppedSlots };
    const textureSlots: (TextureSlotMapping | undefined)[] = new Array(kTextureSlotCount).fill(undefined);
    for (const entry of slots) textureSlots[entry.slot] = { uvSet: entry.uvSet as 0 | 1, ...entry.transform };
    return { bake: kIdentityUvTransform, extension: { textureSlots }, needsUv1: slots.some((entry) => entry.uvSet === 1), droppedSlots };
}

/** The transform baked into the vertices' TEXCOORD_0 for this material (see planGltfMaterialUv). */
export function getGltfMaterialUvTransform(material: GltfMaterialInput): GltfMaterialUvTransform {
    return planGltfMaterialUv(material).bake;
}

/** The transmissionTexture, unless it reads a UV set the engine does not carry (TEXCOORD_2+). */
export function getGltfTransmissionTexture(material: GltfMaterialInput): GltfMaterialTextureInfo | undefined {
    const reference = material.extensions?.KHR_materials_transmission?.transmissionTexture;
    return reference && !planGltfMaterialUv(material).droppedSlots.includes(TextureSlot.TransmissionWeight) ? reference : undefined;
}

/** Apply KHR_texture_transform in its specified scale, rotation, offset order. */
export function applyGltfMaterialUvTransform(uvs: Float32Array, transform: GltfMaterialUvTransform): void {
    const cosine = Math.cos(transform.rotation),
        sine = Math.sin(transform.rotation);
    for (let index = 0; index < uvs.length; index += 2) {
        const u = uvs[index]! * transform.scale[0],
            v = uvs[index + 1]! * transform.scale[1];
        // The rotation matrix of three.js and the Khronos Sample Renderer, which the TextureTransformTest model checks:
        // u' = cos u + sin v, v' = -sin u + cos v (glTF's UV origin is the top-left corner).
        uvs[index] = transform.offset[0] + cosine * u + sine * v;
        uvs[index + 1] = transform.offset[1] - sine * u + cosine * v;
    }
}

/** Bake a role's factors in its correct color space, retaining unassociated RGB. */
export function convertGltfTexturePixels(
    source: Uint8Array,
    role: GltfTextureRole,
    factors: readonly number[],
    srgb: boolean,
    normalScale = 1,
    opaque = false,
): Uint8ClampedArray<ArrayBuffer> {
    const output = new Uint8ClampedArray(source.length);
    for (let pixel = 0; pixel < source.length; pixel += 4) {
        if (role === GltfTextureRole.Normal) {
            let x = (source[pixel]! / kByteMaximum) * 2 - 1;
            let y = (source[pixel + 1]! / kByteMaximum) * 2 - 1;
            let z = (source[pixel + 2]! / kByteMaximum) * 2 - 1;
            x *= normalScale;
            y *= normalScale;
            const length = Math.hypot(x, y, z);
            if (length > 0) {
                x /= length;
                y /= length;
                z /= length;
            } else {
                x = 0;
                y = 0;
                z = 1;
            }
            output[pixel] = Math.round((x * 0.5 + 0.5) * kByteMaximum);
            output[pixel + 1] = Math.round((y * 0.5 + 0.5) * kByteMaximum);
            output[pixel + 2] = Math.round((z * 0.5 + 0.5) * kByteMaximum);
        } else if (
            role === GltfTextureRole.SpecularFactor ||
            role === GltfTextureRole.DiffuseTransmissionFactor ||
            role === GltfTextureRole.ClearcoatFactor ||
            role === GltfTextureRole.ClearcoatRoughness ||
            role === GltfTextureRole.SheenRoughness
        ) {
            // One data channel (specular A, clearcoat R, clearcoat roughness G, sheen roughness A) times the factor, to RGB.
            const channel =
                role === GltfTextureRole.SpecularFactor || role === GltfTextureRole.SheenRoughness || role === GltfTextureRole.DiffuseTransmissionFactor ? 3 : role === GltfTextureRole.ClearcoatFactor ? 0 : 1;
            const value = Math.round((source[pixel + channel]! / kByteMaximum) * (factors[0] ?? 1) * kByteMaximum);
            output[pixel] = output[pixel + 1] = output[pixel + 2] = value;
        } else {
            for (let channel = 0; channel < 3; channel++) {
                const encoded = source[pixel + channel]! / kByteMaximum;
                const linear = srgb ? (encoded <= kSrgbEncodedBreakpoint ? encoded / 12.92 : ((encoded + 0.055) / 1.055) ** 2.4) : encoded;
                const multiplied = linear * (factors[channel] ?? 1);
                const result = srgb
                    ? multiplied <= kSrgbLinearBreakpoint
                        ? multiplied * 12.92
                        : 1.055 * multiplied ** (1 / 2.4) - 0.055
                    : multiplied;
                output[pixel + channel] = Math.round(result * kByteMaximum);
            }
        }
        output[pixel + 3] =
            role === GltfTextureRole.BaseColor && !opaque ? Math.round(source[pixel + 3]! * (factors[3] ?? 1)) : kByteMaximum;
    }
    return output;
}

/**
 * True when a glTF material declared `alphaMode: "BLEND"` can actually produce `alpha < 1` at some texel.
 * Exporters (notably Blender/FBX-to-glTF pipelines such as Bistro) frequently emit `alphaMode: "BLEND"` on fully
 * opaque materials whose `baseColorFactor.a === 1` and whose `baseColorTexture` alpha channel is 255 everywhere.
 * For those materials `alpha * src + (1 - alpha) * dst === src` and ray transmittance `1 - alpha === 0` identically
 * (matching Cycles' constant-folded `Mix(Transparent, Principled, 1)`), so keeping `alphaBlend: true` would only
 * starve the opaque G-buffer, shadow map, and SkyVisibility pass without changing blend math.
 */
export function hasEffectiveGltfAlphaBlend(
    material: GltfMaterialInput,
    baseColor: readonly number[],
    textures: readonly (GltfDecodedTexture | null)[],
): boolean {
    if (material.alphaMode !== "BLEND") return false;
    if ((baseColor[3] ?? 1) < 1) return true;
    const specGloss = getSpecGloss(material);
    const ref = specGloss ? specGloss.diffuseTexture : material.pbrMetallicRoughness?.baseColorTexture;
    if (!ref) return false;
    const source = textures[ref.index];
    if (!source) return true;
    // Never demote BLEND to opaque when CPU preview is non-exact (e.g. BC7/BC6H, A216 K2).
    if (source.previewExact === false) return true;
    const pixels = source.pixels;
    for (let i = 3; i < pixels.length; i += 4) {
        if (pixels[i]! < kByteMaximum) return true;
    }
    return false;
}

/**
 * Formula mapping glTF KHR_materials_volume (attenuationColor, attenuationDistance) to Beer-Lambert sigma_a (A186):
 *  - "Cycles" (default): Blender 4.4 Volume Absorption formula `(1 - color) / distance` (COMPAT oracle).
 *  - "GltfSpec": Khronos glTF 2.0 specification formula `-ln(max(color, 1e-4)) / distance`.
 */
export type VolumeAbsorptionMode = "Cycles" | "GltfSpec";
export const kDefaultVolumeAbsorptionMode: VolumeAbsorptionMode = "Cycles";

/** Optional glTF material-build overrides (A186). */
export interface GltfMaterialBuildOptions {
    readonly volumeAbsorptionMode?: VolumeAbsorptionMode;
    /** Per-material-name Falcor nestedPriority (integer in [0, 15]); overrides material.extras.nestedPriority. */
    readonly nestedPriorities?: Readonly<Record<string, number>>;
    /** Material indices whose transmissionFactor is animated via KHR_animation_pointer (initialize transmission even at static 0). */
    readonly animatedTransmissionMaterials?: ReadonlySet<number>;
    /** Material indices whose baseColorFactor is animated via KHR_animation_pointer (retain BLEND even when static alpha is 1). */
    readonly animatedBaseColorMaterials?: ReadonlySet<number>;
}

function validateVolumeAbsorptionMode(mode: VolumeAbsorptionMode | undefined): VolumeAbsorptionMode {
    const resolved = mode ?? kDefaultVolumeAbsorptionMode;
    if (resolved !== "Cycles" && resolved !== "GltfSpec") {
        throw new Error(`GltfImporter: unknown volumeAbsorptionMode '${String(resolved)}' (expected 'Cycles' or 'GltfSpec')`);
    }
    return resolved;
}

function resolveNestedPriority(
    material: GltfMaterialInput,
    overrides?: Readonly<Record<string, number>>,
): number | undefined {
    const fromOverride = material.name !== undefined && overrides && Object.hasOwn(overrides, material.name) ? overrides[material.name] : undefined;
    const raw = fromOverride !== undefined ? fromOverride : material.extras?.nestedPriority;
    if (raw === undefined) return undefined;
    if (typeof raw !== "number" || !Number.isInteger(raw) || raw < 0 || raw > 15) {
        throw new Error(`GltfImporter: nestedPriority for material '${material.name ?? ""}' must be an integer in [0, 15], got ${JSON.stringify(raw)}`);
    }
    return raw;
}

/**
 * Build material descriptors in declaration order. Shared encoded/data images
 * get distinct role handles; identical role/factor variants reuse an allocation.
 * `notes` counts approximations made on the way (droppedTextureSlots: textures on TEXCOORD_2+), for the scene's
 * importNotes.
 */
export async function buildGltfMaterials(
    materials: readonly GltfMaterialInput[],
    textures: readonly (GltfDecodedTexture | null)[],
    manager: TextureManager,
    assumeLinearSpaceTextures = false,
    notes: Record<string, number> = {},
    options: GltfMaterialBuildOptions = {},
): Promise<SceneMaterialDesc[]> {
    const volumeAbsorptionMode = validateVolumeAbsorptionMode(options.volumeAbsorptionMode);
    const cache = new Map<string, number>();
    const results: SceneMaterialDesc[] = [];
    const texture = async (
        reference: GltfMaterialTextureInfo | undefined,
        role: GltfTextureRole,
        opaque = false,
    ): Promise<number | undefined> => {
        if (!reference) return undefined;
        const source = textures[reference.index];
        if (!source) throw new Error(`glTF material references missing texture ${reference.index}`);
        if (role === GltfTextureRole.Normal) {
            const normalScale = reference.scale ?? 1;
            if (!Number.isFinite(normalScale) || normalScale < 0) throw new Error("glTF normal texture scale must be finite and nonnegative");
        }
        const srgb =
            !assumeLinearSpaceTextures &&
            (role === GltfTextureRole.BaseColor ||
                role === GltfTextureRole.Emissive ||
                role === GltfTextureRole.SpecularColor ||
                role === GltfTextureRole.SpecGloss ||
                role === GltfTextureRole.DiffuseTransmissionColor);
        // Roles that ignore alpha must force alpha=255 if the source has alpha<255, because Canvas2D/bitmap
        // paths erase RGB at alpha=0 (no factor baking: RGB bytes stay bit-exact).
        const needsAlpha =
            (role === GltfTextureRole.BaseColor && !opaque) ||
            role === GltfTextureRole.SpecGloss ||
            role === GltfTextureRole.SpecularFactor ||
            role === GltfTextureRole.DiffuseTransmissionFactor ||
            role === GltfTextureRole.SheenRoughness;
        let forceOpaque = false;
        if (!needsAlpha && source.previewExact !== false) {
            for (let i = 3; i < source.pixels.length; i += 4) {
                if (source.pixels[i] !== kByteMaximum) {
                    forceOpaque = true;
                    break;
                }
            }
        }
        // Cache key omits role because no role-specific pixel conversion or channel swizzling occurs here
        // (all channel selection and factor multiplication happen in the shader, A199).
        const key = `${reference.index}:${srgb ? 1 : 0}:${forceOpaque ? 1 : 0}`;
        const cached = cache.get(key);
        if (cached !== undefined) return cached;
        const compressed = source.compressed?.(srgb);
        if (compressed) {
            const handle = packTextureHandle(
                TextureHandleMode.Texture,
                manager.addTexture({
                    bitmap: source.bitmap,
                    srgb,
                    sampler: source.sampler,
                    compressed,
                    ...(source.rawBytes && { bytes: source.rawBytes }),
                    ...(source.isDds && { dds: true }),
                    ...(source.isKtx2 && { ktx2: true }),
                    ...(source.previewExact === false && { previewExact: false }),
                }),
            );
            cache.set(key, handle);
            return handle;
        }
        let bitmap = source.bitmap;
        if (forceOpaque) {
            const copy = new Uint8ClampedArray(source.pixels);
            for (let i = 3; i < copy.length; i += 4) copy[i] = kByteMaximum;
            bitmap = await createImageBitmap(new ImageData(copy, source.bitmap.width, source.bitmap.height), {
                premultiplyAlpha: "none",
                colorSpaceConversion: "none",
            });
        }
        const handle = packTextureHandle(
            TextureHandleMode.Texture,
            manager.addTexture({
                bitmap,
                srgb,
                sampler: source.sampler,
                ...(!forceOpaque && source.rawBytes && (source.isDds || source.isKtx2) && { bytes: source.rawBytes }),
                ...(!forceOpaque && source.isDds && { dds: true }),
                ...(!forceOpaque && source.isKtx2 && { ktx2: true }),
            }),
        );
        cache.set(key, handle);
        return handle;
    };
    for (let materialIndex = 0; materialIndex < materials.length; materialIndex++) {
        const source = materials[materialIndex]!;
        const plan = planGltfMaterialUv(source);
        if (plan.droppedSlots.length > 0) {
            notes.droppedTextureSlots = (notes.droppedTextureSlots ?? 0) + plan.droppedSlots.length;
            Logger.warning(`GltfImporter: material '${source.name ?? ""}' has textures on TEXCOORD_2 or higher; they are not used`);
        }
        const material = withoutTextureSlots(source, plan.droppedSlots);
        const specGloss = getSpecGloss(material);
        const pbr = specGloss ? {} : (material.pbrMetallicRoughness ?? {});
        const baseColor = (specGloss ? specGloss.diffuseFactor : pbr.baseColorFactor) ?? [1, 1, 1, 1];
        const baseColorTexture = specGloss ? specGloss.diffuseTexture : pbr.baseColorTexture;
        const specularColor = specGloss?.specularFactor ?? [1, 1, 1];
        const glossiness = specGloss?.glossinessFactor ?? 1;
        const emissive = material.emissiveFactor ?? [0, 0, 0];
        const roughness = pbr.roughnessFactor ?? 1,
            metallic = pbr.metallicFactor ?? 1;
        const cutoff = material.alphaCutoff ?? 0.5;
        const strength = material.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1;
        if (
            baseColor.length !== 4 ||
            specularColor.length !== 3 ||
            emissive.length !== 3 ||
            ![...baseColor, ...emissive, ...specularColor, glossiness, roughness, metallic, cutoff].every(
                (value) => Number.isFinite(value) && value >= 0 && value <= 1,
            ) ||
            !Number.isFinite(strength) ||
            strength < 0
        )
            throw new Error("glTF material factors must be finite and in their specification ranges");
        const effectiveAlphaBlend =
            hasEffectiveGltfAlphaBlend(material, baseColor, textures) ||
            (material.alphaMode === "BLEND" && (options.animatedBaseColorMaterials?.has(materialIndex) ?? false));
        const opaque =
            material.alphaMode === undefined ||
            material.alphaMode === "OPAQUE" ||
            (material.alphaMode === "BLEND" && !effectiveAlphaBlend);
        if (material.extensions?.KHR_materials_unlit) {
            // Unlit emission is the base colour texture, so its emissive slot follows the base colour slot.
            const slots = plan.extension?.textureSlots;
            const extension = slots && { textureSlots: slots.map((slot, index) => (index === TextureSlot.Emissive ? slots[TextureSlot.BaseColor] : slot)) };
            results.push({ ...(await buildUnlitMaterial(material, baseColor, opaque, effectiveAlphaBlend, cutoff, texture)), extension });
            continue;
        }
        const transmission = getGltfTransmission(
            material,
            metallic,
            volumeAbsorptionMode,
            options.animatedTransmissionMaterials?.has(materialIndex) ?? false,
        );
        const nestedPriority = resolveNestedPriority(material, options.nestedPriorities);
        const texBaseColor = await texture(baseColorTexture, GltfTextureRole.BaseColor, opaque);
        const texSpecular = specGloss
            ? await texture(specGloss.specularGlossinessTexture, GltfTextureRole.SpecGloss)
            : await texture(pbr.metallicRoughnessTexture, GltfTextureRole.MetalRough);
        const texEmissive = await texture(material.emissiveTexture, GltfTextureRole.Emissive);
        const texNormalMap = await texture(material.normalTexture, GltfTextureRole.Normal);
        const normalScale = material.normalTexture ? (material.normalTexture.scale ?? 1) : undefined;
        const specular = await buildGltfSpecular(material, texture);
        const clearcoat = await buildGltfClearcoat(material, texture);
        const sheen = await buildGltfSheen(material, texture);
        const anisotropy = await buildGltfAnisotropy(material, texture);
        const occlusion = await buildGltfOcclusion(material, texture);
        const diffuseTransmission = await buildGltfDiffuseTransmission(material, texture);
        const iridescence = await buildGltfIridescence(material, texture);
        const dispersion = getGltfDispersion(material);
        const volume = material.extensions?.KHR_materials_volume;
        const thickness = volume?.thicknessFactor ?? 0;
        const volumeThickness = transmission && thickness > 0
            ? { factor: thickness, texture: await texture(volume?.thicknessTexture, GltfTextureRole.VolumeThickness) }
            : undefined;
        const hasNormalScale = normalScale !== undefined && normalScale !== 1;
        const extension =
            specular || clearcoat || sheen || anisotropy || occlusion || hasNormalScale || volumeThickness || diffuseTransmission || iridescence || dispersion !== undefined
                ? { ...plan.extension, specular, clearcoat, sheen, anisotropy, occlusion, volumeThickness, diffuseTransmission, iridescence, ...(dispersion !== undefined && { dispersion }), ...(hasNormalScale && { normalScale }) }
                : plan.extension;
        const isEmissive = emissive.some((value) => value > 0) && strength > 0;
        const texSpecularTransmission = transmission && (await texture(transmission.texture, GltfTextureRole.TransmissionWeight));
        // A371: preserve authored doubleSided for culling (RaytracingInline / GBufferRasterCull), while letting
        // already-accepted opaque non-transmissive backfaces flip their shading normal to match Cycles 4.4.3.
        const opaqueTwoSidedShading =
            (material.alphaMode ?? "OPAQUE") === "OPAQUE" && !effectiveAlphaBlend && !transmission && !diffuseTransmission && !(material.doubleSided ?? false);
        results.push({
            name: material.name,
            extension,
            header: {
                // Diffuse transmission alone is thin-walled unless KHR_materials_volume gives the surface a thickness.
                thinSurface: transmission?.thin ?? (diffuseTransmission !== undefined ? thickness === 0 : undefined),
                ior: getGltfIor(material),
                ...(nestedPriority !== undefined && { nestedPriority }),
                doubleSided: material.doubleSided ?? false,
                emissive: isEmissive,
                ...(isEmissive && { twoSidedEmission: true }),
                ...(opaqueTwoSidedShading && { twoSidedShading: true }),
                alphaMode: material.alphaMode === "MASK" ? AlphaMode.Mask : AlphaMode.Opaque,
                ...(effectiveAlphaBlend && { alphaBlend: true }),
                alphaThreshold: cutoff,
            },
            basic: {
                baseColor: new float4(baseColor[0]!, baseColor[1]!, baseColor[2]!, opaque ? 1 : baseColor[3]!),
                specular: specGloss
                    ? new float4(specularColor[0]!, specularColor[1]!, specularColor[2]!, glossiness)
                    : new float4(0, roughness, metallic, 0),
                ...(specGloss && { shadingModel: ShadingModel.SpecGloss, gltfSpecGloss: true }),
                emissive: new float3(emissive[0]!, emissive[1]!, emissive[2]!),
                emissiveFactor: strength,
                texBaseColor,
                // Shader-constant baseColorFactor whenever textured or MASK/BLEND (A199: no 8-bit CPU baking).
                ...((baseColorTexture !== undefined || material.alphaMode === "MASK" || effectiveAlphaBlend) && {
                    applyBaseColorFactor: true,
                }),
                ...(diffuseTransmission && {
                    diffuseTransmission: diffuseTransmission.factor,
                    // The lobe's tint; with specular transmission the base-colour tint below stays (one tint field).
                    transmission: new float3(...diffuseTransmission.color),
                }),
                ...(transmission && {
                    specularTransmission: transmission.weight,
                    // glTF tints transmitted light by the base colour (factor times texture).
                    transmission: new float3(baseColor[0]!, baseColor[1]!, baseColor[2]!),
                    texTransmission: texBaseColor,
                    volumeAbsorption: transmission.absorption,
                }),
                texSpecular,
                ...(pbr.metallicRoughnessTexture !== undefined && { applyMetalRoughFactors: true }),
                unfactoredBaseColor: texBaseColor,
                unfactoredMetalRough: specGloss ? undefined : texSpecular,
                texEmissive,
                ...(material.emissiveTexture !== undefined && { applyEmissiveFactor: true }),
                texNormalMap,
                texSpecularTransmission,
                ...(texSpecularTransmission !== undefined && { applyTransmissionWeightFactor: true }),
            },
        });
    }
    return results;
}

type GltfTextureLoader = (
    reference: GltfMaterialTextureInfo | undefined,
    role: GltfTextureRole,
    opaque?: boolean,
) => Promise<number | undefined>;

/**
 * KHR_materials_unlit: the surface shows its base colour (factor times texture) unshaded, keeps alpha and
 * doubleSided, and ignores every other material property. three.js (MeshBasicMaterial) and the Khronos sample
 * renderer output exactly that colour. The engine has no unlit material, so the base colour becomes emission
 * (radiance equal to the linear base colour, as in Blender's import) over a BSDF with no active lobes, so lights
 * and the sky add nothing (zero reflectance alone would keep Schlick's grazing reflection). Zero base colour with
 * metallic 1 also zeroes the reflectance that raster passes read from the material properties. The material is
 * not flagged emissive, which keeps the surface out of the light collection: only the camera sees it (A387, as
 * Blender 4.4's importer: Emission for camera rays, Transparent for all others, so shadow and bounce rays pass
 * through it); it does not light the scene. A double-sided unlit
 * surface emits from both faces (StandardMaterial emits from back faces only for lobe-less double-sided materials).
 */
async function buildUnlitMaterial(
    material: GltfMaterialInput,
    baseColor: readonly number[],
    opaque: boolean,
    effectiveAlphaBlend: boolean,
    cutoff: number,
    texture: GltfTextureLoader,
): Promise<SceneMaterialDesc> {
    const baseColorTexture = material.pbrMetallicRoughness?.baseColorTexture;
    const alpha = opaque ? 1 : baseColor[3]!;
    return {
        name: material.name,
        header: {
            doubleSided: material.doubleSided ?? false,
            emissive: false,
            activeLobes: 0,
            unlit: true,
            twoSidedEmission: true,
            alphaMode: material.alphaMode === "MASK" ? AlphaMode.Mask : AlphaMode.Opaque,
            ...(effectiveAlphaBlend && { alphaBlend: true }),
            alphaThreshold: cutoff,
        },
        basic: {
            baseColor: new float4(0, 0, 0, alpha),
            specular: new float4(0, 1, 1, 0),
            emissive: new float3(baseColor[0]!, baseColor[1]!, baseColor[2]!),
            emissiveFactor: 1,
            // Unfactored base colour texture: baseColor=(0,0,0,alpha) zeroes RGB while carrying alpha*factor for MASK/BLEND.
            texBaseColor: opaque ? undefined : await texture(baseColorTexture, GltfTextureRole.BaseColor),
            texEmissive: await texture(baseColorTexture, GltfTextureRole.Emissive),
            ...(!opaque && { applyBaseColorFactor: true }),
            ...(baseColorTexture !== undefined && { applyEmissiveFactor: true }),
        },
    };
}

/** The standard-material transmission parameters of a glTF material. */
export interface GltfTransmission {
    /** specularTransmission: the share of the BSDF that is the specular transmission lobe. */
    readonly weight: number;
    /** Thin-walled (no KHR_materials_volume thickness): no medium, the surface tints and passes light. */
    readonly thin: boolean;
    /** Beer-Lambert absorption coefficient per world unit inside the volume. */
    readonly absorption: float3;
    /** transmissionTexture, whose R channel times `weight` is the per-texel weight. */
    readonly texture?: GltfMaterialTextureInfo;
}

/**
 * KHR_materials_transmission and KHR_materials_volume, or undefined for an opaque material.
 *
 * glTF mixes the dielectric's diffuse lobe into specular transmission by transmissionFactor and leaves the metal
 * lobe alone; the standard material's specularTransmission instead replaces metal and dielectric alike, so the weight
 * is transmissionFactor * (1 - metallicFactor), exact for metallic 0 or 1; a transmissionTexture multiplies it per texel
 * by its R channel (the constant keeps the factor product for code that reads only the constant). A volume with thicknessFactor > 0 makes the
 * surface the boundary of a medium (not thin) with absorption (1 - attenuationColor) / attenuationDistance, as Blender 4.4
 * imports it (Volume Absorption, color = attenuationColor, density = 1 / attenuationDistance; Cycles' sigma_a =
 * (1 - color) * density), the COMPAT oracle (render-fix step 8; the KHR spec and the reference viewers use
 * -ln(attenuationColor) / attenuationDistance); without one the material is thin-walled. The thickness texture
 * scales the forward raster refraction offset. Ray-traced glass uses the actual mesh boundaries.
 */
export function getGltfTransmission(
    material: GltfMaterialInput,
    metallic: number,
    absorptionMode: VolumeAbsorptionMode = kDefaultVolumeAbsorptionMode,
    forceEnable = false,
): GltfTransmission | undefined {
    const mode = validateVolumeAbsorptionMode(absorptionMode);
    const extension = material.extensions?.KHR_materials_transmission;
    const factor = extension?.transmissionFactor ?? 0;
    if (!Number.isFinite(factor) || factor < 0 || factor > 1) throw new Error("glTF transmissionFactor must be in [0, 1]");
    if (factor === 0 && !forceEnable) return undefined;
    const volume = material.extensions?.KHR_materials_volume;
    const thickness = volume?.thicknessFactor ?? 0;
    const distance = volume?.attenuationDistance ?? Infinity;
    const colour = volume?.attenuationColor ?? [1, 1, 1];
    if (
        !Number.isFinite(thickness) ||
        thickness < 0 ||
        !(distance > 0) ||
        colour.length !== 3 ||
        !colour.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
    )
        throw new Error("glTF KHR_materials_volume values must be in their specification ranges");
    const thin = thickness === 0;
    const coefficient = (channel: number) => {
        if (thin || distance === Infinity) return 0;
        return mode === "GltfSpec"
            ? -Math.log(Math.max(colour[channel]!, 1e-4)) / distance
            : (1 - colour[channel]!) / distance;
    };
    // A186: StandardMaterial.slang (primal & differentiable) and MaterialSystem.getPrincipledDiffuseAlbedo
    // multiply MetalRough specularTransmission by (1 - metallic) per texel, so do not also pre-multiply by
    // (1 - metallicFactor) here (which would double-attenuate fractional constant metallic like 0.5 -> 0.25).
    // Pure constant metals (metallicFactor == 1 without a metallicRoughnessTexture) still pack weight 0 so
    // non-transmissive metals never flag scene.hasSpecularTransmission().
    const hasMetallicTexture = material.pbrMetallicRoughness?.metallicRoughnessTexture !== undefined;
    const pureMetal = !hasMetallicTexture && metallic >= 1;
    return {
        weight: pureMetal ? 0 : factor,
        thin,
        absorption: new float3(coefficient(0), coefficient(1), coefficient(2)),
        texture: getGltfTransmissionTexture(material),
    };
}

/**
 * KHR_materials_ior: the dielectric's index of refraction, which sets both its Fresnel F0 = ((ior - 1) / (ior + 1))^2
 * (as the standard material computes it from the header IoR) and the refraction of transmission. Undefined without
 * the extension, which keeps the header default 1.5, the glTF default. An ior of 0 is the specification's
 * "infinite" index (F0 = 1, from spec-gloss conversions); it becomes 1000 as in three.js.
 */
export function getGltfIor(material: GltfMaterialInput): number | undefined {
    const extension = material.extensions?.KHR_materials_ior;
    if (!extension) return undefined;
    const ior = extension.ior ?? 1.5;
    if (!Number.isFinite(ior) || (ior !== 0 && ior < 1)) throw new Error("glTF KHR_materials_ior must be 0 or at least 1");
    return ior === 0 ? 1000 : ior;
}

/** The material with the textures of the given slots removed (their factors still apply). */
function withoutTextureSlots(material: GltfMaterialInput, slots: readonly TextureSlot[]): GltfMaterialInput {
    if (slots.length === 0) return material;
    const drop = (slot: TextureSlot, reference: GltfMaterialTextureInfo | undefined) => (slots.includes(slot) ? undefined : reference);
    const pbr = material.pbrMetallicRoughness;
    const transmission = material.extensions?.KHR_materials_transmission;
    const volume = material.extensions?.KHR_materials_volume;
    const specGloss = getSpecGloss(material);
    return {
        ...material,
        pbrMetallicRoughness: pbr && {
            ...pbr,
            baseColorTexture: drop(TextureSlot.BaseColor, pbr.baseColorTexture),
            metallicRoughnessTexture: drop(TextureSlot.Specular, pbr.metallicRoughnessTexture),
        },
        normalTexture: drop(TextureSlot.Normal, material.normalTexture),
        occlusionTexture: drop(TextureSlot.Occlusion, material.occlusionTexture),
        emissiveTexture: drop(TextureSlot.Emissive, material.emissiveTexture),
        extensions: material.extensions && {
            ...material.extensions,
            KHR_materials_pbrSpecularGlossiness: specGloss && {
                ...specGloss,
                diffuseTexture: drop(TextureSlot.BaseColor, specGloss.diffuseTexture),
                specularGlossinessTexture: drop(TextureSlot.Specular, specGloss.specularGlossinessTexture),
            },
            KHR_materials_anisotropy: material.extensions.KHR_materials_anisotropy && {
                ...material.extensions.KHR_materials_anisotropy,
                anisotropyTexture: drop(TextureSlot.Anisotropy, material.extensions.KHR_materials_anisotropy.anisotropyTexture),
            },
            KHR_materials_sheen: material.extensions.KHR_materials_sheen && {
                ...material.extensions.KHR_materials_sheen,
                sheenColorTexture: drop(TextureSlot.SheenColor, material.extensions.KHR_materials_sheen.sheenColorTexture),
                sheenRoughnessTexture: drop(TextureSlot.SheenRoughness, material.extensions.KHR_materials_sheen.sheenRoughnessTexture),
            },
            KHR_materials_clearcoat: material.extensions.KHR_materials_clearcoat && {
                ...material.extensions.KHR_materials_clearcoat,
                clearcoatTexture: drop(TextureSlot.ClearcoatFactor, material.extensions.KHR_materials_clearcoat.clearcoatTexture),
                clearcoatRoughnessTexture: drop(TextureSlot.ClearcoatRoughness, material.extensions.KHR_materials_clearcoat.clearcoatRoughnessTexture),
                clearcoatNormalTexture: drop(TextureSlot.ClearcoatNormal, material.extensions.KHR_materials_clearcoat.clearcoatNormalTexture),
            },
            KHR_materials_specular: material.extensions.KHR_materials_specular && {
                ...material.extensions.KHR_materials_specular,
                specularTexture: drop(TextureSlot.SpecularFactor, material.extensions.KHR_materials_specular.specularTexture),
                specularColorTexture: drop(TextureSlot.SpecularColor, material.extensions.KHR_materials_specular.specularColorTexture),
            },
            KHR_materials_volume: volume && {
                ...volume,
                thicknessTexture: drop(TextureSlot.VolumeThickness, volume.thicknessTexture),
            },
            KHR_materials_transmission: transmission && {
                ...transmission,
                transmissionTexture: drop(TextureSlot.TransmissionWeight, transmission.transmissionTexture),
            },
            KHR_materials_diffuse_transmission: material.extensions.KHR_materials_diffuse_transmission && {
                ...material.extensions.KHR_materials_diffuse_transmission,
                diffuseTransmissionTexture: drop(TextureSlot.DiffuseTransmissionFactor, material.extensions.KHR_materials_diffuse_transmission.diffuseTransmissionTexture),
                diffuseTransmissionColorTexture: drop(TextureSlot.DiffuseTransmissionColor, material.extensions.KHR_materials_diffuse_transmission.diffuseTransmissionColorTexture),
            },
            KHR_materials_iridescence: material.extensions.KHR_materials_iridescence && {
                ...material.extensions.KHR_materials_iridescence,
                iridescenceTexture: drop(TextureSlot.IridescenceFactor, material.extensions.KHR_materials_iridescence.iridescenceTexture),
                iridescenceThicknessTexture: drop(TextureSlot.IridescenceThickness, material.extensions.KHR_materials_iridescence.iridescenceThicknessTexture),
            },
        },
    };
}

/**
 * KHR_materials_specular for the extension record, or undefined when it leaves F0 unchanged (factor 1, white, no
 * textures; such materials keep no record). The textures are baked with their factors, like the other slots.
 */
async function buildGltfSpecular(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["specular"]> {
    const extension = material.extensions?.KHR_materials_specular;
    if (!extension) return undefined;
    const factor = extension.specularFactor ?? 1;
    const color = extension.specularColorFactor ?? [1, 1, 1];
    if (!Number.isFinite(factor) || factor < 0 || factor > 1 || color.length !== 3 || !color.every((value) => Number.isFinite(value) && value >= 0)) {
        throw new Error("glTF KHR_materials_specular factors must be in their specification ranges");
    }
    if (factor === 1 && color.every((value) => value === 1) && !extension.specularTexture && !extension.specularColorTexture) return undefined;
    return {
        factor,
        color: [color[0]!, color[1]!, color[2]!],
        texFactor: await texture(extension.specularTexture, GltfTextureRole.SpecularFactor),
        texColor: await texture(extension.specularColorTexture, GltfTextureRole.SpecularColor),
    };
}

/**
 * KHR_materials_clearcoat for the extension record, or undefined without a coat (factor 0 and no texture).
 * Textures are uploaded unfactored and multiplied by shader constants; clearcoatNormalTexture keeps its scale.
 */
async function buildGltfClearcoat(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["clearcoat"]> {
    const extension = material.extensions?.KHR_materials_clearcoat;
    if (!extension) return undefined;
    const factor = extension.clearcoatFactor ?? 0;
    const roughness = extension.clearcoatRoughnessFactor ?? 0;
    if (![factor, roughness].every((value) => Number.isFinite(value) && value >= 0 && value <= 1)) {
        throw new Error("glTF KHR_materials_clearcoat factors must be in [0, 1]");
    }
    if (factor === 0) return undefined;
    const texNormal = await texture(extension.clearcoatNormalTexture, GltfTextureRole.Normal);
    const normalScale = extension.clearcoatNormalTexture ? (extension.clearcoatNormalTexture.scale ?? 1) : undefined;
    return {
        factor,
        roughness,
        ...(normalScale !== undefined && normalScale !== 1 && { normalScale }),
        texFactor: await texture(extension.clearcoatTexture, GltfTextureRole.ClearcoatFactor),
        texRoughness: await texture(extension.clearcoatRoughnessTexture, GltfTextureRole.ClearcoatRoughness),
        texNormal,
    };
}

/** KHR_materials_sheen for the extension record, or undefined without sheen (black sheen colour and no texture). */
async function buildGltfSheen(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["sheen"]> {
    const extension = material.extensions?.KHR_materials_sheen;
    if (!extension) return undefined;
    const color = extension.sheenColorFactor ?? [0, 0, 0];
    const roughness = extension.sheenRoughnessFactor ?? 0;
    if (color.length !== 3 || ![...color, roughness].every((value) => Number.isFinite(value) && value >= 0 && value <= 1)) {
        throw new Error("glTF KHR_materials_sheen factors must be in [0, 1]");
    }
    if (color.every((value) => value === 0) && !extension.sheenColorTexture) return undefined;
    return {
        color: [color[0]!, color[1]!, color[2]!],
        roughness,
        texColor: await texture(extension.sheenColorTexture, GltfTextureRole.SpecularColor),
        texRoughness: await texture(extension.sheenRoughnessTexture, GltfTextureRole.SheenRoughness),
    };
}

/**
 * KHR_materials_diffuse_transmission, or undefined without it (factor 0 and no factor texture: nothing transmits).
 * glTF mixes the dielectric's diffuse BRDF with a diffuse BTDF by diffuseTransmissionFactor (times the texture's A
 * channel); the transmitted light is tinted by diffuseTransmissionColor (times its sRGB texture), not by the base
 * colour. The standard material's diffuse-transmission lobe has the same weight split, with its tint in the material's
 * transmission colour; the extension record carries the per-texel factor and colour (see MaterialExtension.ts).
 */
async function buildGltfDiffuseTransmission(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["diffuseTransmission"]> {
    const extension = material.extensions?.KHR_materials_diffuse_transmission;
    if (!extension) return undefined;
    const factor = extension.diffuseTransmissionFactor ?? 0;
    const color = extension.diffuseTransmissionColorFactor ?? [1, 1, 1];
    if (!Number.isFinite(factor) || factor < 0 || factor > 1 || color.length !== 3 || !color.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)) {
        throw new Error("glTF KHR_materials_diffuse_transmission factors must be in [0, 1]");
    }
    // A zero factor with a texture still transmits nothing (texture A times 0); without a texture there is nothing to add.
    if (factor === 0) return undefined;
    return {
        factor,
        color: [color[0]!, color[1]!, color[2]!],
        texFactor: await texture(extension.diffuseTransmissionTexture, GltfTextureRole.DiffuseTransmissionFactor),
        texColor: await texture(extension.diffuseTransmissionColorTexture, GltfTextureRole.DiffuseTransmissionColor),
    };
}

/** KHR_materials_anisotropy for the extension record, or undefined without anisotropy (strength 0, no texture). */
async function buildGltfAnisotropy(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["anisotropy"]> {
    const extension = material.extensions?.KHR_materials_anisotropy;
    if (!extension) return undefined;
    const strength = extension.anisotropyStrength ?? 0;
    const rotation = extension.anisotropyRotation ?? 0;
    if (!Number.isFinite(strength) || strength < 0 || strength > 1 || !Number.isFinite(rotation)) {
        throw new Error("glTF KHR_materials_anisotropy strength must be in [0, 1] and rotation finite");
    }
    if (strength === 0) return undefined;
    return { strength, rotation, texture: await texture(extension.anisotropyTexture, GltfTextureRole.AnisotropyData) };
}

/** glTF 2.0 occlusionTexture for the extension record, or undefined without occlusion (no texture or strength 0). */
async function buildGltfOcclusion(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["occlusion"]> {
    const reference = material.occlusionTexture;
    if (!reference) return undefined;
    const strength = reference.strength ?? 1;
    if (!Number.isFinite(strength) || strength < 0 || strength > 1) {
        throw new Error("glTF occlusionTexture strength must be finite and in [0, 1]");
    }
    if (strength === 0) return undefined;
    const handle = await texture(reference, GltfTextureRole.Occlusion);
    return handle !== undefined ? { strength, texture: handle } : undefined;
}

/**
 * KHR_materials_iridescence for the extension record, or undefined when factor is 0 (no iridescence).
 * Spec defaults: iridescenceFactor = 0, iridescenceIor = 1.3, iridescenceThicknessMinimum = 100 nm,
 * iridescenceThicknessMaximum = 400 nm. Without iridescenceThicknessTexture, thickness is thicknessMaximum.
 */
async function buildGltfIridescence(material: GltfMaterialInput, texture: GltfTextureLoader): Promise<MaterialExtensionDesc["iridescence"]> {
    const extension = material.extensions?.KHR_materials_iridescence;
    if (!extension) return undefined;
    const factor = extension.iridescenceFactor ?? 0;
    const ior = extension.iridescenceIor ?? 1.3;
    const thicknessMinimum = extension.iridescenceThicknessMinimum ?? 100;
    const thicknessMaximum = extension.iridescenceThicknessMaximum ?? 400;
    if (
        !Number.isFinite(factor) ||
        factor < 0 ||
        factor > 1 ||
        !Number.isFinite(ior) ||
        ior < 1 ||
        !Number.isFinite(thicknessMinimum) ||
        thicknessMinimum < 0 ||
        !Number.isFinite(thicknessMaximum) ||
        thicknessMaximum < 0
    ) {
        throw new Error("glTF KHR_materials_iridescence values must be finite and in their specification ranges");
    }
    if (factor === 0) return undefined;
    return {
        factor,
        ior,
        thicknessMinimum,
        thicknessMaximum,
        texFactor: await texture(extension.iridescenceTexture, GltfTextureRole.IridescenceFactor),
        texThickness: await texture(extension.iridescenceThicknessTexture, GltfTextureRole.IridescenceThickness),
    };
}

/**
 * KHR_materials_dispersion: dispersion strength (20 / Abbe number, >= 0; default 0).
 * Undefined when absent or 0 so materials without dispersion keep no extension record.
 */
export function getGltfDispersion(material: GltfMaterialInput): number | undefined {
    const extension = material.extensions?.KHR_materials_dispersion;
    if (!extension) return undefined;
    const dispersion = extension.dispersion ?? 0;
    if (!Number.isFinite(dispersion) || dispersion < 0) {
        throw new Error("glTF KHR_materials_dispersion must be finite and nonnegative");
    }
    return dispersion > 0 ? dispersion : undefined;
}
