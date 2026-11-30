/**
 * glTF material texture roles mapped to Falcor's texture-or-constant slots.
 * glTF multipliers are baked once at import because those slots replace, rather
 * than multiply, their fallback constants. No shader or packed-material ABI changes.
 */
import type { GltfDecodedTexture } from "./GltfTextureImage.js";
import { float3, float4 } from "../../Utils/Math/Vector.js";
import { Logger } from "../../Utils/Logger.js";
import { AlphaMode, TextureHandleMode, packTextureHandle } from "../Material/MaterialData.js";
import type { TextureManager } from "../Material/TextureManager.js";
import type { SceneMaterialDesc } from "../Scene.js";

/** Single texture reference; the renderer currently retains one vertex UV set. */
export interface GltfMaterialTextureInfo {
    readonly index: number;
    readonly texCoord?: number;
    readonly scale?: number;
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
    readonly emissiveTexture?: GltfMaterialTextureInfo;
    readonly emissiveFactor?: number[];
    readonly doubleSided?: boolean;
    readonly alphaMode?: "OPAQUE" | "MASK" | "BLEND";
    readonly alphaCutoff?: number;
    readonly extensions?: {
        KHR_materials_emissive_strength?: { emissiveStrength?: number };
        KHR_materials_unlit?: Record<string, never>;
        KHR_materials_ior?: { ior?: number };
        KHR_materials_transmission?: { transmissionFactor?: number; transmissionTexture?: GltfMaterialTextureInfo };
        KHR_materials_volume?: {
            thicknessFactor?: number;
            thicknessTexture?: GltfMaterialTextureInfo;
            attenuationDistance?: number;
            attenuationColor?: number[];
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

/** Reject UV mappings the current single-UV material ABI cannot represent. */
export function getGltfMaterialUvTransform(material: GltfMaterialInput): GltfMaterialUvTransform {
    const core = [
        material.pbrMetallicRoughness?.baseColorTexture,
        material.pbrMetallicRoughness?.metallicRoughnessTexture,
        material.normalTexture,
        material.emissiveTexture,
    ];
    if (core.some((reference) => reference)) return getCommonUvTransform(core);
    // transmissionTexture decides the baked transform only when it is the sole textured slot; otherwise a mismatch
    // drops it (getGltfTransmissionTexture) instead of failing the import.
    const transmission = material.extensions?.KHR_materials_transmission?.transmissionTexture;
    if (transmission) {
        try {
            return getCommonUvTransform([transmission]);
        } catch {
            // Another UV set or an invalid transform: getGltfTransmissionTexture drops it.
        }
    }
    return getCommonUvTransform([]);
}

/**
 * The transmissionTexture if it uses TEXCOORD_0 and the same UV transform as the material's other slots (the one
 * baked into the vertices), else undefined with a warning: the factor then applies everywhere until per-slot UV sets
 * exist (A3b).
 */
export function getGltfTransmissionTexture(material: GltfMaterialInput): GltfMaterialTextureInfo | undefined {
    const reference = material.extensions?.KHR_materials_transmission?.transmissionTexture;
    if (!reference) return undefined;
    try {
        const common = getGltfMaterialUvTransform(material);
        const own = getCommonUvTransform([reference]);
        if (JSON.stringify(own) === JSON.stringify(common)) return reference;
    } catch {
        // texCoord != 0 or an invalid transform: handled as a mismatch below.
    }
    Logger.warning(
        `GltfImporter: material '${material.name ?? ""}' transmissionTexture needs another UV set or transform; transmissionFactor applies everywhere`,
    );
    return undefined;
}

function getCommonUvTransform(references: readonly (GltfMaterialTextureInfo | undefined)[]): GltfMaterialUvTransform {
    let common: GltfMaterialUvTransform | undefined;
    for (const reference of references) {
        if (!reference) continue;
        const transform = reference.extensions?.KHR_texture_transform;
        if ((transform?.texCoord ?? reference.texCoord ?? 0) !== 0) throw new Error("glTF material textures currently require TEXCOORD_0");
        const offset = transform?.offset ?? [0, 0];
        const scale = transform?.scale ?? [1, 1];
        const rotation = transform?.rotation ?? 0;
        if (offset.length !== 2 || scale.length !== 2 || ![...offset, ...scale, rotation].every(Number.isFinite)) {
            throw new Error("glTF texture transform must contain finite offset, scale and rotation");
        }
        const current: GltfMaterialUvTransform = { offset: [offset[0]!, offset[1]!], scale: [scale[0]!, scale[1]!], rotation };
        if (common && JSON.stringify(current) !== JSON.stringify(common)) {
            throw new Error("glTF material texture slots need the same UV transform with the current single-UV renderer");
        }
        common = current;
    }
    return common ?? { offset: [0, 0], scale: [1, 1], rotation: 0 };
}

/** Apply KHR_texture_transform in its specified scale, rotation, offset order. */
export function applyGltfMaterialUvTransform(uvs: Float32Array, transform: GltfMaterialUvTransform): void {
    const cosine = Math.cos(transform.rotation),
        sine = Math.sin(transform.rotation);
    for (let index = 0; index < uvs.length; index += 2) {
        const u = uvs[index]! * transform.scale[0],
            v = uvs[index + 1]! * transform.scale[1];
        uvs[index] = transform.offset[0] + cosine * u - sine * v;
        uvs[index + 1] = transform.offset[1] + sine * u + cosine * v;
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
    // Some exporters store only tangent X/Y and leave the entire blue channel at zero.
    // A glTF tangent-space normal has positive Z, so this plane identifies packed RG.
    const packedNormal = role === GltfTextureRole.Normal && !source.some((byte, index) => index % 4 === 2 && byte !== 0);
    for (let pixel = 0; pixel < source.length; pixel += 4) {
        if (role === GltfTextureRole.Normal) {
            let x = (source[pixel]! / kByteMaximum) * 2 - 1;
            let y = (source[pixel + 1]! / kByteMaximum) * 2 - 1;
            let z = packedNormal ? Math.sqrt(Math.max(0, 1 - x * x - y * y)) : (source[pixel + 2]! / kByteMaximum) * 2 - 1;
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
 * Build material descriptors in declaration order. Shared encoded/data images
 * get distinct role handles; identical role/factor variants reuse an allocation.
 * `notes` counts approximations made on the way (droppedTransmissionTextures), for the scene's importNotes.
 */
export async function buildGltfMaterials(
    materials: readonly GltfMaterialInput[],
    textures: readonly (GltfDecodedTexture | null)[],
    manager: TextureManager,
    assumeLinearSpaceTextures = false,
    notes: Record<string, number> = {},
): Promise<SceneMaterialDesc[]> {
    const cache = new Map<string, number>();
    const results: SceneMaterialDesc[] = [];
    const texture = async (
        reference: GltfMaterialTextureInfo | undefined,
        role: GltfTextureRole,
        factors: readonly number[],
        opaque = false,
    ): Promise<number | undefined> => {
        if (!reference) return undefined;
        const source = textures[reference.index];
        if (!source) throw new Error(`glTF material references missing texture ${reference.index}`);
        const normalScale = role === GltfTextureRole.Normal ? (reference.scale ?? 1) : 1;
        if (!Number.isFinite(normalScale) || normalScale < 0) throw new Error("glTF normal texture scale must be finite and nonnegative");
        const srgb = !assumeLinearSpaceTextures && (role === GltfTextureRole.BaseColor || role === GltfTextureRole.Emissive);
        const key = JSON.stringify([reference.index, role, factors, normalScale, srgb, opaque]);
        const cached = cache.get(key);
        if (cached !== undefined) return cached;
        let bitmap = source.bitmap;
        if (role !== GltfTextureRole.BaseColor || opaque || factors.some((value) => value !== 1) || normalScale !== 1) {
            const converted = convertGltfTexturePixels(source.pixels, role, factors, srgb, normalScale, opaque);
            bitmap = await createImageBitmap(new ImageData(converted, source.bitmap.width, source.bitmap.height), {
                premultiplyAlpha: "none",
                colorSpaceConversion: "none",
            });
        }
        const handle = packTextureHandle(TextureHandleMode.Texture, manager.addTexture({ bitmap, srgb }));
        cache.set(key, handle);
        return handle;
    };
    for (const material of materials) {
        getGltfMaterialUvTransform(material);
        const pbr = material.pbrMetallicRoughness ?? {};
        const baseColor = material.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1, 1];
        const emissive = material.emissiveFactor ?? [0, 0, 0];
        const roughness = pbr.roughnessFactor ?? 1,
            metallic = pbr.metallicFactor ?? 1;
        const cutoff = material.alphaCutoff ?? 0.5;
        const strength = material.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1;
        if (
            baseColor.length !== 4 ||
            emissive.length !== 3 ||
            ![...baseColor, ...emissive, roughness, metallic, cutoff].every(
                (value) => Number.isFinite(value) && value >= 0 && value <= 1,
            ) ||
            !Number.isFinite(strength) ||
            strength < 0
        )
            throw new Error("glTF material factors must be finite and in their specification ranges");
        const opaque = material.alphaMode === undefined || material.alphaMode === "OPAQUE";
        if (material.extensions?.KHR_materials_unlit) {
            results.push(await buildUnlitMaterial(material, baseColor, opaque, cutoff, texture));
            continue;
        }
        const transmission = getGltfTransmission(material, metallic);
        if (transmission && material.extensions?.KHR_materials_transmission?.transmissionTexture && !transmission.texture) {
            notes.droppedTransmissionTextures = (notes.droppedTransmissionTextures ?? 0) + 1;
        }
        const texBaseColor = await texture(pbr.baseColorTexture, GltfTextureRole.BaseColor, baseColor, opaque);
        results.push({
            name: material.name,
            header: {
                thinSurface: transmission?.thin,
                ior: getGltfIor(material),
                doubleSided: material.doubleSided ?? false,
                emissive: emissive.some((value) => value > 0) && strength > 0,
                alphaMode: material.alphaMode === "MASK" ? AlphaMode.Mask : opaque ? AlphaMode.Opaque : undefined,
                alphaThreshold: cutoff,
            },
            basic: {
                baseColor: new float4(baseColor[0]!, baseColor[1]!, baseColor[2]!, opaque ? 1 : baseColor[3]!),
                specular: new float4(0, roughness, metallic, 0),
                emissive: new float3(emissive[0]!, emissive[1]!, emissive[2]!),
                emissiveFactor: strength,
                texBaseColor,
                ...(transmission && {
                    specularTransmission: transmission.weight,
                    // glTF tints transmitted light by the base colour (factor times texture).
                    transmission: new float3(baseColor[0]!, baseColor[1]!, baseColor[2]!),
                    texTransmission: texBaseColor,
                    volumeAbsorption: transmission.absorption,
                }),
                texSpecular: await texture(pbr.metallicRoughnessTexture, GltfTextureRole.MetalRough, [0, roughness, metallic, 1]),
                unfactoredBaseColor: await texture(pbr.baseColorTexture, GltfTextureRole.BaseColor, [1, 1, 1, 1], opaque),
                unfactoredMetalRough: await texture(pbr.metallicRoughnessTexture, GltfTextureRole.MetalRough, [0, 1, 1, 1]),
                texEmissive: await texture(material.emissiveTexture, GltfTextureRole.Emissive, emissive),
                texNormalMap: await texture(material.normalTexture, GltfTextureRole.Normal, [1, 1, 1, 1]),
                // Last, so materials without it allocate textures exactly as before.
                texSpecularTransmission:
                    transmission && (await texture(transmission.texture, GltfTextureRole.TransmissionWeight, [transmission.weight, 0, 0, 1])),
            },
        });
    }
    return results;
}

type GltfTextureLoader = (
    reference: GltfMaterialTextureInfo | undefined,
    role: GltfTextureRole,
    factors: readonly number[],
    opaque?: boolean,
) => Promise<number | undefined>;

/**
 * KHR_materials_unlit: the surface shows its base colour (factor times texture) unshaded, keeps alpha and
 * doubleSided, and ignores every other material property. three.js (MeshBasicMaterial) and the Khronos sample
 * renderer output exactly that colour. The engine has no unlit material, so the base colour becomes emission
 * (radiance equal to the linear base colour, as in Blender's import) over a BSDF with no active lobes, so lights
 * and the sky add nothing (zero reflectance alone would keep Schlick's grazing reflection). Zero base colour with
 * metallic 1 also zeroes the reflectance that raster passes read from the material properties. The material is
 * not flagged emissive, which keeps the surface out of the light collection: it is seen directly and in
 * BSDF-sampled reflections but does not light the scene, as in both reference viewers. A double-sided unlit
 * surface emits from both faces (StandardMaterial emits from back faces only for lobe-less double-sided materials).
 */
async function buildUnlitMaterial(
    material: GltfMaterialInput,
    baseColor: readonly number[],
    opaque: boolean,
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
            alphaMode: material.alphaMode === "MASK" ? AlphaMode.Mask : opaque ? AlphaMode.Opaque : undefined,
            alphaThreshold: cutoff,
        },
        basic: {
            baseColor: new float4(0, 0, 0, alpha),
            specular: new float4(0, 1, 1, 0),
            emissive: new float3(baseColor[0]!, baseColor[1]!, baseColor[2]!),
            emissiveFactor: 1,
            // Black RGB that still carries the texture alpha for MASK/BLEND coverage.
            texBaseColor: opaque ? undefined : await texture(baseColorTexture, GltfTextureRole.BaseColor, [0, 0, 0, alpha]),
            texEmissive: await texture(baseColorTexture, GltfTextureRole.Emissive, baseColor.slice(0, 3)),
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
 * surface the boundary of a medium (not thin) with absorption -ln(attenuationColor) / attenuationDistance, as both
 * reference viewers compute it; without one the material is thin-walled. thicknessTexture is ignored: it only steers
 * the rasterizers' refraction offset, which the engine's ray-traced glass does not need.
 */
export function getGltfTransmission(material: GltfMaterialInput, metallic: number): GltfTransmission | undefined {
    const extension = material.extensions?.KHR_materials_transmission;
    const factor = extension?.transmissionFactor ?? 0;
    if (!Number.isFinite(factor) || factor < 0 || factor > 1) throw new Error("glTF transmissionFactor must be in [0, 1]");
    if (factor === 0) return undefined;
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
    // The Khronos Sample Renderer clamps the colour to 1e-4 before the logarithm; so does this.
    const coefficient = (channel: number) => (thin || distance === Infinity ? 0 : -Math.log(Math.max(colour[channel]!, 1e-4)) / distance);
    return {
        weight: factor * (1 - metallic),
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
