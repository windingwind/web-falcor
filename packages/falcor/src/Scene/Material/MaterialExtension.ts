/**
 * Per-material extension records (WebFalcor). Optional data a basic material needs beyond its 128-byte blob, stored
 * in the shared material byte buffer (materialBuffer0) and referenced from the blob's `extensionIndex`
 * (0 = no record = the upstream path, so materials without one pack and shade exactly as before).
 *
 * Record layout, all little endian, mirrored by MaterialSystem.slang (kMaterialExtension*):
 *   header (16 B): u16 version | u16 section flags | u32 byte length | 8 B reserved
 *   texture-slot section (flag 0x1, present in every record; kTextureSlotCount x 32 B), slot order of {@link TextureSlot}:
 *       f32 m00, m01, m02, m10, m11, m12   uv' = (m00 u + m01 v + m02, m10 u + m11 v + m12)
 *       u32 uvSet                          0 = TEXCOORD_0, 1 = TEXCOORD_1
 *       u32 reserved
 *   [flag 0x2] specular section at kSpecularSectionOffset (32 B), KHR_materials_specular:
 *       f32 specularFactor, f32 specularColor r, g, b, u32 specularTexture handle, u32 specularColorTexture handle,
 *       8 B reserved (handles 0 = the factors alone)
 * Later sections (clearcoat, sheen, anisotropy) append after it, each 16-byte aligned.
 */

/** Material texture slots that can carry their own UV set and transform. */
export enum TextureSlot {
    /** Base colour, its alpha (alpha test) and the transmission colour, which reuses the base colour texture. */
    BaseColor = 0,
    Specular = 1,
    Normal = 2,
    Emissive = 3,
    TransmissionWeight = 4,
    /** KHR_materials_specular specularTexture (its A channel times specularFactor). */
    SpecularFactor = 5,
    /** KHR_materials_specular specularColorTexture (RGB times specularColorFactor). */
    SpecularColor = 6,
}
export const kTextureSlotCount = 7;

export const kMaterialExtensionVersion = 1;
export const kMaterialExtensionHeaderBytes = 16;
export const kTextureSlotBytes = 32;
/** Section flag: the record carries the texture-slot section. */
export const kMaterialExtensionTextureSlots = 0x1;
/** Section flag: the record carries the specular section. */
export const kMaterialExtensionSpecular = 0x2;
export const kSpecularSectionOffset = kMaterialExtensionHeaderBytes + kTextureSlotCount * kTextureSlotBytes;
export const kSpecularSectionBytes = 32;

/** KHR_texture_transform of one slot plus the UV set it reads. */
export interface TextureSlotMapping {
    readonly uvSet: 0 | 1;
    readonly offset: readonly [number, number];
    readonly scale: readonly [number, number];
    readonly rotation: number;
}

export const kIdentitySlotMapping: TextureSlotMapping = { uvSet: 0, offset: [0, 0], scale: [1, 1], rotation: 0 };

/** Optional per-material data that does not fit the blob. */
export interface MaterialExtensionDesc {
    /** Per-slot UV set and transform, indexed by {@link TextureSlot}; absent slots use the identity on TEXCOORD_0. */
    readonly textureSlots?: readonly (TextureSlotMapping | undefined)[];
    /** KHR_materials_specular; the dielectric F0 becomes min(F0(ior) * color, 1) * factor. */
    readonly specular?: {
        readonly factor: number;
        readonly color: readonly [number, number, number];
        /** Packed texture handles (factor baked in); undefined = the factor alone. */
        readonly texFactor?: number;
        readonly texColor?: number;
    };
}

/**
 * The 2x3 affine of a KHR_texture_transform in its specified scale, rotation, offset order, the same convention as
 * applyGltfMaterialUvTransform, three.js and the Khronos Sample Renderer (u' = cos u + sin v, v' = -sin u + cos v
 * before the offset): (m00, m01, m02, m10, m11, m12).
 */
export function textureSlotAffine(mapping: TextureSlotMapping): [number, number, number, number, number, number] {
    const cosine = Math.cos(mapping.rotation),
        sine = Math.sin(mapping.rotation);
    const [sx, sy] = mapping.scale;
    return [cosine * sx, sine * sy, mapping.offset[0], -sine * sx, cosine * sy, mapping.offset[1]];
}

/** Packs a record, or returns undefined when it would carry nothing (the material then keeps extensionIndex 0). */
export function packMaterialExtension(desc: MaterialExtensionDesc | undefined): Uint8Array | undefined {
    const slots = desc?.textureSlots;
    const hasSlots = slots?.some((slot) => slot !== undefined) ?? false;
    const specular = desc?.specular;
    if (!hasSlots && !specular) return undefined;
    const length = specular ? kSpecularSectionOffset + kSpecularSectionBytes : kSpecularSectionOffset;
    const bytes = new Uint8Array(length);
    const view = new DataView(bytes.buffer);
    view.setUint16(0, kMaterialExtensionVersion, true);
    view.setUint16(2, kMaterialExtensionTextureSlots | (specular ? kMaterialExtensionSpecular : 0), true);
    view.setUint32(4, length, true);
    for (let slot = 0; slot < kTextureSlotCount; slot++) {
        const mapping = slots?.[slot] ?? kIdentitySlotMapping;
        const at = kMaterialExtensionHeaderBytes + slot * kTextureSlotBytes;
        textureSlotAffine(mapping).forEach((value, index) => view.setFloat32(at + index * 4, value, true));
        view.setUint32(at + 24, mapping.uvSet, true);
    }
    if (specular) {
        const at = kSpecularSectionOffset;
        [specular.factor, ...specular.color].forEach((value, index) => view.setFloat32(at + index * 4, value, true));
        view.setUint32(at + 16, specular.texFactor ?? 0, true);
        view.setUint32(at + 20, specular.texColor ?? 0, true);
    }
    return bytes;
}

/** True when a mapping reads TEXCOORD_1. */
export function usesSecondUvSet(desc: MaterialExtensionDesc | undefined): boolean {
    return desc?.textureSlots?.some((slot) => slot?.uvSet === 1) ?? false;
}
