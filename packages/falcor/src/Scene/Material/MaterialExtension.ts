/**
 * Per-material extension records (WebFalcor). Optional data a basic material needs beyond its 128-byte blob, stored
 * in the shared material byte buffer (materialBuffer0) and referenced from the blob's `extensionIndex`
 * (0 = no record = the upstream path, so materials without one pack and shade exactly as before).
 *
 * Record layout, all little endian, mirrored by MaterialSystem.slang (kMaterialExtension*):
 *   header (16 B): u16 version | u16 section flags | u32 byte length | f32 normalScale (when flag 0x40) | 4 B reserved
 *   texture-slot section (flag 0x1, present in every record; kTextureSlotCount x 32 B), slot order of {@link TextureSlot}:
 *       f32 m00, m01, m02, m10, m11, m12   uv' = (m00 u + m01 v + m02, m10 u + m11 v + m12)
 *       u32 uvSet                          0 = TEXCOORD_0, 1 = TEXCOORD_1
 *       u32 reserved
 *   [flag 0x2] specular section at kSpecularSectionOffset (32 B), KHR_materials_specular:
 *       f32 specularFactor, f32 specularColor r, g, b, u32 specularTexture handle, u32 specularColorTexture handle,
 *       8 B reserved (handles 0 = the factors alone)
 *   [flag 0x4] clearcoat section at kClearcoatSectionOffset (32 B), KHR_materials_clearcoat (a record with it always
 *       reserves the specular section, flagged or not): f32 clearcoatFactor, f32 clearcoatRoughnessFactor,
 *       f32 clearcoatNormal scale, u32 reserved, u32 clearcoatTexture handle, u32 clearcoatRoughnessTexture handle,
 *       u32 clearcoatNormalTexture handle, u32 reserved
 *   [flag 0x8] sheen section at kSheenSectionOffset (32 B), KHR_materials_sheen (reserves the sections before it):
 *       f32 sheenColor r, g, b, f32 sheenRoughness, u32 sheenColorTexture handle, u32 sheenRoughnessTexture handle,
 *       8 B reserved
 *   [flag 0x10] anisotropy section at kAnisotropySectionOffset (16 B), KHR_materials_anisotropy (reserves the sections
 *       before it): f32 anisotropyStrength, f32 anisotropyRotation, u32 anisotropyTexture handle, u32 reserved
 *   [flag 0x20] occlusion section at kOcclusionSectionOffset (16 B), glTF 2.0 occlusionTexture (reserves the sections
 *       before it): f32 strength, u32 occlusionTexture handle, 8 B reserved
 *   [flag 0x40] normalScale in header bytes 8..11 (f32, glTF normalTexture.scale != 1)
 *   [flag 0x80] glTF volume thickness section (48 B): f32 thicknessFactor, u32 texture handle, 8 B reserved,
 *       then a 32 B texture-slot mapping. Existing section offsets are unchanged.
 *   [flag 0x100] KHR_materials_diffuse_transmission section at kDiffuseTransmissionSectionOffset (96 B; reserves the
 *       volume section before it): f32 diffuseTransmissionFactor, f32 colour r, g, b, u32 factor texture handle (A channel),
 *       u32 colour texture handle (sRGB RGB), 8 B reserved, then two 32 B texture-slot mappings (factor, colour).
 *   [flag 0x200] KHR_materials_iridescence section at kIridescenceSectionOffset (96 B; reserves the diffuse-transmission
 *       section before it): f32 iridescenceFactor, f32 iridescenceIor, f32 thicknessMinimum (nm), f32 thicknessMaximum (nm),
 *       u32 factor texture handle (R channel), u32 thickness texture handle (G channel), 8 B reserved, then two 32 B
 *       texture-slot mappings (factor, thickness).
 *   [flag 0x400] KHR_materials_dispersion section at kDispersionSectionOffset (16 B; reserves the iridescence section
 *       before it): f32 dispersion (20 / Abbe number), 12 B reserved.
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
    /** KHR_materials_clearcoat clearcoatTexture (R times clearcoatFactor). */
    ClearcoatFactor = 7,
    /** KHR_materials_clearcoat clearcoatRoughnessTexture (G times clearcoatRoughnessFactor). */
    ClearcoatRoughness = 8,
    /** KHR_materials_clearcoat clearcoatNormalTexture. */
    ClearcoatNormal = 9,
    /** KHR_materials_sheen sheenColorTexture (sRGB RGB times sheenColorFactor). */
    SheenColor = 10,
    /** KHR_materials_sheen sheenRoughnessTexture (A times sheenRoughnessFactor). */
    SheenRoughness = 11,
    /** KHR_materials_anisotropy anisotropyTexture (RG direction, B strength; linear). */
    Anisotropy = 12,
    /** glTF 2.0 occlusionTexture (R channel, linear, modulated by occlusionStrength). */
    Occlusion = 13,
    VolumeThickness = 14,
    /** KHR_materials_diffuse_transmission diffuseTransmissionTexture (A times diffuseTransmissionFactor); mapped inside its own section. */
    DiffuseTransmissionFactor = 15,
    /** KHR_materials_diffuse_transmission diffuseTransmissionColorTexture (sRGB RGB times the colour factor); mapped inside its own section. */
    DiffuseTransmissionColor = 16,
    /** KHR_materials_iridescence iridescenceTexture (R times iridescenceFactor); mapped inside its own section. */
    IridescenceFactor = 17,
    /** KHR_materials_iridescence iridescenceThicknessTexture (G interpolates thicknessMinimum..thicknessMaximum); mapped inside its own section. */
    IridescenceThickness = 18,
}
// The volume mapping is stored with its appended section so older records keep their offsets.
export const kTextureSlotCount = TextureSlot.VolumeThickness;

export const kMaterialExtensionVersion = 1;
export const kMaterialExtensionHeaderBytes = 16;
export const kTextureSlotBytes = 32;
/** Section flag: the record carries the texture-slot section. */
export const kMaterialExtensionTextureSlots = 0x1;
/** Section flag: the record carries the specular section. */
export const kMaterialExtensionSpecular = 0x2;
export const kSpecularSectionOffset = kMaterialExtensionHeaderBytes + kTextureSlotCount * kTextureSlotBytes;
export const kSpecularSectionBytes = 32;
/** Section flag: the record carries the clearcoat section. */
export const kMaterialExtensionClearcoat = 0x4;
export const kClearcoatSectionOffset = kSpecularSectionOffset + kSpecularSectionBytes;
export const kClearcoatSectionBytes = 32;
/** Section flag: the record carries the sheen section. */
export const kMaterialExtensionSheen = 0x8;
export const kSheenSectionOffset = kClearcoatSectionOffset + kClearcoatSectionBytes;
export const kSheenSectionBytes = 32;
/** Section flag: the record carries the anisotropy section. */
export const kMaterialExtensionAnisotropy = 0x10;
export const kAnisotropySectionOffset = kSheenSectionOffset + kSheenSectionBytes;
export const kAnisotropySectionBytes = 16;
/** Section flag: the record carries the glTF 2.0 occlusionTexture section. */
export const kMaterialExtensionOcclusion = 0x20;
export const kOcclusionSectionOffset = kAnisotropySectionOffset + kAnisotropySectionBytes;
export const kOcclusionSectionBytes = 16;
/** Section flag: header bytes 8..11 carry the base normalTexture.scale float32. */
export const kMaterialExtensionNormalScale = 0x40;
const kMaterialExtensionVolumeThickness = 0x80;
const kVolumeThicknessSectionOffset = kOcclusionSectionOffset + kOcclusionSectionBytes;
const kVolumeThicknessMappingOffset = 16;
const kVolumeThicknessSectionBytes = kVolumeThicknessMappingOffset + kTextureSlotBytes;
/** Section flag: the record carries the KHR_materials_diffuse_transmission section. */
export const kMaterialExtensionDiffuseTransmission = 0x100;
export const kDiffuseTransmissionSectionOffset = kVolumeThicknessSectionOffset + kVolumeThicknessSectionBytes;
const kDiffuseTransmissionMappingOffset = 32;
export const kDiffuseTransmissionSectionBytes = kDiffuseTransmissionMappingOffset + 2 * kTextureSlotBytes;
/** Section flag: the record carries the KHR_materials_iridescence section. */
export const kMaterialExtensionIridescence = 0x200;
export const kIridescenceSectionOffset = kDiffuseTransmissionSectionOffset + kDiffuseTransmissionSectionBytes;
const kIridescenceMappingOffset = 32;
export const kIridescenceSectionBytes = kIridescenceMappingOffset + 2 * kTextureSlotBytes;
/** Section flag: the record carries the KHR_materials_dispersion section. */
export const kMaterialExtensionDispersion = 0x400;
export const kDispersionSectionOffset = kIridescenceSectionOffset + kIridescenceSectionBytes;
export const kDispersionSectionBytes = 16;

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
    /** KHR_materials_clearcoat: a GGX coat (F0 0.04) over the base, attenuating it by 1 - factor * Fresnel. */
    readonly clearcoat?: {
        readonly factor: number;
        readonly roughness: number;
        /** clearcoatNormalTexture.scale (default 1). */
        readonly normalScale?: number;
        /** Packed texture handles (unfactored raw textures; shader multiplies by factor/roughness); undefined = the factors alone / the geometric normal. */
        readonly texFactor?: number;
        readonly texRoughness?: number;
        readonly texNormal?: number;
    };
    /** KHR_materials_sheen: a Charlie sheen lobe over the base (three.js model). */
    readonly sheen?: {
        readonly color: readonly [number, number, number];
        readonly roughness: number;
        readonly texColor?: number;
        readonly texRoughness?: number;
    };
    /** KHR_materials_anisotropy: an anisotropic GGX specular lobe along the rotated tangent direction. */
    readonly anisotropy?: {
        readonly strength: number;
        readonly rotation: number;
        readonly texture?: number;
    };
    /** glTF 2.0 occlusionTexture: indirect-lighting AO in R channel, modulated by strength in [0, 1]. */
    readonly occlusion?: {
        readonly strength: number;
        readonly texture: number;
    };
    /** glTF 2.0 normalTexture.scale when != 1 (stored in extension header bytes 8..11). */
    readonly normalScale?: number;
    /** KHR_materials_volume thickness in object units, multiplied by the texture's G channel. */
    readonly volumeThickness?: { readonly factor: number; readonly texture?: number };
    /**
     * KHR_materials_diffuse_transmission: the share of the diffuse lobe that transmits (factor, times the texture's A
     * channel) and the colour of the transmitted light (colour, times the colour texture). Packed texture handles; the
     * shader multiplies by the constants.
     */
    readonly diffuseTransmission?: {
        readonly factor: number;
        readonly color: readonly [number, number, number];
        readonly texFactor?: number;
        readonly texColor?: number;
    };
    /**
     * KHR_materials_iridescence: thin-film interference over the base layer (Belcour & Barla 2017 / Cycles Principled Thin Film).
     * Packed texture handles; the shader multiplies factor by texFactor.r and interpolates thicknessMinimum..thicknessMaximum by texThickness.g.
     */
    readonly iridescence?: {
        readonly factor: number;
        readonly ior: number;
        readonly thicknessMinimum: number;
        readonly thicknessMaximum: number;
        readonly texFactor?: number;
        readonly texThickness?: number;
    };
    /** KHR_materials_dispersion: chromatic dispersion strength (20 / Abbe number, >= 0; 0 disables dispersion). */
    readonly dispersion?: number;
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
    const clearcoat = desc?.clearcoat;
    const sheen = desc?.sheen;
    const anisotropy = desc?.anisotropy;
    const occlusion = desc?.occlusion;
    const volumeThickness = desc?.volumeThickness;
    const diffuseTransmission = desc?.diffuseTransmission;
    const iridescence = desc?.iridescence && desc.iridescence.factor > 0 ? desc.iridescence : undefined;
    const dispersion = desc?.dispersion !== undefined && desc.dispersion > 0 ? desc.dispersion : undefined;
    const hasNormalScale = desc?.normalScale !== undefined && desc.normalScale !== 1;
    if (!hasSlots && !specular && !clearcoat && !sheen && !anisotropy && !occlusion && !hasNormalScale && !volumeThickness && !diffuseTransmission && !iridescence && dispersion === undefined) return undefined;
    const length = dispersion !== undefined
      ? kDispersionSectionOffset + kDispersionSectionBytes
      : iridescence
        ? kIridescenceSectionOffset + kIridescenceSectionBytes
        : diffuseTransmission
          ? kDiffuseTransmissionSectionOffset + kDiffuseTransmissionSectionBytes
          : volumeThickness
            ? kVolumeThicknessSectionOffset + kVolumeThicknessSectionBytes
            : occlusion
              ? kOcclusionSectionOffset + kOcclusionSectionBytes
              : anisotropy
                ? kAnisotropySectionOffset + kAnisotropySectionBytes
                : sheen
                  ? kSheenSectionOffset + kSheenSectionBytes
                  : clearcoat
                    ? kClearcoatSectionOffset + kClearcoatSectionBytes
                    : specular
                      ? kSpecularSectionOffset + kSpecularSectionBytes
                      : kSpecularSectionOffset;
    const bytes = new Uint8Array(length);
    const view = new DataView(bytes.buffer);
    view.setUint16(0, kMaterialExtensionVersion, true);
    view.setUint16(
        2,
        kMaterialExtensionTextureSlots |
            (specular ? kMaterialExtensionSpecular : 0) |
            (clearcoat ? kMaterialExtensionClearcoat : 0) |
            (sheen ? kMaterialExtensionSheen : 0) |
            (anisotropy ? kMaterialExtensionAnisotropy : 0) |
            (occlusion ? kMaterialExtensionOcclusion : 0) |
            (hasNormalScale ? kMaterialExtensionNormalScale : 0) |
            (volumeThickness ? kMaterialExtensionVolumeThickness : 0) |
            (diffuseTransmission ? kMaterialExtensionDiffuseTransmission : 0) |
            (iridescence ? kMaterialExtensionIridescence : 0) |
            (dispersion !== undefined ? kMaterialExtensionDispersion : 0),
        true,
    );
    view.setUint32(4, length, true);
    if (hasNormalScale) view.setFloat32(8, desc!.normalScale!, true);
    const packMapping = (slot: TextureSlot, at: number) => {
        const mapping = slots?.[slot] ?? kIdentitySlotMapping;
        textureSlotAffine(mapping).forEach((value, index) => view.setFloat32(at + index * 4, value, true));
        view.setUint32(at + 24, mapping.uvSet, true);
    };
    for (let slot = 0; slot < kTextureSlotCount; slot++) {
        packMapping(slot, kMaterialExtensionHeaderBytes + slot * kTextureSlotBytes);
    }
    if (specular) {
        const at = kSpecularSectionOffset;
        [specular.factor, ...specular.color].forEach((value, index) => view.setFloat32(at + index * 4, value, true));
        view.setUint32(at + 16, specular.texFactor ?? 0, true);
        view.setUint32(at + 20, specular.texColor ?? 0, true);
    }
    if (clearcoat) {
        const at = kClearcoatSectionOffset;
        view.setFloat32(at, clearcoat.factor, true);
        view.setFloat32(at + 4, clearcoat.roughness, true);
        view.setFloat32(at + 8, clearcoat.normalScale ?? 1, true);
        view.setUint32(at + 16, clearcoat.texFactor ?? 0, true);
        view.setUint32(at + 20, clearcoat.texRoughness ?? 0, true);
        view.setUint32(at + 24, clearcoat.texNormal ?? 0, true);
    }
    if (sheen) {
        const at = kSheenSectionOffset;
        [...sheen.color, sheen.roughness].forEach((value, index) => view.setFloat32(at + index * 4, value, true));
        view.setUint32(at + 16, sheen.texColor ?? 0, true);
        view.setUint32(at + 20, sheen.texRoughness ?? 0, true);
    }
    if (anisotropy) {
        const at = kAnisotropySectionOffset;
        view.setFloat32(at, anisotropy.strength, true);
        view.setFloat32(at + 4, anisotropy.rotation, true);
        view.setUint32(at + 8, anisotropy.texture ?? 0, true);
    }
    if (occlusion) {
        const at = kOcclusionSectionOffset;
        view.setFloat32(at, occlusion.strength, true);
        view.setUint32(at + 4, occlusion.texture, true);
    }
    if (volumeThickness) {
        const at = kVolumeThicknessSectionOffset;
        view.setFloat32(at, volumeThickness.factor, true);
        view.setUint32(at + 4, volumeThickness.texture ?? 0, true);
        packMapping(TextureSlot.VolumeThickness, at + kVolumeThicknessMappingOffset);
    }
    if (diffuseTransmission) {
        const at = kDiffuseTransmissionSectionOffset;
        [diffuseTransmission.factor, ...diffuseTransmission.color].forEach((value, index) => view.setFloat32(at + index * 4, value, true));
        view.setUint32(at + 16, diffuseTransmission.texFactor ?? 0, true);
        view.setUint32(at + 20, diffuseTransmission.texColor ?? 0, true);
        packMapping(TextureSlot.DiffuseTransmissionFactor, at + kDiffuseTransmissionMappingOffset);
        packMapping(TextureSlot.DiffuseTransmissionColor, at + kDiffuseTransmissionMappingOffset + kTextureSlotBytes);
    }
    if (iridescence) {
        const at = kIridescenceSectionOffset;
        view.setFloat32(at, iridescence.factor, true);
        view.setFloat32(at + 4, iridescence.ior, true);
        view.setFloat32(at + 8, iridescence.thicknessMinimum, true);
        view.setFloat32(at + 12, iridescence.thicknessMaximum, true);
        view.setUint32(at + 16, iridescence.texFactor ?? 0, true);
        view.setUint32(at + 20, iridescence.texThickness ?? 0, true);
        packMapping(TextureSlot.IridescenceFactor, at + kIridescenceMappingOffset);
        packMapping(TextureSlot.IridescenceThickness, at + kIridescenceMappingOffset + kTextureSlotBytes);
    }
    if (dispersion !== undefined) {
        const at = kDispersionSectionOffset;
        view.setFloat32(at, dispersion, true);
    }
    return bytes;
}

/** True when a mapping reads TEXCOORD_1. */
export function usesSecondUvSet(desc: MaterialExtensionDesc | undefined): boolean {
    return desc?.textureSlots?.some((slot) => slot?.uvSet === 1) ?? false;
}
