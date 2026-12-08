/**
 * WebFalcor override of Scene/Material/MaterialSystem.slang (docs §4.3, §6.2).
 *
 * Diff vs upstream: WGSL has no binding arrays, so
 * - material textures live in up to 16 Texture2DArrays (per format and size), selected per texture
 *   with per-texture uv scaling (host TextureManager packs/resizes);
 * - samplers/buffers/3D textures are single bindings (samplerID ignored --
 *   divergence recorded in the parity matrix);
 * - displacement textures resolve to a dummy (displaced meshes unsupported until
 *   the displacement path is ported).
 */
/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
import Scene.Material.TextureHandle;
import Scene.Material.TextureSampler;
import Scene.Material.AlphaTest;
import Scene.Lights.LightProfile;
import Rendering.Volumes.PhaseFunction;
import Utils.SlangUtils;
__exported import Scene.SceneTypes;
__exported import Scene.Displacement.DisplacementData;
__exported import Scene.Material.BasicMaterialData;
__exported import Scene.Material.VolumeProperties;
// WebFalcor (A211, P0-4): the BSDF energy lookup tables (IBsdfLut, Principled energy terms) as material system data.
#include "WebFalcor/Rendering/Materials/BsdfEnergyLut.slangh"

#if !defined(MATERIAL_SYSTEM_TEXTURE_DESC_COUNT) || !defined(MATERIAL_SYSTEM_SAMPLER_DESC_COUNT) || !defined(MATERIAL_SYSTEM_BUFFER_DESC_COUNT)
// This error occurs when the module is imported without setting the defines returned by getDefines().
// This check is necessary until unbounded descriptor arrays are supported (see #1321).
#error "MaterialSystem defines are not set!"
#endif

/** WebFalcor: buffer-indexable view over a 1-row texture (frees a storage
 *  buffer under the 16-per-stage cap; values identical to the old buffer). */
struct TexInfoTexture
{
    Texture2D<float4> tex;
    __subscript(uint index) -> float4
    {
        get { return tex[uint2(index, 0)]; }
    }
};

/** This struct represents the GPU-side material system.
*/
struct MaterialSystem : IBsdfLut
{
    uint materialCount;                                                         ///< Total number of materials.
    StructuredBuffer<MaterialDataBlob> materialData;                            ///< Material parameters. The format of the data blob depends on the material type.
    // WebFalcor (docs §6.2): WGSL has no binding arrays. Material textures live in
    // up to 16 Texture2DArrays ("buckets", one per format and size; BC stays
    // compressed); a per-texture info row selects bucket and layer and holds the
    // uv scale (actual size / layer size). Samplers/buffers/3D textures
    // are single bindings for now (getTextureSampler ignores samplerID -- divergence
    // documented in the parity matrix; revisit for scenes with mixed sampler modes).
    SamplerState materialSampler0;
    Texture2DArray<float4> materialTextures0;
    Texture2DArray<float4> materialTextures1;
    Texture2DArray<float4> materialTextures2;
    Texture2DArray<float4> materialTextures3;
    Texture2DArray<float4> materialTextures4;
    Texture2DArray<float4> materialTextures5;
    Texture2DArray<float4> materialTextures6;
    Texture2DArray<float4> materialTextures7;
    Texture2DArray<float4> materialTextures8;
    Texture2DArray<float4> materialTextures9;
    Texture2DArray<float4> materialTextures10;
    Texture2DArray<float4> materialTextures11;
    Texture2DArray<float4> materialTextures12;
    Texture2DArray<float4> materialTextures13;
    Texture2DArray<float4> materialTextures14;
    Texture2DArray<float4> materialTextures15;
    TexInfoTexture materialTextureUvScale; ///< Per-texture: uvScale.xy, bucket * 2 (+1 when its tiles fill the layer exactly), layer (1-row texture; 16-storage-buffer budget).
    Texture2D<float4> webfalcorDummyTexture;
    // Single displacement texture (v1: one displaced material per scene, docs §8.4).
    Texture2D<float4> webfalcorDisplacementTexture;
    ByteAddressBuffer materialBuffer0;
    Texture3D<float4> materialTexture3D0;
    /// WebFalcor (A211): byte offset of the BSDF energy tables (BsdfLutTables.ts, 12320 floats) in materialBuffer0.
    uint bsdfLutByteOffset;

    /// IBsdfLut: one float of the BSDF energy tables.
    float bsdfLutLoad(const uint index)
    {
        return asfloat(materialBuffer0.Load(bsdfLutByteOffset + 4u * index));
    }

    // BSDF energy lookups for code that holds the ParameterBlock (gScene.materials): a ParameterBlock<MaterialSystem>
    // does not conform to IBsdfLut as a generic argument, but `this` inside a member does (A211).
    PrincipledEnergy bsdfEnergy(const float metallic, const float3 baseColor, const float3 dielectricF0, const float roughness, const float cosTheta)
    {
        return evalPrincipledEnergy(this, metallic, baseColor, dielectricF0, roughness, cosTheta);
    }

    /// Clearcoat Fresnel F(cosTheta, 1.5) (no table; a member so raster passes reach it as the path tracer's coat does).
    float bsdfCoatFresnel(const float cosTheta)
    {
        return principledCoatFresnel(cosTheta);
    }

    /// Albedo interpolant s of a dielectric lobe with the real-Fresnel shape (albedo = lerp(F0, 1, s)); ForwardAlphaBlend's forward-glass albedo.
    float bsdfDielectricS(const float roughness, const float cosTheta, const float f0)
    {
        return principledDielectricS(this, roughness, cosTheta, f0);
    }

    PrincipledSheen bsdfSheen(const float3 N, const float3 V, const float sheenRoughness)
    {
        return evalPrincipledSheen(this, N, V, sheenRoughness);
    }

    /// True when any emissive material is using IES
    static bool kUseLightProfile = MATERIAL_SYSTEM_USE_LIGHT_PROFILE;
    /// IES light profile to use with materials `hasLightProfile(id)` == true
    LightProfile lightProfile;

    /**
     * When UDIMs are used, this array contains indirection from <UDIM>-1001 to materialTextures.
     *
     * TextureHandle in an UDIM mode points to this array rather than to the materialTextures,
     * and the index is the base offset. The specific texture index is found as handle's
     * texID + int(u) + 10 * int(v). If the index is -1, then the texture does not exist
     * and the texture handle is uniform instead.
     */
    StructuredBuffer<int> udimIndirection;

    /** Get the total number of materials.
    */
    uint getMaterialCount()
    {
        return materialCount;
    }

    /** Get the type of the given material.
    */
    MaterialType getMaterialType(const uint materialID)
    {
        return materialData[materialID].header.getMaterialType();
    }

    /** Get the material header for the given material.
    */
    MaterialHeader getMaterialHeader(const uint materialID)
    {
        return materialData[materialID].header;
    }

    /** Get the material data blob for the given material.
        The format of the data blob depends on the material type.
    */
    MaterialDataBlob getMaterialDataBlob(const uint materialID)
    {
        return materialData[materialID];
    }

    /** Returns true if the given material is a basic material.
        This function is currently used by legacy code that doesn't all material types, but may be removed in the future.
    */
    bool isBasicMaterial(const uint materialID)
    {
        return materialData[materialID].header.isBasicMaterial();
    }

    /** Get the material data for a basic material.
        Note that no type checking is done. The caller is responsible for ensuring that the given material is a basic material.
        This function is currently used by legacy code that doesn't all material types, but may be removed in the future.
    */
    BasicMaterialData getBasicMaterialData(const uint materialID)
    {
        return reinterpret<BasicMaterialData, MaterialPayload>(materialData[materialID].payload);
    }

    /** Get a texture sampler by ID.
        Note: the use of [ForceInline] causes Slang to inline this function in its output source.
        Currently there is a bug in glslang/spv-out that generates invalid SPIRV code for functions that returns a SamplerState.
        We workaround this issue by always inlining this function in our generated glsl code.
    */
#ifdef FALCOR_VULKAN
    [ForceInline]
#endif
    SamplerState getTextureSampler(const uint samplerID)
    {
        return materialSampler0;
    }

    /** Get the default texture sampler for a material.
        Note: the use of [ForceInline] causes Slang to inline this function in its output source.
        Currently there is a bug in glslang/spv-out that generates invalid SPIRV code for functions that returns a SamplerState.
        We workaround this issue by always inlining this function in our generated glsl code.
    */
#ifdef FALCOR_VULKAN
    [ForceInline]
#endif
    SamplerState getDefaultTextureSampler(const uint materialID)
    {
        uint samplerID = getMaterialHeader(materialID).getDefaultTextureSamplerID();
        return getTextureSampler(samplerID);
    }

    /** Get a buffer by ID.
    */
    ByteAddressBuffer getBuffer(const uint bufferID)
    {
        return materialBuffer0;
    }

    Texture3D<float4> getTexture3D(const uint textureID)
    {
        return materialTexture3D0;
    }

    /** Check if a material has displacement.
        \param[in] materialID Material ID
        \return Returns true if material has displacement.
    */
    bool isDisplaced(const uint materialID)
    {
        // This function only handle basic materials for now. Other material types return false.
        // TODO: Generalize to support arbitrary materials (#1314).
        if (isBasicMaterial(materialID))
        {
            BasicMaterialData md = getBasicMaterialData(materialID);
            return getResolvedTextureHandle(md.texDisplacementMap).getMode() == TextureHandle::Mode::Texture;
        }
        return false;
    }

    /** Check if a material has an emissive texture.
        \param[in] materialID Material ID
        \return Returns true if material has emissive texture.
    */
    bool isEmissiveTextured(const uint materialID)
    {
        // This function only handle basic materials for now. Other material types return false.
        // TODO: Generalize to support arbitrary materials (#1314).
        if (isBasicMaterial(materialID))
        {
            BasicMaterialData md = getBasicMaterialData(materialID);
            return getResolvedTextureHandle(md.texEmissive).getMode() == TextureHandle::Mode::Texture;
        }
        return false;
    }

    /** Evaluates the outgoing radiance on a given material.
        This function samples the emissive texture if its textured.
        Note the caller check the facing status themselves to discard back-facing hits.
        \param[in] materialID Material ID
        \param[in] uv Texture coordinates
        \return Evaluated outgoing radiance on the front-facing side.
    */
    float3 evalEmissive(const uint materialID, const float2 uv)
    {
        // This function only handle basic materials for now. Other material types return zero.
        // TODO: Generalize to support arbitrary materials (#1314).
        if (isBasicMaterial(materialID))
        {
            BasicMaterialData md = getBasicMaterialData(materialID);
            SamplerState s = getDefaultTextureSampler(materialID);
            ExplicitLodTextureSampler lod = { 0.f };
            const float3 tex = md.usesEmissiveFactor()
                ? sampleTexture(md.texEmissive, s, uv, float4(1.f), lod).rgb * md.emissive
                : sampleTexture(md.texEmissive, s, uv, float4(md.emissive, 1.f), lod).rgb;
            return tex * md.emissiveFactor;
        }
        return float3(0.f);
    }

    /** Evaluates the index of refraction of the medium inside the given material.
        \param[in] materialID Material ID
        \return Index of refraction.
    */
    float evalIoR(const uint materialID)
    {
        return getMaterialHeader(materialID).getIoR();
    }

    /** Resolves TextureHandle from possibly-UDIM to standard TextureHandle
        \param[in] handle Texture handle with possibly UDIM flag
        \param[in, out] uv Texture coordinates, used to determine UDIM, and modified into 0-1 range if UDIMs are used
        \return Texture handle with UDIM flag resolved away
     */
    TextureHandle getResolvedTextureHandle(const TextureHandle handle, inout float2 uv)
    {
#if MATERIAL_SYSTEM_UDIM_INDIRECTION_ENABLED == 0 // we have no UDIMs
        return handle;
#else
        if (!handle.getUdimEnabled())
            return handle;
        uint udimBase = handle.getTextureID();
        uint udimID = udimBase + uint(uv[0]) + 10 * uint(uv[1]);
        uv = frac(uv);
        int texID = -1;
        uint numStructs, stride;
        udimIndirection.GetDimensions(numStructs, stride);
        if (udimID < numStructs)
            texID = udimIndirection[udimID];

        TextureHandle result = handle;
        if (texID == -1)
        {
            result.setMode(TextureHandle::Mode::Uniform);
            return result;
        }
        else
        {
            result.setTextureID(texID);
            result.setUdimEnabled(false);
        }
        return result;
#endif
    }

    /** Resolves TextureHandle for the first UDIM, to get generic texture info
     */
    TextureHandle getResolvedTextureHandle(const TextureHandle handle)
    {
        float2 uv00 = { 0.f, 0.f };
        return getResolvedTextureHandle(handle, uv00);
    }

    /** Get information about a texture.
        \param[in] handle Texture handle.
        \return Texture info or zero initialized struct if no texture.
    */
    TextureInfo getTextureInfo(TextureHandle handle)
    {
        handle = getResolvedTextureHandle(handle);
        TextureInfo info = {};
        switch (handle.getMode())
        {
        case TextureHandle::Mode::Texture:
            {
                const float4 texInfo = materialTextureUvScale[handle.getTextureID()];
                getBucketDimensions((uint(texInfo.z) & 31) >> 1, info.width, info.height, info.mipLevels);
                info.width = uint(info.width * texInfo.x);
                info.height = uint(info.height * texInfo.y);
            }
            info.depth = 1;
        default:
        }
        return info;
    }

    /** A bucket array's size and mip count (WGSL cannot index texture bindings). */
    void getBucketDimensions(uint bucket, out uint width, out uint height, out uint mipLevels)
    {
        uint elements;
        width = 0;
        height = 0;
        mipLevels = 0;
        switch (bucket)
        {
        case 0: materialTextures0.GetDimensions(0, width, height, elements, mipLevels); break;
        case 1: materialTextures1.GetDimensions(0, width, height, elements, mipLevels); break;
        case 2: materialTextures2.GetDimensions(0, width, height, elements, mipLevels); break;
        case 3: materialTextures3.GetDimensions(0, width, height, elements, mipLevels); break;
        case 4: materialTextures4.GetDimensions(0, width, height, elements, mipLevels); break;
        case 5: materialTextures5.GetDimensions(0, width, height, elements, mipLevels); break;
        case 6: materialTextures6.GetDimensions(0, width, height, elements, mipLevels); break;
        case 7: materialTextures7.GetDimensions(0, width, height, elements, mipLevels); break;
        case 8: materialTextures8.GetDimensions(0, width, height, elements, mipLevels); break;
        case 9: materialTextures9.GetDimensions(0, width, height, elements, mipLevels); break;
        case 10: materialTextures10.GetDimensions(0, width, height, elements, mipLevels); break;
        case 11: materialTextures11.GetDimensions(0, width, height, elements, mipLevels); break;
        case 12: materialTextures12.GetDimensions(0, width, height, elements, mipLevels); break;
        case 13: materialTextures13.GetDimensions(0, width, height, elements, mipLevels); break;
        case 14: materialTextures14.GetDimensions(0, width, height, elements, mipLevels); break;
        case 15: materialTextures15.GetDimensions(0, width, height, elements, mipLevels); break;
        default: break;
        }
    }

    /** Samples layer uvw.z of a bucket array. */
    float4 sampleBucket<L:ITextureSampler>(uint bucket, L lod, SamplerState s, float3 uvw, float2 uvScale)
    {
#ifndef MATERIAL_SYSTEM_BUCKET_COUNT
#define MATERIAL_SYSTEM_BUCKET_COUNT 16
#endif
#if MATERIAL_SYSTEM_BUCKET_COUNT == 0
        return float4(0.f);
#elif MATERIAL_SYSTEM_BUCKET_COUNT == 1
        return lod.sampleTexture(materialTextures0, s, uvw, uvScale);
#else
        switch (bucket)
        {
        case 0: return lod.sampleTexture(materialTextures0, s, uvw, uvScale);
        case 1: return lod.sampleTexture(materialTextures1, s, uvw, uvScale);
        case 2: return lod.sampleTexture(materialTextures2, s, uvw, uvScale);
        case 3: return lod.sampleTexture(materialTextures3, s, uvw, uvScale);
#if MATERIAL_SYSTEM_BUCKET_COUNT > 4
        case 4: return lod.sampleTexture(materialTextures4, s, uvw, uvScale);
        case 5: return lod.sampleTexture(materialTextures5, s, uvw, uvScale);
        case 6: return lod.sampleTexture(materialTextures6, s, uvw, uvScale);
        case 7: return lod.sampleTexture(materialTextures7, s, uvw, uvScale);
#endif
#if MATERIAL_SYSTEM_BUCKET_COUNT > 8
        case 8: return lod.sampleTexture(materialTextures8, s, uvw, uvScale);
        case 9: return lod.sampleTexture(materialTextures9, s, uvw, uvScale);
        case 10: return lod.sampleTexture(materialTextures10, s, uvw, uvScale);
        case 11: return lod.sampleTexture(materialTextures11, s, uvw, uvScale);
        case 12: return lod.sampleTexture(materialTextures12, s, uvw, uvScale);
        case 13: return lod.sampleTexture(materialTextures13, s, uvw, uvScale);
        case 14: return lod.sampleTexture(materialTextures14, s, uvw, uvScale);
        case 15: return lod.sampleTexture(materialTextures15, s, uvw, uvScale);
#endif
        default: return float4(0.f);
        }
#endif
    }

    /** Sample data from a texture at a fixed level of detail.
        This is a convenience function for common texture sampling. If the handle is not referring to a texture, zero is returned.
        \param[in] handle Texture handle.
        \param[in] s Texture sampler state.
        \param[in] uv Texture coordinate.
        \param[in] lod Fixed texture level-of-detail.
        \return Sampled color.
    */
    float4 sampleTexture(const TextureHandle handle, SamplerState s, const float2 uv, const float lod)
    {
        ExplicitLodTextureSampler explicitLOD = { lod };
        return sampleTexture(handle, s, uv, float4(0.f), explicitLOD);
    }

    // ---- WebFalcor: per-slot UV set and KHR_texture_transform (MaterialExtension.ts) ----

    /** Section flag and layout constants of the extension record (mirrors MaterialExtension.ts). */
    static const uint kMaterialExtensionHeaderBytes = 16;
    static const uint kMaterialExtensionTextureSlots = 0x1;
    static const uint kTextureSlotBytes = 32;
    static const uint kTextureSlotCount = 14;
    static const uint kMaterialExtensionSpecular = 0x2;
    static const uint kSpecularSectionOffset = kMaterialExtensionHeaderBytes + kTextureSlotCount * kTextureSlotBytes;
    static const uint kMaterialExtensionClearcoat = 0x4;
    static const uint kClearcoatSectionOffset = kSpecularSectionOffset + 32;
    static const uint kMaterialExtensionSheen = 0x8;
    static const uint kSheenSectionOffset = kClearcoatSectionOffset + 32;
    static const uint kMaterialExtensionAnisotropy = 0x10;
    static const uint kAnisotropySectionOffset = kSheenSectionOffset + 32;
    static const uint kMaterialExtensionOcclusion = 0x20;
    static const uint kOcclusionSectionOffset = kAnisotropySectionOffset + 16;
    static const uint kMaterialExtensionNormalScale = 0x40;
    static const uint kMaterialExtensionVolumeThickness = 0x80;
    static const uint kVolumeThicknessSectionOffset = kOcclusionSectionOffset + 16;
    static const uint kMaterialExtensionDiffuseTransmission = 0x100;
    static const uint kDiffuseTransmissionSectionOffset = kVolumeThicknessSectionOffset + 48;
    static const uint kMaterialExtensionIridescence = 0x200;
    static const uint kIridescenceSectionOffset = kDiffuseTransmissionSectionOffset + 96;
    static const uint kMaterialExtensionDispersion = 0x400;
    static const uint kDispersionSectionOffset = kIridescenceSectionOffset + 96;

    /** True when the basic material has an extension record with a texture-slot section. */
    bool hasTextureSlotMapping(const BasicMaterialData data)
    {
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        return ((materialBuffer0.Load(base) >> 16) & kMaterialExtensionTextureSlots) != 0;
    }

    /** UV of a texture slot: the slot's UV set (TEXCOORD_0 or _1) through its 2x3 affine. `footprint` returns the
        largest column length of the affine's linear part, the factor by which the slot's texture footprint grows.
        Normal maps are sampled at this UV in the mesh tangent frame without correction, as three.js, the Khronos
        Sample Renderer and Blender's importer do. */
    float2 getTextureSlotUV(const BasicMaterialData data, const uint slot, const float2 uv, const float2 uv1, out float footprint)
    {
        const uint at = (data.extensionIndex - 1) * 16 + kMaterialExtensionHeaderBytes + slot * kTextureSlotBytes;
        return loadTextureMapping(at, uv, uv1, footprint);
    }

    float2 loadTextureMapping(const uint at, const float2 uv, const float2 uv1, out float footprint)
    {
        const float4 row0 = asfloat(materialBuffer0.Load4(at));      // m00 m01 m02 m10
        const float4 row1 = asfloat(materialBuffer0.Load4(at + 16)); // m11 m12 uvSet reserved
        const float2 source = asuint(row1.z) == 1 ? uv1 : uv;
        const float2x2 linear = float2x2(row0.x, row0.y, row0.w, row1.x);
        footprint = sqrt(max(dot(float2(row0.x, row0.w), float2(row0.x, row0.w)), dot(float2(row0.y, row1.x), float2(row0.y, row1.x))));
        return mul(linear, source) + float2(row0.z, row1.y);
    }

    /** Sample a material texture slot. Without a texture-slot record this is exactly sampleTexture(handle, s, uv, ...),
        so materials without one sample as before. With one, the slot's UV set and transform apply and its LOD
        footprint scales with the transform (implicit-derivative samplers follow the transformed UV by themselves). */
    float4 sampleTextureSlot<L:ITextureSampler>(const BasicMaterialData data, const uint slot, TextureHandle handle, SamplerState s, const float2 uv, const float2 uv1, const float4 uniformValue, L lod)
    {
#if MATERIAL_SYSTEM_BUCKET_COUNT == 0
        return uniformValue;
#else
        if (!hasTextureSlotMapping(data)) return sampleTexture(handle, s, uv, uniformValue, lod);
        float footprint;
        const float2 slotUV = getTextureSlotUV(data, slot, uv, uv1, footprint);
        return sampleTexture(handle, s, slotUV, uniformValue, lod, footprint);
#endif
    }

    /** WebFalcor: KHR_materials_specular of a basic material at uv, when its extension record has the section.
        \param[out] factor specularFactor (times the specularTexture A channel).
        \param[out] color specularColorFactor times the specularColorTexture (baked without the factor, so above 1 survives).
        \return False without the section (F0 stays the IoR-derived value).
    */
    bool getSpecularExtension<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, const float2 uv1, L lod, out float factor, out float3 color)
    {
        factor = 1.f;
        color = float3(1.f);
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionSpecular) == 0) return false;
        const uint at = base + kSpecularSectionOffset;
        const float4 constants = asfloat(materialBuffer0.Load4(at)); // factor, colour rgb
        const uint2 handles = materialBuffer0.Load2(at + 16);
        // Unfactored raw textures: specularTexture carries weight in A, specularColorTexture in RGB; multiply by shader constants (A199).
        factor = sampleTextureSlot(data, 5 /* TextureSlot.SpecularFactor */, TextureHandle(handles.x), s, uv, uv1, float4(1.f), lod).a * constants.x;
        color = sampleTextureSlot(data, 6 /* TextureSlot.SpecularColor */, TextureHandle(handles.y), s, uv, uv1, float4(1.f), lod).rgb * constants.yzw;
        return true;
    }

    /** WebFalcor: KHR_materials_clearcoat of a basic material at uv, when its extension record has the section.
        \param[out] factor clearcoatFactor (times clearcoatTexture R).
        \param[out] roughness clearcoatRoughnessFactor (times clearcoatRoughnessTexture G).
        \param[out] encodedNormal clearcoatNormalTexture texel ([0,1]-encoded RGB, scaled by clearcoatNormalScale) when hasNormal.
        \return False without a coat.
    */
    bool getClearcoatExtension<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, const float2 uv1, L lod, out float factor, out float roughness, out bool hasNormal, out float3 encodedNormal)
    {
        factor = 0.f;
        roughness = 0.f;
        hasNormal = false;
        encodedNormal = float3(0.5f, 0.5f, 1.f);
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionClearcoat) == 0) return false;
        const uint at = base + kClearcoatSectionOffset;
        const float3 constants = asfloat(materialBuffer0.Load3(at)); // factor, roughness, normalScale
        const uint3 handles = materialBuffer0.Load3(at + 16);
        factor = sampleTextureSlot(data, 7 /* TextureSlot.ClearcoatFactor */, TextureHandle(handles.x), s, uv, uv1, float4(1.f), lod).r * constants.x;
        roughness = sampleTextureSlot(data, 8 /* TextureSlot.ClearcoatRoughness */, TextureHandle(handles.y), s, uv, uv1, float4(1.f), lod).g * constants.y;
        hasNormal = getResolvedTextureHandle(TextureHandle(handles.z)).getMode() == TextureHandle::Mode::Texture;
        if (hasNormal)
        {
            encodedNormal = sampleTextureSlot(data, 9 /* TextureSlot.ClearcoatNormal */, TextureHandle(handles.z), s, uv, uv1, float4(0.f), lod).rgb;
            if (constants.z != 1.f)
            {
                float3 n = encodedNormal * 2.f - 1.f;
                n.xy *= constants.z;
                const float len2 = dot(n, n);
                n = len2 > 0.f ? n * rsqrt(len2) : float3(0.f, 0.f, 1.f);
                encodedNormal = n * 0.5f + 0.5f;
            }
        }
        return factor > 0.f;
    }

    /** WebFalcor: KHR_materials_sheen of a basic material at uv, when its extension record has the section.
        \param[out] color sheenColorFactor (times sheenColorTexture RGB).
        \param[out] roughness sheenRoughnessFactor (times sheenRoughnessTexture A).
        \return False without sheen.
    */
    bool getSheenExtension<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, const float2 uv1, L lod, out float3 color, out float roughness)
    {
        color = float3(0.f);
        roughness = 0.f;
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionSheen) == 0) return false;
        const uint at = base + kSheenSectionOffset;
        const float4 constants = asfloat(materialBuffer0.Load4(at)); // colour rgb, roughness
        const uint2 handles = materialBuffer0.Load2(at + 16);
        color = sampleTextureSlot(data, 10 /* TextureSlot.SheenColor */, TextureHandle(handles.x), s, uv, uv1, float4(1.f), lod).rgb * constants.xyz;
        roughness = sampleTextureSlot(data, 11 /* TextureSlot.SheenRoughness */, TextureHandle(handles.y), s, uv, uv1, float4(1.f), lod).a * constants.w;
        return any(color > 0.f);
    }

    /** WebFalcor: KHR_materials_anisotropy of a basic material at uv, when its extension record has the section.
        \param[out] strength anisotropyStrength times the texture's B.
        \param[out] direction anisotropy direction in the tangent plane (x along the tangent, y the bitangent): the
            texture's RG mapped to [-1, 1] (else (1, 0)), rotated counter-clockwise by anisotropyRotation.
        \return False without anisotropy.
    */
    bool getAnisotropyExtension<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, const float2 uv1, L lod, out float strength, out float2 direction)
    {
        strength = 0.f;
        direction = float2(1.f, 0.f);
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionAnisotropy) == 0) return false;
        const uint at = base + kAnisotropySectionOffset;
        const float2 constants = asfloat(materialBuffer0.Load2(at)); // strength, rotation
        const TextureHandle handle = TextureHandle(materialBuffer0.Load(at + 8));
        const float3 texel = sampleTextureSlot(data, 12 /* TextureSlot.Anisotropy */, handle, s, uv, uv1, float4(1.f, 0.5f, 1.f, 1.f), lod).rgb;
        float2 d = texel.rg * 2.f - 1.f;
        d = dot(d, d) > 1e-8f ? normalize(d) : float2(1.f, 0.f);
        const float c = cos(constants.y), sn = sin(constants.y);
        direction = float2(c * d.x - sn * d.y, sn * d.x + c * d.y);
        strength = constants.x * texel.b;
        return strength > 0.f;
    }

    /** Standard specular slot: MetalRough uses G/B factors, glTF SpecGloss uses linear RGBA factors. */
    float4 sampleStandardSpecular<L:ITextureSampler>(const BasicMaterialData data, SamplerState s,
        const float2 uv, const float2 uv1, L lod)
    {
        const bool factors = data.usesSpecularTextureFactors();
        float4 spec = sampleTextureSlot(data, 1 /* TextureSlot.Specular */, data.texSpecular, s, uv, uv1,
            factors ? float4(1.f) : float4(data.specular), lod);
        if (factors)
        {
#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
            if (data.getShadingModel() == ShadingModel::SpecGloss) return spec * float4(data.specular);
#endif
            spec.gb *= data.specular.gb;
        }
        return spec;
    }

    /** WebFalcor: F90 of a standard material's specular reflection. With KHR_materials_specular it is 1 for a
        weight > 0 (Cycles keeps F90 = 1 and only rescales F0) and metallic for weight 0 (no dielectric lobe), else 1. */
    float getSpecularF90<L:ITextureSampler>(const uint materialID, const float2 uv, const float2 uv1, L lod)
    {
        if (!isBasicMaterial(materialID) || materialData[materialID].header.getMaterialType() != MaterialType::Standard) return 1.f;
        const BasicMaterialData data = getBasicMaterialData(materialID);
        if (data.extensionIndex == 0) return 1.f;
        SamplerState s = getTextureSampler(materialData[materialID].header.getDefaultTextureSamplerID());
        float weight;
        float3 color;
        if (!getSpecularExtension(data, s, uv, uv1, lod, weight, color)) return 1.f;
        const float4 spec = sampleStandardSpecular(data, s, uv, uv1, lod);
        return weight > 0.f ? 1.f : spec.b;
    }

    /** WebFalcor: the plain diffuse albedo of a standard material for DeferredLighting's model (render-fix):
        base colour x (1 - metallic) (SpecGloss: the diffuse colour) x (1 - specular transmission weight), without the
        layers that BSDFProperties.diffuseReflectionAlbedo already folds in (the clearcoat's 1 - c Fc and the Charlie
        sheen), because DeferredLighting's model layers coat and sheen itself. False for non-standard materials. */
    bool getPrincipledDiffuseAlbedo<L:ITextureSampler>(const uint materialID, const float2 uv, const float2 uv1, L lod, out float3 albedo)
    {
        albedo = float3(0.f);
        if (!isBasicMaterial(materialID) || materialData[materialID].header.getMaterialType() != MaterialType::Standard) return false;
        const BasicMaterialData data = getBasicMaterialData(materialID);
        SamplerState s = getTextureSampler(materialData[materialID].header.getDefaultTextureSamplerID());
        const float3 baseColor = data.usesBaseColorFactor()
            ? sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, uv, uv1, float4(1.f), lod).rgb * data.baseColor.rgb
            : sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, uv, uv1, data.baseColor, lod).rgb;
        const float4 spec = sampleStandardSpecular(data, s, uv, uv1, lod);
        albedo = baseColor * (1.f - spec.b);
        float specularTransmission = getSpecularTransmission(data, s, uv, uv1, lod);
#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
        if (data.getShadingModel() == ShadingModel::MetalRough)
        {
            // A186: match StandardMaterial — MetalRough specularTransmission is modulated once by (1 - metallic).
            specularTransmission *= (1.f - spec.b);
        }
        else
        {
            albedo = baseColor * data.getSpecGlossDiffuseScale(spec.rgb);
        }
#else
        specularTransmission *= (1.f - spec.b);
#endif
        albedo *= 1.f - saturate(specularTransmission);
        return true;
    }

    /** WebFalcor: the Principled lobes a standard material builds (as StandardMaterial.setupBSDF does): metallic, base
        colour (the metallic lobe's F0) and the dielectric lobe's F0 = saturate(F0(ior) * KHR specular weight * colour),
        0 for weight 0 (no dielectric lobe, as Cycles). SpecGloss materials: metallic 0, F0 = their specular colour.
        DeferredLighting's energy terms (BsdfEnergyLut.slangh) use them. False for non-standard materials. */
    bool getPrincipledLobes<L:ITextureSampler>(const uint materialID, const float2 uv, const float2 uv1, L lod, out float metallic, out float3 baseColor, out float3 dielectricF0)
    {
        metallic = 0.f;
        baseColor = float3(0.f);
        dielectricF0 = float3(0.f);
        if (!isBasicMaterial(materialID) || materialData[materialID].header.getMaterialType() != MaterialType::Standard) return false;
        const BasicMaterialData data = getBasicMaterialData(materialID);
        SamplerState s = getTextureSampler(materialData[materialID].header.getDefaultTextureSamplerID());
        const float IoR = materialData[materialID].header.getIoR();
        const float f = (IoR - 1.f) / (IoR + 1.f);
        const float F0 = f * f;
        baseColor = data.usesBaseColorFactor()
            ? sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, uv, uv1, float4(1.f), lod).rgb * data.baseColor.rgb
            : sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, uv, uv1, data.baseColor, lod).rgb;
        const float4 spec = sampleStandardSpecular(data, s, uv, uv1, lod);
#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
        if (data.getShadingModel() != ShadingModel::MetalRough)
        {
            dielectricF0 = saturate(spec.rgb);
            return true;
        }
#endif
        metallic = spec.b;
        float specularWeight;
        float3 specularColor;
        if (data.extensionIndex != 0 && getSpecularExtension(data, s, uv, uv1, lod, specularWeight, specularColor))
            dielectricF0 = saturate(float3(F0) * specularWeight * specularColor);
        else
            dielectricF0 = float3(F0);
        return true;
    }

    /** WebFalcor: glTF 2.0 normalTexture.scale (1.0 when unset, A199). */
    float getNormalScale(const BasicMaterialData data)
    {
        if (data.extensionIndex == 0) return 1.f;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionNormalScale) == 0) return 1.f;
        return asfloat(materialBuffer0.Load(base + 8));
    }

    /** Raster refraction thickness in object units. A zero texture sample is authored thickness zero. */
    bool getVolumeThickness<L:ITextureSampler>(const BasicMaterialData data, SamplerState s,
        const float2 uv, const float2 uv1, L lod, out float thickness)
    {
        thickness = 0.f;
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionVolumeThickness) == 0) return false;
        const uint at = base + kVolumeThicknessSectionOffset;
        const uint2 volume = materialBuffer0.Load2(at);
        float footprint;
        const float2 mapped = loadTextureMapping(at + 16, uv, uv1, footprint);
        thickness = asfloat(volume.x) * sampleTexture(TextureHandle(volume.y), s, mapped, float4(1.f), lod, footprint).g;
        return true;
    }

    /** WebFalcor: KHR_materials_diffuse_transmission of a basic material at uv, when its extension record has the section.
        \param[out] factor diffuseTransmissionFactor times the diffuseTransmissionTexture A channel.
        \param[out] color diffuseTransmissionColorFactor times the diffuseTransmissionColorTexture.
        \return False without the section (the constant diffuseTransmission and transmission colour apply).
    */
    bool getDiffuseTransmissionExtension<L:ITextureSampler>(const BasicMaterialData data, SamplerState s,
        const float2 uv, const float2 uv1, L lod, out float factor, out float3 color)
    {
        factor = 0.f;
        color = float3(1.f);
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionDiffuseTransmission) == 0) return false;
        const uint at = base + kDiffuseTransmissionSectionOffset;
        const float4 constants = asfloat(materialBuffer0.Load4(at)); // factor, colour r g b
        const uint2 handles = materialBuffer0.Load2(at + 16);
        float footprint;
        const float2 mappedFactor = loadTextureMapping(at + 32, uv, uv1, footprint);
        factor = constants.x * sampleTexture(TextureHandle(handles.x), s, mappedFactor, float4(1.f), lod, footprint).a;
        float footprintColor;
        const float2 mappedColor = loadTextureMapping(at + 64, uv, uv1, footprintColor);
        color = constants.yzw * sampleTexture(TextureHandle(handles.y), s, mappedColor, float4(1.f), lod, footprintColor).rgb;
        return true;
    }

    /** WebFalcor (A408): KHR_materials_iridescence parameters at uv.
        \param[out] factor Effective iridescence blend factor in [0, 1] (iridescenceFactor * texFactor.r).
        \param[out] ior Thin-film dielectric index of refraction (>= 1).
        \param[out] thickness Thin-film thickness in nm (lerp(thicknessMin, thicknessMax, texThickness.g); thicknessMax when untextured).
        \return True when the record carries the iridescence section and effective factor > 0.
    */
    bool getIridescenceExtension<L:ITextureSampler>(const BasicMaterialData data, SamplerState s,
        const float2 uv, const float2 uv1, L lod, out float factor, out float ior, out float thickness)
    {
        factor = 0.f;
        ior = 1.3f;
        thickness = 0.f;
        if (data.extensionIndex == 0) return false;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionIridescence) == 0) return false;
        const uint at = base + kIridescenceSectionOffset;
        const float4 constants = asfloat(materialBuffer0.Load4(at)); // factor, ior, thicknessMin, thicknessMax
        const uint2 handles = materialBuffer0.Load2(at + 16);
        float footprintFactor;
        const float2 mappedFactor = loadTextureMapping(at + 32, uv, uv1, footprintFactor);
        factor = saturate(constants.x * sampleTexture(TextureHandle(handles.x), s, mappedFactor, float4(1.f), lod, footprintFactor).r);
        if (factor <= 0.f) return false;
        float footprintThickness;
        const float2 mappedThickness = loadTextureMapping(at + 64, uv, uv1, footprintThickness);
        const float tSample = sampleTexture(TextureHandle(handles.y), s, mappedThickness, float4(1.f), lod, footprintThickness).g;
        ior = max(constants.y, 1.f);
        thickness = max(lerp(constants.z, constants.w, tSample), 0.f);
        return true;
    }

    /** WebFalcor (A408): KHR_materials_dispersion strength (20 / Abbe number, >= 0; 0 when absent). */
    float getDispersionExtension(const BasicMaterialData data)
    {
        if (data.extensionIndex == 0) return 0.f;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionDispersion) == 0) return 0.f;
        return max(asfloat(materialBuffer0.Load(base + kDispersionSectionOffset)), 0.f);
    }

    /** WebFalcor: glTF 2.0 occlusionTexture factor at uv: lerp(1, occ.r, strength), 1.0 when absent (A199). */
    float getOcclusion<L:ITextureSampler>(const uint materialID, const float2 uv, const float2 uv1, L lod)
    {
        if (!isBasicMaterial(materialID)) return 1.f;
        const BasicMaterialData data = getBasicMaterialData(materialID);
        if (data.extensionIndex == 0) return 1.f;
        const uint base = (data.extensionIndex - 1) * 16;
        if (((materialBuffer0.Load(base) >> 16) & kMaterialExtensionOcclusion) == 0) return 1.f;
        const uint at = base + kOcclusionSectionOffset;
        const float strength = asfloat(materialBuffer0.Load(at));
        const TextureHandle handle = TextureHandle(materialBuffer0.Load(at + 4));
        SamplerState s = getTextureSampler(materialData[materialID].header.getDefaultTextureSamplerID());
        const float occ = sampleTextureSlot(data, 13 /* TextureSlot.Occlusion */, handle, s, uv, uv1, float4(1.f), lod).r;
        return lerp(1.f, saturate(occ), saturate(strength));
    }

    /** Lagarde & de Rousiers 2014 (Moving Frostbite to PBR, eq. 74) specular AO from scalar material AO,
        using GGX alpha = roughness^2 (matching SkyVisibility.slangh).
        Returns 1.0 exactly when ao >= 1.0; approaches ao at roughness = 1.0; preserves grazing specular at low roughness. */
    float computeMaterialSpecularAO(const float NoV, const float ao, const float roughness)
    {
        const float alpha = roughness * roughness;
        return ao >= 1.f ? 1.f : saturate(pow(NoV + ao, exp2(-16.f * alpha - 1.f)) - 1.f + ao);
    }

    /** WebFalcor: transmission color of a basic material at uv (applies shader-constant factor when usesBaseColorFactor, A199). */
    float3 getTransmissionColor<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, const float2 uv1, L lod)
    {
        return data.usesBaseColorFactor()
            ? sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texTransmission, s, uv, uv1, float4(1.f), lod).rgb * float3(data.transmission)
            : sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texTransmission, s, uv, uv1, float4(float3(data.transmission), 0.f), lod).rgb;
    }

    /** WebFalcor: the specular transmission weight of a basic material at uv. The R channel of its transmission-weight
        texture (times the shader-constant specularTransmission when usesTransmissionWeightFactor, A199) when it has one,
        else the constant specularTransmission. StandardMaterial and GlassRefraction share this.
    */
    float getSpecularTransmission<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, L lod)
    {
        return getSpecularTransmission(data, s, uv, uv, lod);
    }

    /// Same, with the second UV set for a transmission-weight slot mapped onto TEXCOORD_1.
    float getSpecularTransmission<L:ITextureSampler>(const BasicMaterialData data, SamplerState s, const float2 uv, const float2 uv1, L lod)
    {
        return data.usesTransmissionWeightFactor()
            ? sampleTextureSlot(data, 4 /* TextureSlot.TransmissionWeight */, data.texSpecularTransmission, s, uv, uv1, float4(1.f), lod).r * float(data.specularTransmission)
            : sampleTextureSlot(data, 4 /* TextureSlot.TransmissionWeight */, data.texSpecularTransmission, s, uv, uv1, float4(data.specularTransmission), lod).r;
    }

    /** Sample data from a texture.
        \param[in] handle Texture handle.
        \param[in] s Sampler state.
        \param[in] uv Texture coordinate.
        \param[in] uniformValue Value to return if texture handle is referring to a uniform value.
        \param[in] lod Method for computing texture level-of-detail, must implement the `ITextureSampler` interface.
        \return Sampled color.
    */
    float4 sampleTexture<L:ITextureSampler>(TextureHandle handle, SamplerState s, float2 uv, const float4 uniformValue, L lod)
    {
        return sampleTexture(handle, s, uv, uniformValue, lod, 1.f);
    }

    /** WebFalcor: as above, with the texture footprint scaled by `footprint` for samplers with an explicit footprint
        (ray cones, ray differentials, explicit gradients), used by per-slot UV transforms. */
    float4 sampleTexture<L:ITextureSampler>(TextureHandle handle, SamplerState s, float2 uv, const float4 uniformValue, L lod, const float footprint)
    {
#if MATERIAL_SYSTEM_BUCKET_COUNT == 0
        return uniformValue;
#else
        handle = getResolvedTextureHandle(handle, uv);
        switch (handle.getMode())
        {
        case TextureHandle::Mode::Uniform:
            return uniformValue;
        case TextureHandle::Mode::Texture:
            {
                const uint textureID = handle.getTextureID();
                // Per-texture info: uvScale.xy (the texture's share of its layer,
                // which it tiles), array selector (+2 when the tiles fill the
                // layer exactly), layer. Exact tiling repeats like WRAP addressing
                // with continuous derivatives; otherwise frac() wraps in texture
                // space so UVs don't land in the partial tiles.
                const float4 texInfo = materialTextureUvScale[textureID];
                const uint packed = uint(texInfo.z);
                const uint code = packed & 31;
#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
                const uint state = packed >> 5;
                if (state != 0)
                {
                    uint w, h, levels;
                    getBucketDimensions(code >> 1, w, h, levels);
                    const uint2 dim = uint2(round(float2(w, h) * texInfo.xy));
                    const uint maxMip = min(levels - 1, uint(floor(log2(float(max(dim.x, dim.y))))));
                    const bool fixedFilterAtBase = ((state >> 3) & 3) == 0 && ((state >> 1) & 1) == ((state >> 2) & 1);
                    const float lambda = fixedFilterAtBase ? 0.f : lod.getAuthoredLod(uv, float2(dim) * footprint);
                    AuthoredMaterialTextureSampler authored = { state, lambda, dim, maxMip };
                    return sampleBucket(code >> 1, authored, s, float3(uv, texInfo.w), texInfo.xy);
                }
#endif
                float2 wrappedUV = uv;
                if ((code & 1) == 0 && any(texInfo.xy < float2(1.f)))
                    wrappedUV = frac(uv);
                const float2 scaledUV = wrappedUV * texInfo.xy;
                return sampleBucket(code >> 1, lod, s, float3(scaledUV, texInfo.w), texInfo.xy * footprint);
            }
        default:
            return float4(0.f);
        }
#endif
    }

    /** Load displacement mapping data for the given material.
    */
    void loadDisplacementData(const uint materialID, out DisplacementData displacementData)
    {
        // Note we can't zero initialize struct containing resources.
        displacementData.scale = 0.f;
        displacementData.bias = 0.f;
        displacementData.size = {};

        uint textureID = 0;
        uint samplerID = 0;
        uint displacementMinSamplerID = 0;
        uint displacementMaxSamplerID = 0;

        // Cast the material data to a BasicMaterialData struct.
        // TODO: This is a workaround until all materials support displacement (#1310).
        if (isBasicMaterial(materialID))
        {
            BasicMaterialData md = getBasicMaterialData(materialID);

            displacementData.scale = md.displacementScale;
            displacementData.bias = md.displacementOffset;

            TextureHandle displacementHandle = getResolvedTextureHandle(md.texDisplacementMap);
            if (displacementHandle.getMode() == TextureHandle::Mode::Texture)
            {
                webfalcorDisplacementTexture.GetDimensions(displacementData.size.x, displacementData.size.y);
            }
        }

        // The min/max reduction samplers are unused (kShellForceMaxThickness
        // override); the plain sampler stands in for all three.
        displacementData.texture = webfalcorDisplacementTexture;
        displacementData.samplerState = materialSampler0;
        displacementData.samplerStateMin = materialSampler0;
        displacementData.samplerStateMax = materialSampler0;
    }

    /** Perform alpha test at a hit point and return the result.
        \param[in] v Interpolated vertex data.
        \param[in] materialID Material ID at the hit.
        \param[in] lod Method for computing texture level-of-detail, must implement the `ITextureSampler` interface.
        \return True if hit should be ignored/discarded.
    */
    bool alphaTest<L : ITextureSampler>(const VertexData v, const uint materialID, L lod)
    {
        // Load the material header first and early out if alpha test not supported.
        const MaterialHeader header = materialData[materialID].header;

        if (header.getAlphaMode() != AlphaMode::Mask) return false;

        SamplerState s = getTextureSampler(header.getDefaultTextureSamplerID());
        float alpha;
        if (isBasicMaterial(materialID))
        {
            // The alpha texture is the base colour texture: sample it through the base colour slot's UV set and
            // transform, so cutouts line up with the shaded colour.
            const BasicMaterialData basic = getBasicMaterialData(materialID);
            const TextureHandle handle = header.getAlphaTextureHandle();
            // Texture optimization folds constant RGBA into baseColor. It is the
            // opacity for a uniform MASK, even without a glTF color factor.
            if (handle.getMode() == TextureHandle::Mode::Uniform)
            {
                alpha = basic.baseColor.a;
            }
            else
            {
                alpha = sampleTextureSlot(basic, 0 /* TextureSlot.BaseColor */, handle, s, v.texC, v.getTexC1(), float4(1.f), lod).a;
                if (basic.usesBaseColorFactor()) alpha *= basic.baseColor.a;
            }
        }
        else
        {
            alpha = sampleTexture(header.getAlphaTextureHandle(), s, v.texC, float4(1.f), lod).a;
        }
        float alphaThreshold = header.getAlphaThreshold();

        return evalAlphaTest(alpha, alphaThreshold, v.posW);
    }

    /** WebFalcor: base-colour opacity alpha at a hit point (for glTF alphaMode BLEND shading and ray transmittance). */
    float getBaseColorAlpha<L : ITextureSampler>(const VertexData v, const uint materialID, L lod)
    {
        const MaterialHeader header = materialData[materialID].header;
        SamplerState s = getTextureSampler(header.getDefaultTextureSamplerID());
        if (isBasicMaterial(materialID))
        {
            const BasicMaterialData basic = getBasicMaterialData(materialID);
            float alpha = sampleTextureSlot(basic, 0 /* TextureSlot.BaseColor */, header.getAlphaTextureHandle(), s, v.texC, v.getTexC1(), float4(1.f), lod).a;
            if (basic.usesBaseColorFactor()) alpha *= basic.baseColor.a;
            return saturate(alpha);
        }
        return saturate(sampleTexture(header.getAlphaTextureHandle(), s, v.texC, float4(1.f), lod).a);
    }

    /** Perform alpha test at a hit point and return the result.
        This version samples alpha at a fixed level of detail.
        \param[in] v Interpolated vertex data.
        \param[in] materialID Material ID at the hit.
        \param[in] lod Fixed texture level of detail.
        \return True if hit should be ignored/discarded.
    */
    bool alphaTest(const VertexData v, const uint materialID, const float lod)
    {
        ExplicitLodTextureSampler explicitLOD = { lod };
        return alphaTest(v, materialID, explicitLOD);
    }

    bool lightProfilesEnabled()
    {
        return kUseLightProfile;
    }

    /// Returns true when the material uses LightProfile
    bool hasLightProfile(const uint materialID)
    {
        if (!lightProfilesEnabled())
            return false;
        return getMaterialHeader(materialID).isLightProfileEnabled();
    }

    /// Evaluates the light profile.
    /// Assumes that `hasLightProfile` has been checked.
    /// TODO: Extend to take const uint materialID once materials can have different profiles
    float evalLightProfile(const float cosTheta)
    {
        if (!lightProfilesEnabled())
            return 1.f;
        return lightProfile.eval(cosTheta);
    }
};

#ifdef MATERIAL_SYSTEM_PARAMETER_BLOCK
// Declare parameter block used for shader reflection.
ParameterBlock<MaterialSystem> gMaterialsBlock;
void main() {};
#endif
