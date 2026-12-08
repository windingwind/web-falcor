/**
 * WebFalcor override of Rendering/Materials/StandardMaterial.slang (docs §4.3).
 * Diff vs upstream: '= {}' initializers replaced with plain declarations
 * (newer Slang rejects them for structs with synthesized initializers; all
 * fields are assigned below).
 */
/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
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
__exported import Rendering.Materials.IMaterial;
__exported import Rendering.Materials.StandardMaterialInstance;
import Scene.Material.StandardMaterialParamLayout;
import Scene.Material.BasicMaterialData;
import Scene.Material.ShadingUtils;

/** Whether emission reaches the viewer: front faces only, except for a double-sided material without active lobes
    (WebFalcor: the glTF importer's KHR_materials_unlit mapping), which emits from both faces as unlit surfaces do.
*/
bool emitsTowardViewer(const ShadingData sd)
{
    return sd.frontFacing || sd.mtl.isTwoSidedEmission() || (sd.mtl.isDoubleSided() && sd.mtl.getActiveLobes() == 0);
}

/** Flips the shading normal for backfacing hits on double-sided materials or opaque glTF materials carrying
    twoSidedShading (A371: Cycles-matched shading on unculled backfaces without disabling explicit culling).
*/
[Differentiable]
void flipStandardShadingNormal(const ShadingData sd, inout ShadingFrame sf)
{
    if (!sd.frontFacing && (sd.mtl.isDoubleSided() || sd.mtl.isTwoSidedShading()))
    {
        sf.N = -sf.N;
    }
}

/** Implementation of Falcor's standard surface material.

    The material is a linear combination of six BSDF lobes handling
    delta/specular/diffuse reflection and transmission.

    By default, the material is single-sided and the back side black.
    Double-sided materials are supported by mirroring the BSDF around the
    shading normal. This is possible because the material is not layered.
*/
struct StandardMaterial : MaterialBase, IMaterial
{
    BasicMaterialData data;

    // Specify that the associated `BSDF` type is `StandardMaterialInstance`.
    typedef StandardMaterialInstance MaterialInstance;

    StandardMaterialInstance setupMaterialInstance(const MaterialSystem ms, const ShadingData sd, const ITextureSampler lod, const uint hints)
    {
        SamplerState s = ms.getTextureSampler(header.getDefaultTextureSamplerID());

        float4 transmissionSpecular = float4(1.f);
        StandardSurfaceData d; // WebFalcor: '= {}' rejected by newer Slang

        float16_t IoR = header.getIoR();
        d.eta = sd.frontFacing ? (sd.IoR / IoR) : (IoR / sd.IoR);
        d.diffuseTransmission = data.diffuseTransmission;
        // WebFalcor: a transmission-weight texture (glTF transmissionTexture) replaces the constant; without one the
        // sample returns the constant unchanged.
        d.specularTransmission = ms.getSpecularTransmission(data, s, sd.uv, sd.uv1, lod);
        // WebFalcor: KHR_materials_diffuse_transmission replaces the constant factor with its per-texel factor and tints the
        // transmitted light by its own colour (the glTF diffuse BTDF), unless specular transmission needs the base-colour tint.
        float dtFactor;
        float3 dtColor;
        const bool hasDiffuseTransmissionExtension = ms.getDiffuseTransmissionExtension(data, s, sd.uv, sd.uv1, lod, dtFactor, dtColor);
        if (hasDiffuseTransmissionExtension) d.diffuseTransmission = dtFactor;

        // Calculate the specular reflectance for dielectrics from the IoR, as in the Disney BSDF [Burley 2015].
        // UE4 uses 0.08 multiplied by a default specular value of 0.5, hence F0=0.04 as default. The default IoR=1.5 gives the same result.
        float f = (IoR - 1.f) / (IoR + 1.f);
        float F0 = f * f;

        // Sample base color.
        const float3 baseColor = data.usesBaseColorFactor()
            ? ms.sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, sd.uv, sd.uv1, float4(1.f), lod).rgb * data.baseColor.rgb
            : ms.sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, sd.uv, sd.uv1, data.baseColor, lod).rgb;

        // Sample the specular texture.
        // Depending on the shading model this encodes the material parameters differently.
        const float4 spec = ms.sampleStandardSpecular(data, s, sd.uv, sd.uv1, lod);
        // WebFalcor (A211): the Principled lobes for the energy terms (MaterialSystem.getPrincipledLobes' values).
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f);
        float3 lobeDielectricF0 = float3(0.f);

#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
        if (data.getShadingModel() == ShadingModel::MetalRough)
#endif
        {
            // G - Roughness; B - Metallic
            d.diffuse = lerp(baseColor, float3(0), spec.b);
            lobeMetallic = spec.b;
            lobeBase = baseColor;
            // A186: glTF/Principled transmission applies only to the dielectric share (1 - metallic),
            // evaluated per texel so metallicRoughnessTexture masks out transmission on metal regions.
            d.specularTransmission *= (1.f - spec.b);
            if (hasDiffuseTransmissionExtension) d.diffuseTransmission *= (1.f - spec.b); // the dielectric share only, as the glTF mix
            // KHR_materials_specular as Blender imports it into the Principled BSDF (IOR Level = weight / 2, Specular
            // Tint = colour) and Cycles renders it: F0 = saturate(F0(ior) * weight * colour) with F90 = 1, and no
            // dielectric specular lobe at all for weight 0 (the material instance's reflection scale).
            float specularWeight;
            float3 specularColor;
            if (ms.getSpecularExtension(data, s, sd.uv, sd.uv1, lod, specularWeight, specularColor))
            {
                lobeDielectricF0 = saturate(float3(F0) * specularWeight * specularColor);
                d.specular = lerp(lobeDielectricF0, baseColor, spec.b);
                transmissionSpecular = float4(specularColor, specularWeight);
            }
            else
            {
                lobeDielectricF0 = float3(F0);
                d.specular = lerp(float3(F0), baseColor, spec.b);
            }
            d.roughness = spec.g;
            d.metallic = spec.b;
        }
#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
        else // ShadingModel::SpecGloss
        {
            d.diffuse = baseColor * data.getSpecGlossDiffuseScale(spec.rgb);
            d.specular = spec.rgb;
            d.roughness = 1 - spec.a;
            d.metallic = getMetallic(d.diffuse, d.specular);
            lobeDielectricF0 = saturate(spec.rgb);
        }
#endif
        if (d.diffuseTransmission > 0.f || d.specularTransmission > 0.f)
        {
            d.transmission = (hasDiffuseTransmissionExtension && d.specularTransmission <= 0.f) ? dtColor : ms.getTransmissionColor(data, s, sd.uv, sd.uv1, lod);
        }

#if defined(SCENE_DIFFUSE_ALBEDO_MULTIPLIER)
        // DEMO21
        if (SCENE_DIFFUSE_ALBEDO_MULTIPLIER != 1.f)
        {
            d.diffuse = saturate(d.diffuse * SCENE_DIFFUSE_ALBEDO_MULTIPLIER);
        }
#endif

        // Compute final shading frame.
        ShadingFrame sf = sd.frame;
        if (isNormalMappingEnabled(hints))
        {
            float3 encodedNormal = ms.sampleTextureSlot(data, 2 /* TextureSlot.Normal */, data.texNormalMap, s, sd.uv, sd.uv1, float4(0.f), lod).rgb;
            const float normalScale = ms.getNormalScale(data);
            if (data.getNormalMapType() != NormalMapType::None && normalScale != 1.f)
            {
                float3 n = encodedNormal * 2.f - 1.f;
                n.xy *= normalScale;
                const float len2 = dot(n, n);
                n = len2 > 0.f ? n * rsqrt(len2) : float3(0.f, 0.f, 1.f);
                encodedNormal = n * 0.5f + 0.5f;
            }
            sf = computeShadingFrameFromNormalMap(sd, data.getNormalMapType(), encodedNormal);
        }
        flipStandardShadingNormal(sd, sf);

        // Sample the emissive texture.
        // The standard material supports uniform emission over the hemisphere.
        // Note that the material is only emissive on the front-facing side; see emitsTowardViewer().
        float3 emission = {};
        if (emitsTowardViewer(sd))
        {
            const float3 emissiveTex = data.usesEmissiveFactor()
                ? ms.sampleTextureSlot(data, 3 /* TextureSlot.Emissive */, data.texEmissive, s, sd.uv, sd.uv1, float4(1.f), lod).rgb * data.emissive
                : ms.sampleTextureSlot(data, 3 /* TextureSlot.Emissive */, data.texEmissive, s, sd.uv, sd.uv1, float4(data.emissive, 1), lod).rgb;
            emission = emissiveTex * data.emissiveFactor;
        }

        d.scatterXAndAnisotropy = (data.volBits0 >> 16) | ((data.volBits4 & 0xffff) << 16);
        d.scatterYZ = data.volBits1;
        d.hasEntryPointVolumeProperties = data.getHasEntryPointVolumeProperties();

        // WebFalcor: KHR_materials_clearcoat layer (coat normal from its own map, else the geometric shading frame).
        float coatWeight, coatRoughness;
        bool coatHasNormal;
        float3 coatEncodedNormal;
        const bool hasCoat = ms.getClearcoatExtension(data, s, sd.uv, sd.uv1, lod, coatWeight, coatRoughness, coatHasNormal, coatEncodedNormal);
        float3 sheenColor;
        float sheenRoughness;
        const bool hasSheen = ms.getSheenExtension(data, s, sd.uv, sd.uv1, lod, sheenColor, sheenRoughness);
        float anisotropyStrength = 0.f;
        float2 anisotropyDirection = float2(1.f, 0.f);
#ifdef SCENE_HAS_ANISOTROPY
        const bool hasAnisotropy = ms.getAnisotropyExtension(data, s, sd.uv, sd.uv1, lod, anisotropyStrength, anisotropyDirection);
#else
        const bool hasAnisotropy = false;
#endif
        if (!hasAnisotropy) { anisotropyStrength = 0.f; anisotropyDirection = float2(1.f, 0.f); }
        if (!hasCoat) { coatWeight = 0.f; coatRoughness = 0.f; coatHasNormal = false; }
        if (!hasSheen) { sheenColor = float3(0.f); sheenRoughness = 0.f; }
        // A447: Cycles' diffuse closure uses the authored normal. Falcor's view-facing correction
        // is unnecessary here because this material has no reflective or transmissive glossy lobe.
        const bool authoredDiffuseOnly = transmissionSpecular.w == 0.f && d.metallic == 0.f
            && d.specularTransmission == 0.f && d.diffuseTransmission == 0.f
            && coatWeight == 0.f && !any(sheenColor > 0.f) && data.getNormalMapType() == NormalMapType::None;
        if (isAdjustShadingNormalEnabled(hints) && !authoredDiffuseOnly)
        {
            adjustShadingNormal(sd, sf);
        }
        float iridescenceFactor = 0.f;
        float iridescenceIor = 1.3f;
        float iridescenceThickness = 0.f;
#ifdef SCENE_HAS_IRIDESCENCE
        if (!ms.getIridescenceExtension(data, s, sd.uv, sd.uv1, lod, iridescenceFactor, iridescenceIor, iridescenceThickness))
        {
            iridescenceFactor = 0.f;
            iridescenceIor = 1.3f;
            iridescenceThickness = 0.f;
        }
#endif
        float dispersion = 0.f;
#ifdef SCENE_HAS_DISPERSION
        dispersion = ms.getDispersionExtension(data);
#endif
        ShadingFrame coatFrame = coatHasNormal ? computeShadingFrameFromNormalMap(sd, NormalMapType::RGB, coatEncodedNormal) : sd.frame;
        flipStandardShadingNormal(sd, coatFrame);
        coatFrame.N = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, coatFrame.N);
        const StandardEnergyTerms energy = evalEnergyTerms(ms, sd, sf, coatFrame, lobeMetallic, lobeBase, lobeDielectricF0, d.roughness, coatWeight, coatRoughness, sheenColor, sheenRoughness, iridescenceFactor, iridescenceIor, iridescenceThickness);
        return StandardMaterialInstance(sf, d, emission, coatWeight, coatRoughness, coatFrame, sheenColor, sheenRoughness, anisotropyStrength, anisotropyDirection, energy, iridescenceFactor, iridescenceIor, iridescenceThickness, dispersion, transmissionSpecular);
    }

    /** WebFalcor (A211): the unified BSDF's energy terms at the view direction, from MaterialSystem's BSDF energy
        tables (BsdfEnergyLut.slangh; the same lookups DeferredLighting's LambertGGX model makes). */
    StandardEnergyTerms evalEnergyTerms(const MaterialSystem ms, const ShadingData sd, const ShadingFrame sf, const ShadingFrame coatFrame, const float metallic, const float3 baseColor, const float3 dielectricF0, const float roughness, const float coatWeight, const float coatRoughness, const float3 sheenColor, const float sheenRoughness, const float iridescenceFactor = 0.f, const float iridescenceIor = 1.3f, const float iridescenceThickness = 0.f)
    {
        StandardEnergyTerms e = StandardEnergyTerms();
        // Roughness as the BSDF uses it: alpha below kDeltaGGXAlpha is a delta lobe (BSDFProperties.roughness 0).
        const float r = roughness * roughness < kDeltaGGXAlpha ? 0.f : roughness;
        const float3 specN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, sf.N);
        const PrincipledEnergy baseSpec = evalPrincipledEnergy(ms, metallic, baseColor, dielectricF0, r, dot(specN, sd.V));
        const PrincipledEnergy baseDiff = evalPrincipledEnergy(ms, metallic, baseColor, dielectricF0, r, dot(sf.N, sd.V));
        e.specularMetallic = metallic;
        e.specularDielectricF0 = dielectricF0;
        e.specularMultiscatter = baseSpec.multiscatter;
        e.specularAlbedo = baseSpec.specularAlbedo;
        e.diffuseLayerWeight = baseDiff.diffuseWeight;
#ifdef SCENE_HAS_IRIDESCENCE
        if (iridescenceFactor > 0.f)
        {
            const float outsideIor = lerp(1.f, 1.5f, coatWeight);
            const float NoVSpec = saturate(dot(specN, sd.V));
            const float NoVDiff = saturate(dot(sf.N, sd.V));
            const float m = saturate(metallic);
            const float3 iridD = evalIridescenceFresnel(outsideIor, iridescenceIor, NoVSpec, iridescenceThickness, dielectricF0);
            const float3 iridM = evalIridescenceFresnel(outsideIor, iridescenceIor, NoVSpec, iridescenceThickness, baseColor);
            const float3 iridSpec = m * iridM + (1.f - m) * iridD;
            e.specularAlbedo = lerp(baseSpec.specularAlbedo, iridSpec, iridescenceFactor);
            const float3 iridDDiff = evalIridescenceFresnel(outsideIor, iridescenceIor, NoVDiff, iridescenceThickness, dielectricF0);
            const float iridMaxF = max(iridDDiff.r, max(iridDDiff.g, iridDDiff.b));
            e.diffuseLayerWeight = lerp(baseDiff.diffuseWeight, 1.f - iridMaxF, iridescenceFactor);
        }
#endif
        if (coatWeight > 0.f)
        {
            const float coatNoV = dot(coatFrame.N, sd.V);
            e.coatAlbedo = principledCoatFresnel(coatNoV);
        }
        if (any(sheenColor > 0.f))
        {
            const PrincipledSheen sheen = evalPrincipledSheen(ms, sf.N, sd.V, sheenRoughness);
            e.sheenLtcA = sheen.a;
            e.sheenLtcB = sheen.b;
            e.sheenAlbedo = sheen.albedo;
        }
        return e;
    }

    /** A211 phase 4: central finite differences of the energy terms' multiscatter and diffuse layer weight with respect to
        roughness [0], metallic [1], base colour [2..4] and IoR [5] (the dielectric F0 follows the IoR, as in the
        differentiable setup), and of the dielectric F0's largest channel with respect to the IoR. */
    void energyJacobian(const MaterialSystem ms, const ShadingData sd, const ShadingFrame sf, const float metallic, const float3 baseColor, const float roughness, const float IoR, const bool hasSpecExt, const float specFactor, const float3 specColor, out float3 dMs[6], out float dDw[6], out float dF0[1])
    {
        [ForceUnroll]
        for (uint k = 0; k < 6; k++) { dMs[k] = float3(0.f); dDw[k] = 0.f; }
        dF0[0] = 0.f;
        const float h = 1e-2f;
        for (uint k = 0; k < 6; k++)
        {
            float m0 = metallic, m1 = metallic, r0 = roughness, r1 = roughness, i0 = IoR, i1 = IoR;
            float3 b0 = baseColor, b1 = baseColor;
            if (k == 0) { r0 = max(roughness - h, 0.f); r1 = min(roughness + h, 1.f); }
            else if (k == 1) { m0 = max(metallic - h, 0.f); m1 = min(metallic + h, 1.f); }
            else if (k < 5) { b0[k - 2] -= h; b1[k - 2] += h; }
            else { i0 = IoR * (1.f - h); i1 = IoR * (1.f + h); }
            const float3 f0a = dielectricF0Of(i0, hasSpecExt, specFactor, specColor);
            const float3 f0b = dielectricF0Of(i1, hasSpecExt, specFactor, specColor);
            const StandardEnergyTerms ea = evalEnergyTerms(ms, sd, sf, sf, m0, b0, f0a, r0, 0.f, 0.f, float3(0.f), 0.f);
            const StandardEnergyTerms eb = evalEnergyTerms(ms, sd, sf, sf, m1, b1, f0b, r1, 0.f, 0.f, float3(0.f), 0.f);
            const float span = k == 0 ? r1 - r0 : (k == 1 ? m1 - m0 : (k < 5 ? 2.f * h : i1 - i0));
            if (span > 0.f)
            {
                dMs[k] = (eb.specularMultiscatter - ea.specularMultiscatter) / span;
                dDw[k] = (eb.diffuseLayerWeight - ea.diffuseLayerWeight) / span;
                if (k == 5) dF0[0] = (max(f0b.r, max(f0b.g, f0b.b)) - max(f0a.r, max(f0a.g, f0a.b))) / span;
            }
        }
    }

    /// Dielectric F0 from the IoR (Disney BSDF), scaled by the KHR_materials_specular extension if present.
    float3 dielectricF0Of(const float IoR, const bool hasSpecExt, const float specFactor, const float3 specColor)
    {
        const float f = (IoR - 1.f) / (IoR + 1.f);
        const float3 F0 = float3(f * f);
        return hasSpecExt ? saturate(F0 * specFactor * specColor) : F0;
    }

    [Differentiable]
    StandardMaterialInstance setupDiffMaterialInstance(out DiffMaterialData diffData, const MaterialSystem ms, const ShadingData sd, const ITextureSampler lod, const uint hints)
    {
        SamplerState s = ms.getTextureSampler(header.getDefaultTextureSamplerID());

        StandardSurfaceData d; // WebFalcor: '= {}' rejected by newer Slang

        uint hashIndex = hashFunction(sd.threadID, gSceneGradients.getHashSize(GradientType::Material));
        GradientIOWrapper gradIO = GradientIOWrapper(GradientType::Material, sd.materialGradOffset, hashIndex);

        float16_t _IoR = no_diff header.getIoR();
        float IoR = gradIO.getFloat(float(_IoR), StandardMaterialParamLayout.ior);
        d.eta = sd.frontFacing ? (sd.IoR / IoR) : (IoR / sd.IoR);
        d.diffuseTransmission = gradIO.getFloat(data.diffuseTransmission, StandardMaterialParamLayout.diffuseTransmission);
        float _specularTransmission = no_diff ms.getSpecularTransmission(data, s, sd.uv, sd.uv1, lod);
        d.specularTransmission = gradIO.getFloat(_specularTransmission, StandardMaterialParamLayout.specularTransmission);
        float dtFactor;
        float3 dtColor;
        const bool hasDiffuseTransmissionExtension = no_diff ms.getDiffuseTransmissionExtension(data, s, sd.uv, sd.uv1, lod, dtFactor, dtColor);
        if (hasDiffuseTransmissionExtension) d.diffuseTransmission = gradIO.getFloat(dtFactor, StandardMaterialParamLayout.diffuseTransmission);

        // Calculate the specular reflectance for dielectrics from the IoR, as in the Disney BSDF [Burley 2015].
        // UE4 uses 0.08 multiplied by a default specular value of 0.5, hence F0=0.04 as default. The default IoR=1.5 gives the same result.
        float f = (IoR - 1.f) / (IoR + 1.f);
        float F0 = f * f;

        // Sample base color.
        const float4 _baseColor = no_diff ms.sampleTextureSlot(data, 0 /* TextureSlot.BaseColor */, data.texBaseColor, s, sd.uv, sd.uv1, data.usesBaseColorFactor() ? float4(1.f) : float4(data.baseColor), lod);
        const float3 _tintedBase = data.usesBaseColorFactor() ? _baseColor.rgb * data.baseColor.rgb : _baseColor.rgb;
        float3 baseColor = gradIO.getFloat(_tintedBase, StandardMaterialParamLayout.baseColor);

        // Sample the specular texture.
        // Depending on the shading model this encodes the material parameters differently.
        const float4 _spec = no_diff ms.sampleStandardSpecular(data, s, sd.uv, sd.uv1, lod);
        // A211: the Principled lobes for the energy terms (as in setupMaterialInstance; not differentiated).
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f);
        float3 lobeDielectricF0 = float3(0.f);
        // A211 phase 4: the differentiable parameters the table energy terms depend on (MetalRough only; see the
        // linearisation below), and the KHR_materials_specular scale of the dielectric F0.
        bool linearizeEnergy = false;
        float adRoughness = 0.f;
        float adMetallic = 0.f;
        float3 adBase = float3(0.f);
        float specExtFactor = 1.f;
        float3 specExtColor = float3(1.f);
        bool hasSpecExt = false;

#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
        if (data.getShadingModel() == ShadingModel::MetalRough)
#endif
        {
            // G - Roughness; B - Metallic
            float roughness = gradIO.getFloat(_spec.g, StandardMaterialParamLayout.roughness);
            float metallic = gradIO.getFloat(_spec.b, StandardMaterialParamLayout.metallic);
            linearizeEnergy = true;
            adRoughness = roughness;
            adMetallic = metallic;
            adBase = baseColor;
            d.diffuse = lerp(baseColor, float3(0), metallic);
            // A186: match primal setupMaterialInstance — glTF/Principled transmission applies only to the dielectric share.
            d.specularTransmission *= (1.f - metallic);
            if (hasDiffuseTransmissionExtension) d.diffuseTransmission *= (1.f - metallic);
            // KHR_materials_specular scales the IoR-derived F0 (Cycles: saturate(F0 * weight * colour)); without it F0
            // (and its IoR gradient) is unchanged.
            float3 dielectric = float3(F0);
            float specularFactor;
            float3 specularColor;
            if (no_diff ms.getSpecularExtension(data, s, sd.uv, sd.uv1, lod, specularFactor, specularColor))
            {
                dielectric = saturate(dielectric * specularFactor * specularColor);
                hasSpecExt = true;
                specExtFactor = specularFactor;
                specExtColor = specularColor;
            }
            d.specular = lerp(dielectric, baseColor, metallic);
            d.roughness = roughness;
            d.metallic = metallic;
            lobeMetallic = detach(metallic);
            lobeBase = detach(baseColor);
            lobeDielectricF0 = detach(dielectric);
        }
#if MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS
        else // ShadingModel::SpecGloss
        {
            d.diffuse = baseColor * (no_diff data.getSpecGlossDiffuseScale(_spec.rgb));
            d.specular = _spec.rgb;
            d.roughness = 1 - _spec.a;
            d.metallic = getMetallic(d.diffuse, d.specular);
            lobeDielectricF0 = saturate(_spec.rgb);
        }
#endif

        // TODO: Handle texture gradients.
        if (d.diffuseTransmission > 0.f || d.specularTransmission > 0.f)
        {
            float3 _transmission = (hasDiffuseTransmissionExtension && d.specularTransmission <= 0.f) ? dtColor : no_diff ms.getTransmissionColor(data, s, sd.uv, sd.uv1, lod);
            d.transmission = gradIO.getFloat(_transmission, StandardMaterialParamLayout.transmissionColor);
        }

#if defined(SCENE_DIFFUSE_ALBEDO_MULTIPLIER)
        // DEMO21
        if (SCENE_DIFFUSE_ALBEDO_MULTIPLIER != 1.f)
        {
            d.diffuse = saturate(d.diffuse * SCENE_DIFFUSE_ALBEDO_MULTIPLIER);
        }
#endif

        // Compute final shading frame.
        ShadingFrame sf = sd.frame;
        if (isNormalMappingEnabled(hints))
        {
            const float4 _encodedNormal = no_diff ms.sampleTextureSlot(data, 2 /* TextureSlot.Normal */, data.texNormalMap, s, sd.uv, sd.uv1, float4(0.f), lod);
            float3 encodedNormal = _encodedNormal.rgb;
            const float normalScale = no_diff ms.getNormalScale(data);
            if (data.getNormalMapType() != NormalMapType::None && normalScale != 1.f)
            {
                float3 n = encodedNormal * 2.f - 1.f;
                n.xy *= normalScale;
                const float len2 = dot(n, n);
                n = len2 > 0.f ? n * rsqrt(len2) : float3(0.f, 0.f, 1.f);
                encodedNormal = n * 0.5f + 0.5f;
            }
            // TODO: Allow differentiation here.
            // We don't support it because differentiating normal maps is harder due to additional discontinuities.
            sf = no_diff computeShadingFrameFromNormalMap(sd, data.getNormalMapType(), encodedNormal);
        }
        flipStandardShadingNormal(sd, sf);
        // This path does not evaluate clearcoat or sheen layers.
        const bool authoredDiffuseOnly = specExtFactor == 0.f && lobeMetallic == 0.f
            && detach(d.specularTransmission) == 0.f && detach(d.diffuseTransmission) == 0.f
            && data.getNormalMapType() == NormalMapType::None;
        if (isAdjustShadingNormalEnabled(hints) && !authoredDiffuseOnly)
        {
            no_diff adjustShadingNormal(sd, sf);
        }

        // Sample the emissive texture.
        // The standard material supports uniform emission over the hemisphere.
        // Note that the material is only emissive on the front-facing side; see emitsTowardViewer().
        float3 emission = {};
        if (emitsTowardViewer(sd))
        {
            const float4 _emission = no_diff ms.sampleTextureSlot(data, 3 /* TextureSlot.Emissive */, data.texEmissive, s, sd.uv, sd.uv1, data.usesEmissiveFactor() ? float4(1.f) : float4(data.emissive, 1.f), lod);
            const float3 _tintedEmission = data.usesEmissiveFactor() ? _emission.rgb * data.emissive : _emission.rgb;
            emission = gradIO.getFloat(_tintedEmission, StandardMaterialParamLayout.emissiveColor);
            emission *= gradIO.getFloat(data.emissiveFactor, StandardMaterialParamLayout.emissiveFactor);
        }

        // A211: the same unified BSDF as the primal path, without the KHR coat/sheen/anisotropy extensions
        // (the differentiable path never read them).
        const StandardEnergyTerms energy = no_diff evalEnergyTerms(ms, sd, sf, sf, lobeMetallic, lobeBase, lobeDielectricF0, detach(d.roughness), 0.f, 0.f, float3(0.f), 0.f);

        // A211 phase 4: the energy terms the BSDF multiplies the base lobes with (multiscatter, diffuse layer weight,
        // metallic mix, dielectric F0) come from the BSDF tables, which Slang cannot differentiate. They are passed to
        // evalAD through diffData as first-order expansions about the primal point: value = the table value (so evalAD
        // equals eval exactly), derivative = central finite differences of the table lookups with respect to
        // roughness, metallic, base colour and IoR.
        float3 multiscatterAD = energy.specularMultiscatter;
        float diffuseWeightAD = energy.diffuseLayerWeight;
        float metallicAD = energy.specularMetallic;
        float dielectricF0AD = max(energy.specularDielectricF0.r, max(energy.specularDielectricF0.g, energy.specularDielectricF0.b));
        if (linearizeEnergy)
        {
            const float rP = detach(adRoughness);
            const float mP = detach(adMetallic);
            const float3 bP = detach(adBase);
            const float iorP = detach(IoR);
            const float dRough = adRoughness - rP;
            const float dMetal = adMetallic - mP;
            const float3 dBase = adBase - bP;
            const float dIoR = IoR - iorP;
            float3 dMs[6];
            float dDw[6];
            float dF0[1];
            no_diff energyJacobian(ms, sd, sf, mP, bP, rP, iorP, hasSpecExt, specExtFactor, specExtColor, dMs, dDw, dF0);
            multiscatterAD += dMs[0] * dRough + dMs[1] * dMetal + dMs[2] * dBase.x + dMs[3] * dBase.y + dMs[4] * dBase.z + dMs[5] * dIoR;
            diffuseWeightAD += dDw[0] * dRough + dDw[1] * dMetal + dDw[2] * dBase.x + dDw[3] * dBase.y + dDw[4] * dBase.z + dDw[5] * dIoR;
            metallicAD = adMetallic;
            dielectricF0AD += dF0[0] * dIoR;
        }
        d.scatterXAndAnisotropy = 0;
        d.scatterYZ = 0;
        d.hasEntryPointVolumeProperties = false;
        // Texture/factor inputs are constants for the differentiable BSDF data.
        StandardMaterialInstance mi = StandardMaterialInstance(sf, d, emission, 0.f, 0.f, sf, float3(0.f),
            0.f, 0.f, float2(1.f, 0.f), energy, 0.f, 1.3f, 0.f, 0.f, float4(specExtColor, specExtFactor));
        diffData.sf = sf;

        // The data layout below follows the `StandardBSDFData` struct, which is different from the layout of `StandardMaterial`.
        uint offset = 0;
        // 0--3: diffuse albedo
        diffData.write(d.diffuse, offset);
        // 3--6: specular albedo
        diffData.write(d.specular, offset);
        // 6--9: roughness, metallic, eta
        diffData.write(d.roughness, offset);
        diffData.write(d.metallic, offset);
        diffData.write(d.eta, offset);
        // 9--12: transmission
        diffData.write(d.transmission, offset);
        // 12: diffuse transmission
        diffData.write(d.diffuseTransmission, offset);
        // 13: specular transmission
        diffData.write(d.specularTransmission, offset);
        // 14--17: multiscatter, 17: diffuse layer weight, 18: metallic mix, 19: dielectric F0 (the differentiable energy
        // terms of the unified BSDF; emission has no gradient path in evalAD, so it needs no slots here).
        diffData.write(multiscatterAD, offset);
        diffData.write(diffuseWeightAD, offset);
        diffData.write(metallicAD, offset);
        diffData.write(dielectricF0AD, offset);

        return mi;
    }
};
