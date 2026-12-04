/**
 * WebFalcor override of Rendering/Materials/StandardMaterialInstance.slang. Diff vs upstream (glTF importer A5):
 *  - specularScale: scale of the specular reflection lobes for KHR_materials_specular. As in Blender/Cycles the weight
 *    w rescales F0 (StandardMaterial) and keeps F90 = 1, so s = 1 for w > 0; w = 0 removes the dielectric lobe
 *    (s = metallic, exact for metallic 0 or 1).
 *  - a KHR_materials_clearcoat layer: a GGX coat with F0 0.04 and its own roughness and normal over the base, which it
 *    attenuates by 1 - c Fc(n_coat . v) (the Khronos Sample Renderer's layering).
 *  - a KHR_materials_sheen lobe (three.js: Charlie distribution, Neubelt visibility, base scaled by
 *    1 - 0.157 max(sheenColor)) between the coat and the base.
 * Without any of them (scale 1, no coat, no sheen) every method runs the upstream code unchanged.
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
#include "Utils/Math/MathConstants.slangh"

__exported import Rendering.Materials.IMaterialInstance;
__exported import Rendering.Materials.BSDFs.StandardBSDF;
__exported import DiffRendering.SceneGradients;
__exported import DiffRendering.GradientIOWrapper;
import Utils.Math.MathHelpers;
import Scene.Material.MaterialData;
import Rendering.Materials.IsotropicGGX;
import Rendering.Materials.AnisotropicGGX;
import Utils.Color.ColorHelpers;
import Rendering.Materials.Fresnel;
import Rendering.Volumes.PhaseFunction;
import Scene.Material.VolumeProperties;

/** Implementation of Falcor's standard surface BSDF.

    The BSDF has the following lobes:
    - Delta reflection (ideal specular reflection).
    - Specular reflection using a GGX microfacet model.
    - Diffuse reflection using Disney's diffuse BRDF.
    - Delta transmission (ideal specular transmission).
    - Specular transmission using a GGX microfacet model.
    - Diffuse transmission.

    The BSDF is a linear combination of the above lobes.
*/
struct StandardMaterialInstance : MaterialInstanceBase, IMaterialInstance
{
    ShadingFrame sf;            ///< Shading frame in world space.
    StandardBSDFData data;      ///< BSDF parameters.
    float3 emission;            ///< Radiance emitted in the incident direction (wi).
    float specularScale;        ///< WebFalcor: scale of the specular reflection lobes (KHR_materials_specular weight).
    float coatWeight;           ///< WebFalcor: clearcoat factor; 0 = no coat.
    float coatAlpha;            ///< WebFalcor: clearcoat GGX alpha (roughness^2, clamped to kMinGGXAlpha).
    ShadingFrame coatFrame;     ///< WebFalcor: clearcoat shading frame in world space.
    float3 sheenColor;          ///< WebFalcor: KHR_materials_sheen colour; 0 = no sheen.
    float sheenRoughness;       ///< WebFalcor: sheen roughness.
    float anisotropyStrength;   ///< WebFalcor: KHR_materials_anisotropy strength; 0 = isotropic.
    float2 anisotropyDirection; ///< WebFalcor: anisotropy direction in the base tangent plane.

    __init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission)
    {
        this.sf = sf;
        this.data = data;
        this.emission = emission;
        this.specularScale = 1.f;
        this.coatWeight = 0.f;
        this.coatAlpha = 1.f;
        this.coatFrame = sf;
        this.sheenColor = float3(0.f);
        this.sheenRoughness = 0.f;
        this.anisotropyStrength = 0.f;
        this.anisotropyDirection = float2(1.f, 0.f);
    }

    /// WebFalcor: with the KHR_materials_specular weight, a KHR_materials_clearcoat layer, KHR_materials_sheen and KHR_materials_anisotropy.
    __init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission, const float specularScale, const float coatWeight, const float coatRoughness, const ShadingFrame coatFrame, const float3 sheenColor, const float sheenRoughness, const float anisotropyStrength, const float2 anisotropyDirection)
    {
        this.sf = sf;
        this.data = data;
        this.emission = emission;
        this.specularScale = specularScale;
        this.coatWeight = coatWeight;
        this.coatAlpha = max(coatRoughness * coatRoughness, kMinGGXAlpha);
        this.coatFrame = coatFrame;
        this.sheenColor = sheenColor;
        this.sheenRoughness = sheenRoughness;
        this.anisotropyStrength = anisotropyStrength;
        this.anisotropyDirection = anisotropyDirection;
    }

    // ---- KHR_materials_anisotropy: the specular reflection lobe becomes an anisotropic GGX lobe ----

#ifdef SCENE_HAS_ANISOTROPY
    bool hasAnisotropy() { return anisotropyStrength > 0.f; }
#else
    bool hasAnisotropy() { return false; }
#endif

    /// GGX alphas along the anisotropy direction and across it: Blender Cycles Principled mapping
    /// ax = r^2 / sqrt(1 - 0.9 a), ay = r^2 * sqrt(1 - 0.9 a).
    float2 anisotropicAlpha()
    {
        const float r2 = data.roughness * data.roughness;
        const float aspect = sqrt(1.f - 0.9f * anisotropyStrength);
        return max(float2(r2 / aspect, r2 * aspect), float2(kMinGGXAlpha));
    }

    /// A base-frame vector in the anisotropy frame (x along the direction, y across it, z the normal).
    float3 toAnisotropyFrame(const float3 v)
    {
        const float2 t = anisotropyDirection;
        return float3(t.x * v.x + t.y * v.y, -t.y * v.x + t.x * v.y, v.z);
    }

    float3 fromAnisotropyFrame(const float3 v)
    {
        const float2 t = anisotropyDirection;
        return float3(t.x * v.x - t.y * v.y, t.y * v.x + t.x * v.y, v.z);
    }

    /// Anisotropic GGX reflection f * cos in the base frame (Schlick F0 = specular, F90 = 1; the lobe weight follows
    /// StandardBSDF's 1 - specularTransmission).
    float3 evalAnisotropicLobe(const float3 wi, const float3 wo)
    {
        if (min(wi.z, wo.z) < kMinCosTheta) return float3(0.f);
        const float3 h = normalize(wi + wo);
        const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
        const float D = ndf.evalNDF(toAnisotropyFrame(h));
        const float G = ndf.G2(toAnisotropyFrame(wo), toAnisotropyFrame(wi));
        const float3 F = evalFresnelSchlick(data.specular, float3(1.f), saturate(dot(wi, h)));
        return (1.f - data.specularTransmission) * F * (D * G / (4.f * wi.z));
    }

    float evalAnisotropicPdf(const float3 wi, const float3 wo)
    {
        if (min(wi.z, wo.z) < kMinCosTheta) return 0.f;
        const float3 h = normalize(wi + wo);
        const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
        return ndf.evalPDF(toAnisotropyFrame(wi), toAnisotropyFrame(h)) / (4.f * dot(wi, h));
    }

    /// Probability of sampling the anisotropic lobe rather than the other base lobes (by their albedo weights).
    float anisotropicSelection()
    {
        const float specularWeight = luminance(data.specular) * (1.f - data.specularTransmission);
        const float otherWeight = luminance(data.diffuse) * (1.f - data.specularTransmission) + data.specularTransmission;
        return specularWeight + otherWeight > 0.f ? clamp(specularWeight / (specularWeight + otherWeight), 0.1f, 1.f) : 1.f;
    }

    /// The base material's header with its specular reflection lobes switched off (they become the anisotropic lobe).
    MaterialHeader withoutSpecularReflection(const ShadingData sd)
    {
        MaterialHeader header = sd.mtl;
        header.setActiveLobes(sd.mtl.getActiveLobes() & ~kSpecularReflectionLobes);
        return header;
    }

    /// Pdf of the base sampling (full BSDF; with anisotropy the other lobes and the anisotropic lobe).
    float basePdf(const ShadingData sd, const float3 wiLocal, const float3 woLocal)
    {
        if (!hasAnisotropy())
        {
            StandardBSDF bsdf = StandardBSDF(wiLocal, sd.mtl, data);
            return bsdf.evalPdf(wiLocal, woLocal, BSDFContext());
        }
        const float selection = anisotropicSelection();
        StandardBSDF others = StandardBSDF(wiLocal, withoutSpecularReflection(sd), data);
        return (1.f - selection) * others.evalPdf(wiLocal, woLocal, BSDFContext()) + selection * evalAnisotropicPdf(wiLocal, woLocal);
    }

    /** Sample the existing smooth dielectric-transmission branch as a parallel-sided sheet. */
    bool sampleStandardBase<S : ISampleGenerator>(const ShadingData sd, const StandardBSDF bsdf, const float3 wi,
        out float3 wo, out float pdf, out float3 weight, out uint lobeType, inout S sg)
    {
        if (sd.mtl.isThinSurface() && data.roughness * data.roughness < kMinGGXAlpha && bsdf.pSpecularTransmission > 0.f)
        {
            // StandardBSDF samples the dielectric-transmission branch last. Peek at that same lobe draw
            // so its other branches retain their sampling probabilities, weights, and random dimensions.
            S dielectricGenerator = sg;
            const float otherProbability = bsdf.pDiffuseReflection + bsdf.pDiffuseTransmission + bsdf.pSpecularReflection;
            if (sampleNext1D(dielectricGenerator) >= otherProbability)
            {
                sg = dielectricGenerator;
                wo = float3(0.f);
                pdf = 0.f;
                weight = float3(0.f);
                lobeType = (uint)LobeType::DeltaReflection;
                if (wi.z < kMinCosTheta) return false;

                const uint activeLobes = bsdf.specularTransmission.activeLobes;
                const bool canReflect = (activeLobes & (uint)LobeType::DeltaReflection) != 0;
                const bool canTransmit = (activeLobes & (uint)LobeType::DeltaTransmission) != 0;
                if (!canReflect && !canTransmit) return false;

                // Both sides enter the sheet from the surrounding medium. Summing internal reflections
                // gives R_sheet = 2 R_interface / (1 + R_interface), with the TIR limit equal to one.
                const float eta = sd.frontFacing ? data.eta : 1.f / data.eta;
                const float fresnel = evalFresnelDielectric(eta, saturate(wi.z));
                const float reflection = 2.f * fresnel / (1.f + fresnel);
                const float transmission = 1.f - reflection;
                const bool reflectSample = canReflect && (!canTransmit || sampleNext1D(sg) < reflection);
                const float eventWeight = reflectSample ? reflection : transmission;
                if (eventWeight <= 0.f) return false;

                wo = reflectSample ? float3(-wi.x, -wi.y, wi.z) : -wi;
                lobeType = reflectSample ? (uint)LobeType::DeltaReflection : (uint)LobeType::DeltaTransmission;
                weight = reflectSample ? float3(1.f) : bsdf.specularTransmission.transmissionAlbedo;
                if (!(canReflect && canTransmit)) weight *= eventWeight;
                weight *= bsdf.specTrans / bsdf.pSpecularTransmission;
                return true;
            }
        }
        return bsdf.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext());
    }

    /// Samples the base (specular lobes scaled by specularScale); without anisotropy exactly the upstream sampling.
    bool sampleBase<S : ISampleGenerator>(const ShadingData sd, const float3 wiLocal, out float3 woLocal, out float pdf, out float3 weight, out uint lobeType, inout S sg)
    {
        woLocal = {};
        if (!hasAnisotropy())
        {
            StandardBSDF bsdf = StandardBSDF(wiLocal, sd.mtl, data);
            if (!sampleStandardBase(sd, bsdf, wiLocal, woLocal, pdf, weight, lobeType, sg)) return false;
            if ((lobeType & kSpecularReflectionLobes) != 0) weight *= specularScale;
            return true;
        }
        const float selection = anisotropicSelection();
        if (sampleNext1D(sg) < selection)
        {
            const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
            const float3 h = fromAnisotropyFrame(ndf.sample(toAnisotropyFrame(wiLocal), sg));
            woLocal = reflect(-wiLocal, h);
            if (woLocal.z < kMinCosTheta) return false;
            lobeType = (uint)LobeType::SpecularReflection;
        }
        else
        {
            StandardBSDF others = StandardBSDF(wiLocal, withoutSpecularReflection(sd), data);
            if (!sampleStandardBase(sd, others, wiLocal, woLocal, pdf, weight, lobeType, sg)) return false;
            if ((lobeType & (uint)LobeType::Delta) != 0)
            {
                weight /= 1.f - selection;
                pdf *= 1.f - selection;
                return true;
            }
        }
        pdf = basePdf(sd, wiLocal, woLocal);
        if (!(pdf > 0.f)) return false;
        weight = evalBase(sd, wiLocal, woLocal, sg) / pdf;
        return true;
    }

    // ---- KHR_materials_sheen (three.js model: Charlie distribution, Neubelt visibility, constant albedo scaling) ----

    bool hasSheen() { return any(sheenColor > 0.f); }

    /// Base (and everything under the sheen) scales by 1 - 0.157 max(sheenColor), three.js's energy compensation.
    float sheenScaling() { return 1.f - 0.157f * max(sheenColor.r, max(sheenColor.g, sheenColor.b)); }

    /// Sheen lobe f * cos in the base frame.
    float3 evalSheenLobe(const float3 wi, const float3 wo)
    {
        if (min(wi.z, wo.z) < kMinCosTheta) return float3(0.f);
        const float3 h = normalize(wi + wo);
        const float alpha = max(sheenRoughness * sheenRoughness, 1e-4f);
        const float invAlpha = 1.f / alpha;
        const float sin2h = max(1.f - h.z * h.z, 0.0078125f);
        const float D = (2.f + invAlpha) * pow(sin2h, invAlpha * 0.5f) * (0.5f * M_1_PI);
        const float V = saturate(1.f / (4.f * (wo.z + wi.z - wo.z * wi.z)));
        return sheenColor * (D * V * wo.z);
    }

    /// Probability of sampling the sheen lobe (cosine-weighted) among what the coat leaves.
    float sheenSelection() { return hasSheen() ? saturate(0.5f * max(sheenColor.r, max(sheenColor.g, sheenColor.b))) : 0.f; }

    /// three.js IBLSheenBRDF: analytic fit of the sheen's directional albedo for env lighting (times 1/pi).
    float sheenEnvironmentDG(const float NoV)
    {
        const float r = sheenRoughness, r2 = r * r;
        const float a = r < 0.25f ? -339.2f * r2 + 161.4f * r - 25.9f : -8.48f * r2 + 14.3f * r - 9.95f;
        const float b = r < 0.25f ? 44.0f * r2 - 23.7f * r + 3.26f : 1.97f * r2 - 3.27f * r + 0.72f;
        const float DG = exp(a * NoV + b) + (r < 0.25f ? 0.f : 0.1f * (r - 0.25f));
        return saturate(DG * M_1_PI);
    }
    static const uint kSpecularReflectionLobes = (uint)LobeType::SpecularReflection | (uint)LobeType::DeltaReflection;

    /// Coat Fresnel at the view direction, F0 0.04 (ior 1.5).
    float coatFresnel(const ShadingData sd)
    {
        return evalFresnelSchlick(0.04f, 1.f, saturate(dot(coatFrame.N, sd.V)));
    }

    /// Coat GGX reflection f * cos in the coat frame.
    float evalCoatLobe(const float3 wiC, const float3 woC)
    {
        if (min(wiC.z, woC.z) < kMinCosTheta) return 0.f;
        const float3 h = normalize(wiC + woC);
        const float D = evalNdfGGX(coatAlpha, h.z);
        const float G = evalMaskingSmithGGXCorrelated(coatAlpha, wiC.z, woC.z);
        const float F = evalFresnelSchlick(0.04f, 1.f, saturate(dot(wiC, h)));
        return D * G * F / (4.f * wiC.z);
    }

    float evalCoatPdf(const float3 wiC, const float3 woC)
    {
        if (min(wiC.z, woC.z) < kMinCosTheta) return 0.f;
        const float3 h = normalize(wiC + woC);
        return evalPdfGGX_VNDF(coatAlpha, wiC, h) / (4.f * dot(wiC, h));
    }

    /// Base BSDF with the specular reflection lobes scaled by specularScale (f * cos, local base frame).
    float3 evalBase<S : ISampleGenerator>(const ShadingData sd, const float3 wiLocal, const float3 woLocal, inout S sg)
    {
        if (hasAnisotropy())
        {
            StandardBSDF others = StandardBSDF(wiLocal, withoutSpecularReflection(sd), data);
            return others.eval(wiLocal, woLocal, sg, BSDFContext()) + specularScale * evalAnisotropicLobe(wiLocal, woLocal);
        }
        StandardBSDF bsdf = StandardBSDF(wiLocal, sd.mtl, data);
        float3 f = bsdf.eval(wiLocal, woLocal, sg, BSDFContext());
        if (specularScale != 1.f)
        {
            MaterialHeader specularOnly = sd.mtl;
            specularOnly.setActiveLobes(sd.mtl.getActiveLobes() & kSpecularReflectionLobes);
            StandardBSDF specular = StandardBSDF(wiLocal, specularOnly, data);
            f -= (1.f - specularScale) * specular.eval(wiLocal, woLocal, sg, BSDFContext());
        }
        return f;
    }

    float3 eval<S : ISampleGenerator>(const ShadingData sd, const float3 wo, inout S sg)
    {
        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = sf.toLocal(wo);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, wo)) return float3(0.f);

        float3 f = evalBase(sd, wiLocal, woLocal, sg);
        if (hasSheen()) f = f * sheenScaling() + evalSheenLobe(wiLocal, woLocal);
        if (coatWeight > 0.f)
        {
            const float3 wiC = coatFrame.toLocal(sd.V);
            const float3 woC = coatFrame.toLocal(wo);
            f = f * (1.f - coatWeight * coatFresnel(sd)) + coatWeight * evalCoatLobe(wiC, woC);
        }
        return f;
    }

    [Differentiable]
    float3 evalAD<S : ISampleGenerator>(const DiffMaterialData diffData, const ShadingData sd, const float3 wo, inout S sg)
    {
        float3 wiLocal = diffData.sf.toLocal(sd.V);
        float3 woLocal = diffData.sf.toLocal(wo);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, wo)) return float3(0.f);

        StandardBSDFData dataAD = StandardBSDFData(diffData);
        StandardBSDF bsdfAD = StandardBSDF(wiLocal, sd.mtl, dataAD);

        return bsdfAD.eval(wiLocal, woLocal, sg, BSDFContext());
    }

    bool sample<S : ISampleGenerator>(const ShadingData sd, inout S sg, out BSDFSample result, bool useImportanceSampling = true)
    {
        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = {};

        if (!useImportanceSampling)
        {
            if (!sampleReference(sd, wiLocal, woLocal, result.pdf, result.weight, result.lobeType, sg))
                return false;
        }
        else
        {
            // WebFalcor: pick the coat with probability c Fc, then the sheen (cosine-weighted) among the rest, else the
            // base (whose per-lobe weights scale with specularScale). Non-delta samples take the combined pdf and the
            // weight f / pdf; delta base lobes keep their own pdf scaled by the base selection probability.
            const float coatProbability = coatWeight > 0.f ? saturate(coatWeight * coatFresnel(sd)) : 0.f;
            const float sheenProbability = (1.f - coatProbability) * sheenSelection();
            const float u = (coatProbability > 0.f || sheenProbability > 0.f) ? sampleNext1D(sg) : 1.f;
            if (u < coatProbability + sheenProbability)
            {
                if (u < coatProbability)
                {
                    const float3 wiC = coatFrame.toLocal(sd.V);
                    if (wiC.z < kMinCosTheta) return false;
                    float pdfH;
                    const float3 h = sampleGGX_VNDF(coatAlpha, wiC, sampleNext2D(sg), pdfH);
                    const float3 woC = reflect(-wiC, h);
                    if (woC.z < kMinCosTheta) return false;
                    result.wo = coatFrame.fromLocal(woC);
                    result.lobeType = (uint)LobeType::SpecularReflection;
                }
                else
                {
                    float pdfCosine;
                    const float3 woS = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdfCosine);
                    if (woS.z < kMinCosTheta) return false;
                    result.wo = sf.fromLocal(woS);
                    result.lobeType = (uint)LobeType::DiffuseReflection;
                }
                woLocal = sf.toLocal(result.wo);
                if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo)) return false;
                result.pdf = evalLayeredPdf(sd, wiLocal, woLocal, result.wo, coatProbability, sheenProbability);
                if (!(result.pdf > 0.f)) return false;
                result.weight = eval(sd, result.wo, sg) / result.pdf;
                return true;
            }
            if (!sampleBase(sd, wiLocal, woLocal, result.pdf, result.weight, result.lobeType, sg))
                return false;
            if (coatProbability > 0.f || sheenProbability > 0.f)
            {
                const float baseProbability = 1.f - coatProbability - sheenProbability;
                if ((result.lobeType & (uint)LobeType::Delta) != 0)
                {
                    // The layers above attenuate the base by (1 - c Fc) * sheenScaling.
                    const float attenuation = (1.f - coatProbability) * (hasSheen() ? sheenScaling() : 1.f);
                    result.weight *= attenuation / baseProbability;
                    result.pdf *= baseProbability;
                }
                else
                {
                    const float3 wo = sf.fromLocal(woLocal);
                    result.pdf = evalLayeredPdf(sd, wiLocal, woLocal, wo, coatProbability, sheenProbability);
                    if (!(result.pdf > 0.f)) return false;
                    result.weight = eval(sd, wo, sg) / result.pdf;
                }
            }
        }
        result.wo = sf.fromLocal(woLocal);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo)) return false;

        return true;
    }

    /// WebFalcor: pdf of the layered sampling (coat, sheen, base); the base pdf alone without layers.
    float evalLayeredPdf(const ShadingData sd, const float3 wiLocal, const float3 woLocal, const float3 wo, const float coatProbability, const float sheenProbability)
    {
        float pdf = basePdf(sd, wiLocal, woLocal);
        if (coatProbability <= 0.f && sheenProbability <= 0.f) return pdf;
        pdf *= 1.f - coatProbability - sheenProbability;
        if (coatProbability > 0.f) pdf += coatProbability * evalCoatPdf(coatFrame.toLocal(sd.V), coatFrame.toLocal(wo));
        if (sheenProbability > 0.f && woLocal.z > 0.f) pdf += sheenProbability * woLocal.z * M_1_PI;
        return pdf;
    }

    float evalPdf(const ShadingData sd, const float3 wo, bool useImportanceSampling = true)
    {
        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = sf.toLocal(wo);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, wo)) return 0.f;

        if (!useImportanceSampling)
        {
            return evalPdfReference(sd, wiLocal, woLocal);
        }
        else
        {
            const float coatProbability = coatWeight > 0.f ? saturate(coatWeight * coatFresnel(sd)) : 0.f;
            const float sheenProbability = (1.f - coatProbability) * sheenSelection();
            return evalLayeredPdf(sd, wiLocal, woLocal, wo, coatProbability, sheenProbability);
        }
    }

    BSDFProperties getProperties(const ShadingData sd)
    {
        BSDFProperties p = {};

        p.guideNormal = sf.N;
        p.emission = emission;

        // Clamp roughness so it's representable of what is actually used in StandardBSDF.
        // Roughness^2 below kMinGGXAlpha is used to indicate perfectly smooth surfaces.
        float alpha = data.roughness * data.roughness;
        p.roughness = alpha < kMinGGXAlpha ? 0.f : data.roughness;

        // Compute approximation of the albedos.
        // For now use the blend weights and colors, but this should be improved to better numerically approximate the integrals.
        p.diffuseReflectionAlbedo = (1.f - data.diffuseTransmission) * (1.f - data.specularTransmission) * data.diffuse;
        p.diffuseTransmissionAlbedo = data.diffuseTransmission * (1.f - data.specularTransmission) * data.transmission;
        p.specularReflectionAlbedo = (1.f - data.specularTransmission) * data.specular;
        p.specularTransmissionAlbedo = data.specularTransmission * data.specular;

        // Pass on our specular reflectance field unmodified.
        p.specularReflectance = data.specular;

        // WebFalcor: the specular scale (0 only for a zero KHR_materials_specular weight) scales the reflection,
        // the coat attenuates the base and adds its own Fresnel reflectance.
        if (specularScale != 1.f)
        {
            p.specularReflectionAlbedo *= specularScale;
            p.specularReflectance *= specularScale;
        }
        if (hasSheen())
        {
            // three.js: the sheen's env term is sheenColor * DG(NoV, roughness) times the irradiance, so it joins the
            // diffuse albedo; everything else scales by the sheen energy compensation.
            const float scaling = sheenScaling();
            p.diffuseReflectionAlbedo = p.diffuseReflectionAlbedo * scaling + sheenColor * sheenEnvironmentDG(saturate(sf.toLocal(sd.V).z));
            p.diffuseTransmissionAlbedo *= scaling;
            p.specularReflectionAlbedo *= scaling;
            p.specularTransmissionAlbedo *= scaling;
        }
        if (coatWeight > 0.f)
        {
            const float coat = coatWeight * coatFresnel(sd);
            p.diffuseReflectionAlbedo *= 1.f - coat;
            p.diffuseTransmissionAlbedo *= 1.f - coat;
            p.specularTransmissionAlbedo *= 1.f - coat;
            p.specularReflectionAlbedo = p.specularReflectionAlbedo * (1.f - coat) + coat;
        }

        if (data.diffuseTransmission > 0.f || data.specularTransmission > 0.f) p.flags |= (uint)BSDFProperties::Flags::IsTransmissive;

        return p;
    }

    uint getLobeTypes(const ShadingData sd)
    {
        uint lobes = StandardBSDF::getLobeTypes(data);
        if (coatWeight > 0.f) lobes |= (uint)LobeType::SpecularReflection;
        if (hasSheen()) lobes |= (uint)LobeType::DiffuseReflection;
        return lobes;
    }

    bool hasVolumeProperties()
    {
        return data.hasEntryPointVolumeProperties;
    }

    VolumeProperties getVolumeProperties()
    {
        VolumeProperties result;
        if (data.hasSigmaSGreaterZero)
        {
            // Convert color to sigmaA. See MxLayeredMaterialInstance fro details
            const float g = data.volumeAnsiotropy;
            const float3 c = data.diffuse;
            const float3 s = 4.09712f + 4.20863f*c - sqrt(9.59217f + 41.6808f * c + 17.7126 * c * c);
            const float3 alpha = (1.f - s*s) / (1.f - g * s*s);

            result.sigmaA = select(alpha > 0.f, (1.f - alpha) * (data.volumeScattering) / alpha, 0.f);
        }
        else
            result.sigmaA = 0.f;

        result.sigmaS = data.volumeScattering;
        result.phaseFunction = NullPhaseFunction(); // g is taken from the volume and set in InternalPathTracer
        return result;

    }

    // Additional functions

    /** Reference implementation that uses cosine-weighted hemisphere sampling.
        This is for testing purposes only.
        \param[in] sd Shading data.
        \param[in] wi Incident direction in local space.
        \param[out] wo Outgoing direction in local space.
        \param[out] pdf pdf with respect to solid angle for sampling outgoing direction wo (0 if a delta event is sampled).
        \param[out] weight Sample weight f(wi, wo) * dot(wo, n) / pdf(wo).
        \param[out] lobeType Sampled lobeType (see LobeType).
        \param[in,out] sg Sample generator.
        \return True if a sample was generated, false otherwise.
    */
    bool sampleReference<S : ISampleGenerator>(const ShadingData sd, const float3 wi, out float3 wo, out float pdf, out float3 weight, out uint lobeType, inout S sg)
    {
        weight = {};
        lobeType = {};

        const bool isTransmissive = (getLobeTypes(sd) & (uint)LobeType::Transmission) != 0;

        wo = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdf); // pdf = cos(theta) / pi

        if (isTransmissive)
        {
            if (sampleNext1D(sg) < 0.5f)
            {
                wo.z = -wo.z;
            }
            pdf *= 0.5f;
            if (min(abs(wi.z), abs(wo.z)) < kMinCosTheta || pdf == 0.f) return false;
        }
        else
        {
            if (min(wi.z, wo.z) < kMinCosTheta || pdf == 0.f) return false;
        }

        StandardBSDF bsdf = StandardBSDF(wi, sd.mtl, data);

        weight = bsdf.eval(wi, wo, sg, BSDFContext()) / pdf;
        lobeType = (uint)(wo.z > 0.f ? LobeType::DiffuseReflection : LobeType::DiffuseTransmission);

        return true;
    }

    /** Evaluates the directional pdf for sampling the given direction using the reference implementation.
        \param[in] sd Shading data.
        \param[in] wi Incident direction in local space.
        \param[in] wo Outgoing direction in local space.
        \return PDF with respect to solid angle for sampling direction wo.
    */
    float evalPdfReference(const ShadingData sd, const float3 wi, const float3 wo)
    {
        const bool isTransmissive = (getLobeTypes(sd) & (uint)LobeType::Transmission) != 0;

        if (isTransmissive)
        {
            if (min(abs(wi.z), abs(wo.z)) < kMinCosTheta) return 0.f;
            return 0.5f * wo.z * M_1_PI; // pdf = 0.5 * cos(theta) / pi
        }
        else
        {
            if (min(wi.z, wo.z) < kMinCosTheta) return 0.f;
            return wo.z * M_1_PI; // pdf = cos(theta) / pi
        }
    }

};
