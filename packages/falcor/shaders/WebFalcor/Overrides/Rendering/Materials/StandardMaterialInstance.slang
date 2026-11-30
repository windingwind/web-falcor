/**
 * WebFalcor override of Rendering/Materials/StandardMaterialInstance.slang. Diff vs upstream (glTF importer A5):
 *  - specularScale: the dielectric specular weight of KHR_materials_specular. The glTF dielectric uses
 *    F = w F0' + (w - w F0') (1 - cos)^5, i.e. w times the Schlick lobe with F90 = 1, so the specular reflection lobes
 *    are scaled by s = lerp(w, 1, metallic) (exact for metallic 0 or 1).
 *  - a KHR_materials_clearcoat layer: a GGX coat with F0 0.04 and its own roughness and normal over the base, which it
 *    attenuates by 1 - c Fc(n_coat . v) (the Khronos Sample Renderer's layering).
 * Without either (scale 1, coat weight 0) every method runs the upstream code unchanged.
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

    __init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission)
    {
        this.sf = sf;
        this.data = data;
        this.emission = emission;
        this.specularScale = 1.f;
        this.coatWeight = 0.f;
        this.coatAlpha = 1.f;
        this.coatFrame = sf;
    }

    /// WebFalcor: with the KHR_materials_specular weight and a KHR_materials_clearcoat layer.
    __init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission, const float specularScale, const float coatWeight, const float coatRoughness, const ShadingFrame coatFrame)
    {
        this.sf = sf;
        this.data = data;
        this.emission = emission;
        this.specularScale = specularScale;
        this.coatWeight = coatWeight;
        this.coatAlpha = max(coatRoughness * coatRoughness, kMinGGXAlpha);
        this.coatFrame = coatFrame;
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
            // WebFalcor: pick the coat with probability c * Fc, else the base (whose per-lobe weights scale with
            // specularScale); non-delta samples then take the full MIS pdf and weight f / pdf.
            const float coatProbability = coatWeight > 0.f ? saturate(coatWeight * coatFresnel(sd)) : 0.f;
            if (coatProbability > 0.f && sampleNext1D(sg) < coatProbability)
            {
                const float3 wiC = coatFrame.toLocal(sd.V);
                if (wiC.z < kMinCosTheta) return false;
                float pdfH;
                const float3 h = sampleGGX_VNDF(coatAlpha, wiC, sampleNext2D(sg), pdfH);
                const float3 woC = reflect(-wiC, h);
                if (woC.z < kMinCosTheta) return false;
                result.wo = coatFrame.fromLocal(woC);
                woLocal = sf.toLocal(result.wo);
                if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo)) return false;
                StandardBSDF bsdf = StandardBSDF(wiLocal, sd.mtl, data);
                result.pdf = coatProbability * evalCoatPdf(wiC, woC) + (1.f - coatProbability) * bsdf.evalPdf(wiLocal, woLocal, BSDFContext());
                if (!(result.pdf > 0.f)) return false;
                result.weight = eval(sd, result.wo, sg) / result.pdf;
                result.lobeType = (uint)LobeType::SpecularReflection;
                return true;
            }
            StandardBSDF bsdf = StandardBSDF(wiLocal, sd.mtl, data);
            if (!bsdf.sample(wiLocal, woLocal, result.pdf, result.weight, result.lobeType, sg, BSDFContext()))
                return false;
            if ((result.lobeType & kSpecularReflectionLobes) != 0) result.weight *= specularScale;
            if (coatProbability > 0.f)
            {
                if ((result.lobeType & (uint)LobeType::Delta) != 0)
                {
                    // Delta lobes: the coat attenuation (1 - c Fc) equals the selection probability 1 - coatProbability.
                    result.pdf *= 1.f - coatProbability;
                }
                else
                {
                    const float3 wo = sf.fromLocal(woLocal);
                    result.pdf = (1.f - coatProbability) * result.pdf + coatProbability * evalCoatPdf(coatFrame.toLocal(sd.V), coatFrame.toLocal(wo));
                    if (!(result.pdf > 0.f)) return false;
                    result.weight = eval(sd, wo, sg) / result.pdf;
                }
            }
        }
        result.wo = sf.fromLocal(woLocal);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo)) return false;

        return true;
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
            StandardBSDF bsdf = StandardBSDF(wiLocal, sd.mtl, data);
            const float pdf = bsdf.evalPdf(wiLocal, woLocal, BSDFContext());
            if (!(coatWeight > 0.f)) return pdf;
            const float coatProbability = saturate(coatWeight * coatFresnel(sd));
            return (1.f - coatProbability) * pdf + coatProbability * evalCoatPdf(coatFrame.toLocal(sd.V), coatFrame.toLocal(wo));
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

        // WebFalcor: the specular weight scales the reflection (effective F0 = s F0, F90 = s for the dielectric),
        // the coat attenuates the base and adds its own Fresnel reflectance.
        if (specularScale != 1.f)
        {
            p.specularReflectionAlbedo *= specularScale;
            p.specularReflectance *= specularScale;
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
        const uint lobes = StandardBSDF::getLobeTypes(data);
        return coatWeight > 0.f ? lobes | (uint)LobeType::SpecularReflection : lobes;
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
