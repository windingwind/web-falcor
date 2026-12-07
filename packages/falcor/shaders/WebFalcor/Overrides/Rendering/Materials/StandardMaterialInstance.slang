/**
 * WebFalcor override of Rendering/Materials/StandardMaterialInstance.slang: the unified material BSDF (A211, P0-4, D129)
 * shared by the path tracers and the raster passes, with Cycles Principled v2 energy behaviour (Cycles is the reference
 * for behaviour only; no Cycles code is copied):
 *  - top: KHR_materials_sheen as the Zeltner et al. 2022 LTC lobe ("Practical Multiple-Scattering Sheen Using Linearly
 *    Transformed Cosines"), weight W = sheenColor * albedo_ltc(n.v), layered over everything below by 1 - max_c W, with
 *    exact LTC importance sampling;
 *  - middle: KHR_materials_clearcoat, a single-scatter GGX coat with the dielectric Fresnel (ior 1.5) in its own frame,
 *    layered by 1 - c F(n_c.v, 1.5) (Cycles' Principled coat: no energy preservation, smooth-surface albedo estimate);
 *  - base: the parallel mixture of the metallic and dielectric lobes (one multiscatter GGX specular lobe with
 *    F0 = lerp(F0_d, baseColor, metallic), scaled by 1 + Fms (1 - E) / E), the Lambertian diffuse reflection and
 *    transmission layered under the dielectric specular by 1 - max_c E_d(n.v), and upstream's specular transmission lobe
 *    (SpecularMicrofacetBSDF: Fresnel-coupled reflection/refraction, delta lobes, eta, InteriorList) unchanged (A186).
 * Every view-dependent table lookup (E, Eavg, the Schlick albedo interpolants, the sheen LTC) happens once in
 * StandardMaterial.setupMaterialInstance (MaterialSystem's BSDF energy tables, BsdfEnergyLut.slangh) and arrives here as
 * StandardEnergyTerms, so this BSDF reads no tables. Multiscatter is always on.
 * Diff vs upstream otherwise (glTF importer A5): specularScale (KHR_materials_specular weight 0 removes the dielectric
 * specular lobe), KHR_materials_anisotropy (anisotropic GGX with Blender's alpha mapping).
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
import Rendering.Materials.BSDFs.LambertDiffuseBRDF;
import Rendering.Materials.BSDFs.LambertDiffuseBTDF;
import Rendering.Materials.BSDFs.SpecularMicrofacet;
import Utils.Color.ColorHelpers;
import Rendering.Materials.Fresnel;
import Rendering.Volumes.PhaseFunction;
import Scene.Material.VolumeProperties;

/// WebFalcor (A387): GGX alpha (roughness^2) below which the base lobes are delta (perfect mirror). Upstream Falcor's
/// kMinGGXAlpha (0.0064, roughness 0.08) makes every roughness below 0.08 a mirror that analytic point lights cannot
/// light (delta light x delta lobe = 0 in NEE), so smooth metal under punctual lights went black. Cycles 4.4.3 drops
/// SD_BSDF_HAS_EVAL only when alpha_x * alpha_y <= BSDF_ROUGHNESS_SQ_THRESH = 2e-10 (intern/cycles/kernel/svm/types.h:521;
/// roughness ~0.0038, measured: Cycles CPU lights at roughness 0.006 and not at 0.003). The engine stops at alpha 1e-4
/// (roughness 0.01), above Cycles', to keep the float32 GGX peak D <= 1/(pi * 1e-8) finite and stable in the upstream
/// formulas. The clear coat intentionally keeps kMinGGXAlpha: it is never a delta lobe.
static const float kDeltaGGXAlpha = 1e-4f;

/// WebFalcor (A211): the energy terms of the standard BSDF at the view direction, from the BSDF energy tables.
// A211: the base specular Fresnel. It lives in this module (not BsdfEnergyLut.slangh, which only MaterialSystem
// includes) because this module cannot import MaterialSystem.
/** Unpolarised Fresnel reflectance of a dielectric interface with relative IoR eta (> 1) at cos(theta) (Walter 2007). */
float principledFresnelDielectric(const float cosTheta, const float eta)
{
    const float c = abs(cosTheta);
    float g = eta * eta - 1.f + c * c;
    if (g <= 0.f) return 1.f;
    g = sqrt(g);
    const float A = (g - c) / (g + c);
    const float B = (c * (g + c) - 1.f) / (c * (g - c) + 1.f);
    return 0.5f * A * A * (1.f + B * B);
}

/**
 * Fresnel of the base specular lobe at cos(theta_h) = dot(wi, h): the metallic mix of the metal lobe (Schlick from
 * baseColor to 1) and the dielectric lobe with Cycles' real-Fresnel shape (generalized Schlick, exponent -eta):
 * F0 + (1 - F0) (F_real - F0_real) / (1 - F0_real), eta from the largest dielectric F0 channel. These are the lobes
 * whose albedos evalPrincipledEnergy (BsdfEnergyLut.slangh) returns, so layering the diffuse under them conserves energy.
 * specular = lerp(dielectricF0, baseColor, metallic) (StandardBSDFData.specular), so the metal share m * baseColor is
 * specular - (1 - m) * dielectricF0: the instance need not store baseColor.
 */
float3 principledSpecularFresnel(const float metallic, const float3 specular, const float3 dielectricF0, const float cosThetaH)
{
    const float c = saturate(cosThetaH);
    const float m = saturate(metallic);
    const float w = pow(1.f - c, 5.f);
    const float3 metalShare = max(specular - (1.f - m) * dielectricF0, float3(0.f)); // m * baseColor
    const float3 metal = metalShare * (1.f - w) + m * w;                              // m * lerp(baseColor, 1, w)
    const float f0d = max(dielectricF0.r, max(dielectricF0.g, dielectricF0.b));
    float3 dielectric = float3(0.f);
    if (f0d > 0.f && m < 1.f)
    {
        const float sf0 = sqrt(min(f0d, 0.999f));
        const float eta = (1.f + sf0) / (1.f - sf0);
        const float s = saturate((principledFresnelDielectric(c, eta) - f0d) / (1.f - f0d));
        dielectric = lerp(dielectricF0, float3(1.f), s);
    }
    return metal + (1.f - m) * dielectric;
}

struct StandardEnergyTerms
{
    float specularMetallic;      ///< Base specular lobes: metallic mix (principledSpecularFresnel).
    float3 specularDielectricF0; ///< Dielectric lobe F0 (real-Fresnel shape).
    float3 specularMultiscatter; ///< Base GGX lobe scale 1 + Fms (1 - E) / E (metal and dielectric Fss mixed by metallic).
    float3 specularAlbedo;       ///< Directional albedo of the base specular lobe, m E_metal + (1 - m) E_dielectric.
    float diffuseLayerWeight;    ///< 1 - max_c E_dielectric: the diffuse under the dielectric specular layer.
    float coatAlbedo;            ///< Albedo estimate of the clearcoat, F(n_c . v, 1.5) (Cycles bsdf_albedo of the coat).
    float sheenLtcA;             ///< Sheen LTC transform a (Zeltner 2022).
    float sheenLtcB;             ///< Sheen LTC transform b.
    float sheenAlbedo;           ///< Sheen LTC directional albedo; 0 = no valid sheen lobe.

    __init()
    {
        specularMetallic = 0.f;
        specularDielectricF0 = float3(0.f);
        specularMultiscatter = float3(1.f);
        specularAlbedo = float3(0.f);
        diffuseLayerWeight = 1.f;
        coatAlbedo = 0.f;
        sheenLtcA = 1.f;
        sheenLtcB = 0.f;
        sheenAlbedo = 0.f;
    }
};

/// WebFalcor (A211): the BSDF split into the parts raster AOVs report; eval() is their sum by construction.
struct BSDFComponents
{
    float3 diffuse;  ///< Diffuse reflection and transmission, and the sheen.
    float3 specular; ///< Base specular reflection, specular transmission and the clearcoat.
};

/** Falcor's standard surface BSDF with the WebFalcor layers above (f * cos in every method).
 */
struct StandardMaterialInstance : MaterialInstanceBase, IMaterialInstance
{
    ShadingFrame sf;            ///< Shading frame in world space.
    StandardBSDFData data;      ///< BSDF parameters.
    float3 emission;            ///< Radiance emitted in the incident direction (wi).
    float specularScale;        ///< WebFalcor: scale of the specular reflection lobe (KHR_materials_specular weight).
    float coatWeight;           ///< WebFalcor: clearcoat factor; 0 = no coat.
    float coatAlpha;            ///< WebFalcor: clearcoat GGX alpha (roughness^2, clamped to kMinGGXAlpha).
    float3 coatN;               ///< WebFalcor: clearcoat shading normal in world space (the isotropic coat lobe needs no
                                ///< tangent; storing N alone keeps the instance within FALCOR_MATERIAL_INSTANCE_SIZE).
    float3 sheenColor;          ///< WebFalcor: KHR_materials_sheen colour; 0 = no sheen.
    float sheenRoughness;       ///< WebFalcor: sheen roughness.
    float anisotropyStrength;   ///< WebFalcor: KHR_materials_anisotropy strength; 0 = isotropic.
    float2 anisotropyDirection; ///< WebFalcor: anisotropy direction in the base tangent plane.
    StandardEnergyTerms energy; ///< WebFalcor (A211): energy terms at the view direction.

    __init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission, const float specularScale, const float coatWeight, const float coatRoughness, const ShadingFrame coatFrame, const float3 sheenColor, const float sheenRoughness, const float anisotropyStrength, const float2 anisotropyDirection, const StandardEnergyTerms energy)
    {
        this.sf = sf;
        this.data = data;
        this.emission = emission;
        this.specularScale = specularScale;
        this.coatWeight = coatWeight;
        this.coatAlpha = max(coatRoughness * coatRoughness, kMinGGXAlpha);
        this.coatN = coatFrame.N;
        this.sheenColor = sheenColor;
        this.sheenRoughness = sheenRoughness;
        this.anisotropyStrength = anisotropyStrength;
        this.anisotropyDirection = anisotropyDirection;
        this.energy = energy;
    }

    static const uint kSpecularReflectionLobes = (uint)LobeType::SpecularReflection | (uint)LobeType::DeltaReflection;
    static const uint kSpecularTransmissionLobes = (uint)LobeType::SpecularReflection | (uint)LobeType::DeltaReflection | (uint)LobeType::SpecularTransmission | (uint)LobeType::DeltaTransmission;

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
        return max(float2(r2 / aspect, r2 * aspect), float2(kDeltaGGXAlpha));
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

    // ---- Base layer lobes (local base frame; single-lobe values, the layer weights are applied by the callers) ----

    /// GGX width of the base lobes; 0 = delta (upstream StandardBSDF's convention).
    float baseAlpha()
    {
        const float alpha = data.roughness * data.roughness;
        return alpha < kDeltaGGXAlpha ? 0.f : alpha;
    }

    /// Transmission albedo as upstream: square root unless the surface is thin (crossed twice).
    float3 transmissionAlbedo(const ShadingData sd)
    {
        return sd.mtl.isThinSurface() ? data.transmission : sqrt(data.transmission);
    }

    /// Fresnel of the base specular lobes at cos(theta_h) (Cycles Principled: metal Schlick, dielectric real-Fresnel shape).
    float3 specularFresnel(const float cosThetaH)
    {
        return principledSpecularFresnel(energy.specularMetallic, data.specular, energy.specularDielectricF0, cosThetaH);
    }

    /// The GGX reflection lobe with F = 1; callers multiply by specularFresnel(dot(wi, h)).
    SpecularMicrofacetBRDF specularReflectionLobe(const ShadingData sd)
    {
        SpecularMicrofacetBRDF lobe;
        lobe.albedo = float3(1.f);
        lobe.alpha = baseAlpha();
        lobe.activeLobes = sd.mtl.getActiveLobes();
        return lobe;
    }

    /// A186: upstream's specular transmission lobe, unchanged (rough interfaces with eta 1 become delta).
    SpecularMicrofacetBSDF specularTransmissionLobe(const ShadingData sd)
    {
        SpecularMicrofacetBSDF lobe;
        lobe.transmissionAlbedo = transmissionAlbedo(sd);
        lobe.alpha = data.eta == 1.f ? 0.f : baseAlpha();
        lobe.eta = data.eta;
        lobe.activeLobes = sd.mtl.getActiveLobes();
        return lobe;
    }

    /// Samples the specular transmission lobe. A thin smooth dielectric (A217) is a parallel-sided sheet: summing the
    /// internal reflections gives R_sheet = 2 R / (1 + R) for each interface crossing (TIR limit one), both sides enter
    /// the sheet from the surrounding medium, and the transmitted ray keeps its direction. Everything else is upstream's lobe.
    bool sampleSpecularTransmission<S : ISampleGenerator>(const ShadingData sd, const float3 wi, out float3 wo, out float pdf,
        out float3 weight, out uint lobeType, inout S sg)
    {
        SpecularMicrofacetBSDF lobe = specularTransmissionLobe(sd);
        if (sd.mtl.isThinSurface() && data.roughness * data.roughness < kDeltaGGXAlpha)
        {
            wo = float3(0.f);
            pdf = 0.f;
            weight = float3(0.f);
            lobeType = (uint)LobeType::DeltaReflection;
            if (wi.z < kMinCosTheta) return false;

            const bool canReflect = (lobe.activeLobes & (uint)LobeType::DeltaReflection) != 0;
            const bool canTransmit = (lobe.activeLobes & (uint)LobeType::DeltaTransmission) != 0;
            if (!canReflect && !canTransmit) return false;

            const float eta = sd.frontFacing ? data.eta : 1.f / data.eta;
            const float fresnel = evalFresnelDielectric(eta, saturate(wi.z));
            const float reflection = 2.f * fresnel / (1.f + fresnel);
            const float transmission = 1.f - reflection;
            const bool reflectSample = canReflect && (!canTransmit || sampleNext1D(sg) < reflection);
            const float eventWeight = reflectSample ? reflection : transmission;
            if (eventWeight <= 0.f) return false;

            wo = reflectSample ? float3(-wi.x, -wi.y, wi.z) : -wi;
            lobeType = reflectSample ? (uint)LobeType::DeltaReflection : (uint)LobeType::DeltaTransmission;
            weight = reflectSample ? float3(1.f) : lobe.transmissionAlbedo;
            if (!(canReflect && canTransmit)) weight *= eventWeight;
            return true;
        }
        return lobe.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext());
    }

    /// Anisotropic GGX reflection f * cos (Fresnel: specularFresnel).
    float3 evalAnisotropicLobe(const float3 wi, const float3 wo)
    {
        if (min(wi.z, wo.z) < kMinCosTheta) return float3(0.f);
        const float3 h = normalize(wi + wo);
        const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
        const float D = ndf.evalNDF(toAnisotropyFrame(h));
        const float G = ndf.G2(toAnisotropyFrame(wo), toAnisotropyFrame(wi));
        const float3 F = specularFresnel(dot(wi, h));
        return F * (D * G / (4.f * wi.z));
    }

    float evalAnisotropicPdf(const float3 wi, const float3 wo)
    {
        if (min(wi.z, wo.z) < kMinCosTheta) return 0.f;
        const float3 h = normalize(wi + wo);
        const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
        return ndf.evalPDF(toAnisotropyFrame(wi), toAnisotropyFrame(h)) / (4.f * dot(wi, h));
    }

    /// Single-scatter specular reflection lobe (isotropic or anisotropic), f * cos.
    float3 evalSpecularLobe<S : ISampleGenerator>(const ShadingData sd, const float3 wi, const float3 wo, inout S sg)
    {
        if ((sd.mtl.getActiveLobes() & (uint)LobeType::SpecularReflection) == 0) return float3(0.f);
        if (hasAnisotropy()) return evalAnisotropicLobe(wi, wo);
        const float3 h = normalize(wi + wo);
        return specularReflectionLobe(sd).eval(wi, wo, sg, BSDFContext()) * specularFresnel(dot(wi, h));
    }

    float evalSpecularLobePdf(const ShadingData sd, const float3 wi, const float3 wo)
    {
        if ((sd.mtl.getActiveLobes() & (uint)LobeType::SpecularReflection) == 0) return 0.f;
        if (hasAnisotropy()) return evalAnisotropicPdf(wi, wo);
        return specularReflectionLobe(sd).evalPdf(wi, wo, BSDFContext());
    }

    // ---- Clearcoat (KHR_materials_clearcoat): single-scatter GGX, dielectric Fresnel ior 1.5, its own frame ----

    /// Orthonormal frame around coatN (Duff et al. 2017 branchless basis).
    ShadingFrame coatFrame()
    {
        const float3 n = coatN;
        const float sgn = n.z >= 0.f ? 1.f : -1.f;
        const float a = -1.f / (sgn + n.z);
        const float b = n.x * n.y * a;
        ShadingFrame f;
        f.N = n;
        f.T = float3(1.f + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
        f.B = float3(b, sgn + n.y * n.y * a, -n.y);
        return f;
    }

    bool hasCoat(const ShadingData sd) { return coatWeight > 0.f && (sd.mtl.getActiveLobes() & (uint)LobeType::SpecularReflection) != 0; }

    /// Transmittance of the coat layer to everything below it: 1 - c F(n_c . v, 1.5).
    float coatLayerWeight(const ShadingData sd) { return hasCoat(sd) ? saturate(1.f - coatWeight * energy.coatAlbedo) : 1.f; }

    /// Single-scatter coat GGX reflection f * cos in the coat frame.
    float evalCoatLobe(const float3 wiC, const float3 woC)
    {
        if (min(wiC.z, woC.z) < kMinCosTheta) return 0.f;
        const float3 h = normalize(wiC + woC);
        const float D = evalNdfGGX(coatAlpha, h.z);
        const float G = evalMaskingSmithGGXCorrelated(coatAlpha, wiC.z, woC.z);
        const float F = principledFresnelDielectric(dot(wiC, h), 1.5f);
        return D * G * F / (4.f * wiC.z);
    }

    float evalCoatPdf(const float3 wiC, const float3 woC)
    {
        if (min(wiC.z, woC.z) < kMinCosTheta) return 0.f;
        const float3 h = normalize(wiC + woC);
        return evalPdfGGX_VNDF(coatAlpha, wiC, h) / (4.f * dot(wiC, h));
    }

    // ---- Sheen (KHR_materials_sheen): Zeltner 2022 LTC, top layer ----

    bool hasSheen(const ShadingData sd)
    {
        return any(sheenColor > 0.f) && energy.sheenAlbedo > 0.f && (sd.mtl.getActiveLobes() & (uint)LobeType::DiffuseReflection) != 0;
    }

    /// Sheen weight W = sheenColor * albedo_ltc (0 without a valid sheen lobe).
    float3 sheenWeight(const ShadingData sd) { return hasSheen(sd) ? sheenColor * energy.sheenAlbedo : float3(0.f); }

    /// Transmittance of the sheen layer to everything below it: 1 - max_c W.
    float sheenLayerWeight(const ShadingData sd)
    {
        const float3 w = sheenWeight(sd);
        return saturate(1.f - max(w.r, max(w.g, w.b)));
    }

    /// LTC frame in the base frame: T towards the view direction in the tangent plane, B = N x T.
    void sheenFrame(const float3 wi, out float3 T, out float3 B)
    {
        const float l = length(wi.xy);
        T = l > 1e-6f ? float3(wi.xy / l, 0.f) : float3(1.f, 0.f, 0.f);
        B = float3(-T.y, T.x, 0.f);
    }

    /// The normalised LTC lobe D(wo) (it already includes the cosine): the sheen's f * cos is W * D and its pdf is D.
    float evalSheenLobe(const float3 wi, const float3 wo)
    {
        if (wi.z < kMinCosTheta || wo.z <= 0.f) return 0.f;
        float3 T, B;
        sheenFrame(wi, T, B);
        const float3 o = float3(dot(wo, T), dot(wo, B), wo.z);
        const float a = energy.sheenLtcA, b = energy.sheenLtcB;
        const float lenSqr = (a * o.x + b * o.z) * (a * o.x + b * o.z) + (a * o.y) * (a * o.y) + o.z * o.z;
        const float q = a / lenSqr;
        return M_1_PI * o.z * q * q;
    }

    /// Exact LTC sampling: a cosine-distributed direction mapped by M = [[1/a, 0, -b/a], [0, 1/a, 0], [0, 0, 1]].
    float3 sampleSheenLobe(const float3 wi, const float2 u)
    {
        float pdfCosine;
        const float3 c = sample_cosine_hemisphere_concentric(u, pdfCosine);
        const float a = energy.sheenLtcA, b = energy.sheenLtcB;
        const float3 o = normalize(float3((c.x - b * c.z) / a, c.y / a, c.z));
        float3 T, B;
        sheenFrame(wi, T, B);
        return o.x * T + o.y * B + float3(0.f, 0.f, o.z);
    }

    // ---- Evaluation ----

    /// Layer weights of the base lobes (everything the layers above leave to the base is applied by the caller).
    float specularReflectionWeight() { return (1.f - data.specularTransmission) * specularScale; }
    float diffuseReflectionWeight() { return (1.f - data.specularTransmission) * (1.f - data.diffuseTransmission) * energy.diffuseLayerWeight; }
    float diffuseTransmissionWeight() { return (1.f - data.specularTransmission) * data.diffuseTransmission * energy.diffuseLayerWeight; }
    float specularTransmissionWeight() { return data.specularTransmission; }

    /// The full BSDF, split into diffuse and specular parts, for local directions (both in the base frame).
    BSDFComponents evalLocal<S : ISampleGenerator>(const ShadingData sd, const float3 wi, const float3 wo, const float3 woWorld, inout S sg)
    {
        BSDFComponents c;
        c.diffuse = float3(0.f);
        c.specular = float3(0.f);
        const uint active = sd.mtl.getActiveLobes();

        // Base: metallic + dielectric specular (multiscatter), diffuse under the dielectric layer, specular transmission.
        const float wSpecular = specularReflectionWeight();
        if (wSpecular > 0.f) c.specular += wSpecular * energy.specularMultiscatter * evalSpecularLobe(sd, wi, wo, sg);
        const float wDiffuse = diffuseReflectionWeight();
        if (wDiffuse > 0.f && (active & (uint)LobeType::DiffuseReflection) != 0)
        {
            LambertDiffuseBRDF lobe;
            lobe.albedo = data.diffuse;
            c.diffuse += wDiffuse * lobe.eval(wi, wo, sg, BSDFContext());
        }
        const float wDiffuseTransmission = diffuseTransmissionWeight();
        if (wDiffuseTransmission > 0.f && (active & (uint)LobeType::DiffuseTransmission) != 0)
        {
            LambertDiffuseBTDF lobe;
            lobe.albedo = transmissionAlbedo(sd);
            c.diffuse += wDiffuseTransmission * lobe.eval(wi, wo, sg, BSDFContext());
        }
        const float wSpecularTransmission = specularTransmissionWeight();
        if (wSpecularTransmission > 0.f && (active & kSpecularTransmissionLobes) != 0)
            c.specular += wSpecularTransmission * specularTransmissionLobe(sd).eval(wi, wo, sg, BSDFContext());

        // Clearcoat over the base.
        if (hasCoat(sd))
        {
            const float t = coatLayerWeight(sd);
            c.diffuse *= t;
            c.specular = c.specular * t + coatWeight * evalCoatLobe(coatFrame().toLocal(sd.V), coatFrame().toLocal(woWorld));
        }
        // Sheen over coat and base.
        if (hasSheen(sd))
        {
            const float t = sheenLayerWeight(sd);
            c.diffuse = c.diffuse * t + sheenWeight(sd) * evalSheenLobe(wi, wo);
            c.specular *= t;
        }
        return c;
    }

    /// WebFalcor (A211): the BSDF split into diffuse and specular parts; eval() returns their sum.
    BSDFComponents evalComponents<S : ISampleGenerator>(const ShadingData sd, const float3 wo, inout S sg)
    {
        const float3 wiLocal = sf.toLocal(sd.V);
        const float3 woLocal = sf.toLocal(wo);
        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, wo))
        {
            BSDFComponents zero;
            zero.diffuse = float3(0.f);
            zero.specular = float3(0.f);
            return zero;
        }
        return evalLocal(sd, wiLocal, woLocal, wo, sg);
    }

    float3 eval<S : ISampleGenerator>(const ShadingData sd, const float3 wo, inout S sg)
    {
        const BSDFComponents c = evalComponents(sd, wo, sg);
        return c.diffuse + c.specular;
    }

    [Differentiable]
    float3 evalAD<S : ISampleGenerator>(const DiffMaterialData diffData, const ShadingData sd, const float3 wo, inout S sg)
    {
        // Differentiable path: upstream's analytic base BSDF (no table lookups, which are not differentiable).
        float3 wiLocal = diffData.sf.toLocal(sd.V);
        float3 woLocal = diffData.sf.toLocal(wo);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, wo)) return float3(0.f);

        StandardBSDFData dataAD = StandardBSDFData(diffData);
        StandardBSDF bsdfAD = StandardBSDF(wiLocal, sd.mtl, dataAD);

        return bsdfAD.eval(wiLocal, woLocal, sg, BSDFContext());
    }

    // ---- Sampling: one-sample mixture over the lobes, weighted by their albedo estimates ----

    /// Lobe selection probabilities: sheen, coat, base specular, base diffuse, base diffuse transmission, base specular
    /// transmission (in that order). All zero = nothing to sample.
    void selectionProbabilities(const ShadingData sd, const float3 wi, out float p[6])
    {
        const uint active = sd.mtl.getActiveLobes();
        const float tSheen = sheenLayerWeight(sd);
        const float tCoat = coatLayerWeight(sd);
        const float base = tSheen * tCoat;
        p[0] = luminance(sheenWeight(sd));
        p[1] = hasCoat(sd) ? tSheen * coatWeight * energy.coatAlbedo : 0.f;
        p[2] = (active & kSpecularReflectionLobes) != 0 ? base * specularReflectionWeight() * luminance(energy.specularAlbedo * energy.specularMultiscatter) : 0.f;
        p[3] = (active & (uint)LobeType::DiffuseReflection) != 0 ? base * diffuseReflectionWeight() * luminance(data.diffuse) : 0.f;
        p[4] = (active & (uint)LobeType::DiffuseTransmission) != 0 ? base * diffuseTransmissionWeight() * luminance(data.diffuse) : 0.f;
        p[5] = (active & kSpecularTransmissionLobes) != 0 ? base * specularTransmissionWeight() : 0.f;
        // A dark specular (black metal) still gets sampled where it is the only lobe.
        if (p[2] == 0.f && (active & kSpecularReflectionLobes) != 0 && specularReflectionWeight() > 0.f && p[0] + p[1] + p[3] + p[4] + p[5] == 0.f) p[2] = 1.f;
        const float sum = p[0] + p[1] + p[2] + p[3] + p[4] + p[5];
        const float norm = sum > 0.f ? 1.f / sum : 0.f;
        for (uint i = 0; i < 6; i++) p[i] *= norm;
    }

    /// Mixture pdf of the non-delta lobes for a local / world direction pair.
    float evalMixturePdf(const ShadingData sd, const float3 wi, const float3 wo, const float3 woWorld, const float p[6])
    {
        float pdf = 0.f;
        if (p[0] > 0.f) pdf += p[0] * evalSheenLobe(wi, wo);
        if (p[1] > 0.f) pdf += p[1] * evalCoatPdf(coatFrame().toLocal(sd.V), coatFrame().toLocal(woWorld));
        if (p[2] > 0.f) pdf += p[2] * evalSpecularLobePdf(sd, wi, wo);
        if (p[3] > 0.f && wo.z > 0.f) pdf += p[3] * wo.z * M_1_PI;
        if (p[4] > 0.f && wo.z < 0.f) pdf += p[4] * -wo.z * M_1_PI;
        if (p[5] > 0.f) pdf += p[5] * specularTransmissionLobe(sd).evalPdf(wi, wo, BSDFContext());
        return pdf;
    }

    bool sample<S : ISampleGenerator>(const ShadingData sd, inout S sg, out BSDFSample result, bool useImportanceSampling = true)
    {
        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = {};

        if (!useImportanceSampling)
        {
            if (!sampleReference(sd, wiLocal, woLocal, result.pdf, result.weight, result.lobeType, sg))
                return false;
            result.wo = sf.fromLocal(woLocal);
            return isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo);
        }

        float p[6];
        selectionProbabilities(sd, wiLocal, p);
        const float u = sampleNext1D(sg);
        const float layers = sheenLayerWeight(sd) * coatLayerWeight(sd);

        if (u < p[0])
        {
            // Sheen (LTC).
            if (wiLocal.z < kMinCosTheta) return false;
            woLocal = sampleSheenLobe(wiLocal, sampleNext2D(sg));
            result.lobeType = (uint)LobeType::DiffuseReflection;
        }
        else if (u < p[0] + p[1])
        {
            // Clearcoat (VNDF in the coat frame).
            const ShadingFrame cf = coatFrame();
            const float3 wiC = cf.toLocal(sd.V);
            if (wiC.z < kMinCosTheta) return false;
            float pdfH;
            const float3 h = sampleGGX_VNDF(coatAlpha, wiC, sampleNext2D(sg), pdfH);
            const float3 woC = reflect(-wiC, h);
            if (woC.z < kMinCosTheta) return false;
            woLocal = sf.toLocal(cf.fromLocal(woC));
            result.lobeType = (uint)LobeType::SpecularReflection;
        }
        else if (u < p[0] + p[1] + p[2])
        {
            // Base specular reflection (metal + dielectric).
            if (hasAnisotropy())
            {
                if (wiLocal.z < kMinCosTheta) return false;
                const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
                const float3 h = fromAnisotropyFrame(ndf.sample(toAnisotropyFrame(wiLocal), sg));
                woLocal = reflect(-wiLocal, h);
                result.lobeType = (uint)LobeType::SpecularReflection;
            }
            else
            {
                float lobePdf;
                float3 lobeWeight;
                uint lobeType;
                if (!specularReflectionLobe(sd).sample(wiLocal, woLocal, lobePdf, lobeWeight, lobeType, sg, BSDFContext())) return false;
                result.lobeType = lobeType;
                if ((lobeType & (uint)LobeType::Delta) != 0)
                {
                    result.wo = sf.fromLocal(woLocal);
                    result.pdf = 0.f;
                    result.weight = layers * specularReflectionWeight() * energy.specularMultiscatter * lobeWeight * specularFresnel(wiLocal.z) / p[2];
                    return isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo);
                }
            }
        }
        else if (u < p[0] + p[1] + p[2] + p[3])
        {
            // Base diffuse reflection (cosine).
            float pdfCosine;
            woLocal = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdfCosine);
            result.lobeType = (uint)LobeType::DiffuseReflection;
        }
        else if (u < p[0] + p[1] + p[2] + p[3] + p[4])
        {
            // Base diffuse transmission (cosine, lower hemisphere).
            float pdfCosine;
            woLocal = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdfCosine);
            woLocal.z = -woLocal.z;
            result.lobeType = (uint)LobeType::DiffuseTransmission;
        }
        else if (p[5] > 0.f)
        {
            // A186: upstream's specular transmission lobe (Fresnel-coupled reflection/refraction, delta lobes).
            float lobePdf;
            float3 lobeWeight;
            uint lobeType;
            if (!sampleSpecularTransmission(sd, wiLocal, woLocal, lobePdf, lobeWeight, lobeType, sg)) return false;
            result.lobeType = lobeType;
            if ((lobeType & (uint)LobeType::Delta) != 0)
            {
                result.wo = sf.fromLocal(woLocal);
                result.pdf = 0.f;
                result.weight = layers * specularTransmissionWeight() * lobeWeight / p[5];
                return isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo);
            }
        }
        else
        {
            return false;
        }

        result.wo = sf.fromLocal(woLocal);
        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo)) return false;
        result.pdf = evalMixturePdf(sd, wiLocal, woLocal, result.wo, p);
        if (!(result.pdf > 0.f)) return false;
        const BSDFComponents c = evalLocal(sd, wiLocal, woLocal, result.wo, sg);
        result.weight = (c.diffuse + c.specular) / result.pdf;
        return true;
    }

    float evalPdf(const ShadingData sd, const float3 wo, bool useImportanceSampling = true)
    {
        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = sf.toLocal(wo);

        if (!isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, wo)) return 0.f;

        if (!useImportanceSampling) return evalPdfReference(sd, wiLocal, woLocal);
        float p[6];
        selectionProbabilities(sd, wiLocal, p);
        return evalMixturePdf(sd, wiLocal, woLocal, wo, p);
    }

    BSDFProperties getProperties(const ShadingData sd)
    {
        BSDFProperties p = {};

        p.guideNormal = sf.N;
        p.emission = emission;

        // Clamp roughness so it's representable of what is actually used in StandardBSDF.
        // Roughness^2 below kDeltaGGXAlpha is used to indicate perfectly smooth surfaces.
        float alpha = data.roughness * data.roughness;
        p.roughness = alpha < kDeltaGGXAlpha ? 0.f : data.roughness;

        // WebFalcor (A211): directional albedos of the layered BSDF at the view direction (the split-sum / denoiser
        // weights): the layers above attenuate the base, the coat adds its own albedo, the sheen joins the diffuse.
        const float tSheen = sheenLayerWeight(sd);
        const float tCoat = coatLayerWeight(sd);
        const float base = tSheen * tCoat;
        p.diffuseReflectionAlbedo = base * diffuseReflectionWeight() * data.diffuse + sheenWeight(sd);
        p.diffuseTransmissionAlbedo = base * diffuseTransmissionWeight() * data.transmission;
        p.specularReflectionAlbedo = base * specularReflectionWeight() * energy.specularAlbedo;
        if (hasCoat(sd)) p.specularReflectionAlbedo += tSheen * coatWeight * energy.coatAlbedo;
        p.specularTransmissionAlbedo = base * specularTransmissionWeight() * data.specular;

        // The specular reflectance field (F0) with the KHR_materials_specular scale.
        p.specularReflectance = data.specular * specularScale;

        if (data.diffuseTransmission > 0.f || data.specularTransmission > 0.f) p.flags |= (uint)BSDFProperties::Flags::IsTransmissive;

        return p;
    }

    uint getLobeTypes(const ShadingData sd)
    {
        // StandardBSDF::getLobeTypes with the delta threshold kDeltaGGXAlpha (upstream's kMinGGXAlpha is 64x higher, A387).
        const bool isDelta = data.roughness * data.roughness < kDeltaGGXAlpha;
        uint lobes = isDelta ? (uint)LobeType::DeltaReflection : (uint)LobeType::SpecularReflection;
        if (any(data.diffuse > 0.f) && data.specularTransmission < 1.f)
        {
            if (data.diffuseTransmission < 1.f) lobes |= (uint)LobeType::DiffuseReflection;
            if (data.diffuseTransmission > 0.f) lobes |= (uint)LobeType::DiffuseTransmission;
        }
        if (data.specularTransmission > 0.f) lobes |= isDelta ? (uint)LobeType::DeltaTransmission : (uint)LobeType::SpecularTransmission;
        if (coatWeight > 0.f) lobes |= (uint)LobeType::SpecularReflection;
        if (any(sheenColor > 0.f)) lobes |= (uint)LobeType::DiffuseReflection;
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

    /** Reference implementation that uses cosine-weighted hemisphere sampling (testing only); evaluates the full
        layered BSDF.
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

        const BSDFComponents c = evalLocal(sd, wi, wo, sf.fromLocal(wo), sg);
        weight = (c.diffuse + c.specular) / pdf;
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
