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
 *    (SpecularMicrofacetBSDF: Fresnel-coupled reflection/refraction, delta lobes, eta, InteriorList).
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
/**
 * Blender Cycles 4.4.3 ensure_valid_specular_reflection (intern/cycles/kernel/closure/bsdf_util.h, Apache-2.0):
 * Rotates a perturbed shading normal N toward the oriented geometric normal Ng just enough to guarantee
 * dot(reflect(-I, N), Ng) >= min(0.9 * dot(Ng, I), 0.01) using sign-selected single-root logic.
 * Returns N unchanged when the reflection vector already clears the geometric horizon.
 * Apply only to glossy/coat closures; diffuse closures keep the unbent shading normal.
 */
float3 ensureValidSpecularReflection(const float3 Ng, const float3 I, const float3 N)
{
    const float3 R = 2.f * dot(N, I) * N - I;
    const float threshold = min(0.9f * dot(Ng, I), 0.01f);
    if (dot(Ng, R) >= threshold) return N;
    const float NdotNg = dot(N, Ng);
    const float3 ortho = N - NdotNg * Ng;
    const float orthoLen2 = dot(ortho, ortho);
    if (orthoLen2 <= 1e-12f) return Ng;
    const float3 X = ortho * rsqrt(orthoLen2);
    const float Ix = dot(I, X);
    const float Iz = dot(I, Ng);
    const float Ix2 = Ix * Ix;
    const float Iz2 = Iz * Iz;
    const float a = Ix2 + Iz2;
    if (a <= 1e-12f) return Ng;
    const float b = sqrt(max(0.f, Ix2 * (a - threshold * threshold)));
    const float c = Iz * threshold + a;
    const float fac = 0.5f / a;
    const float Nz2 = Ix < 0.f ? fac * (c + b) : fac * (c - b);
    if (!(Nz2 > 1e-5f && Nz2 <= 1.f + 1e-5f)) return Ng;
    const float Nz = sqrt(saturate(Nz2));
    const float Nx = sqrt(max(0.f, 1.f - Nz * Nz));
    return normalize(Nx * X + Nz * Ng);
}

/** Unpolarised Fresnel reflectance of a dielectric interface with relative IoR eta (> 1) at cos(theta) (Walter 2007). */
[Differentiable]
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
[Differentiable]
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
        if (f0d >= 0.9999f)
        {
            dielectric = dielectricF0;
        }
        else
        {
            const float sf0 = sqrt(f0d);
            const float eta = (1.f + sf0) / (1.f - sf0);
            const float s = saturate((principledFresnelDielectric(c, eta) - f0d) / (1.f - f0d));
            dielectric = lerp(dielectricF0, float3(1.f), s);
        }
    }
    return metal + (1.f - m) * dielectric;
}

/** Belcour & Barla 2017 (SIGGRAPH 2017) / Khronos KHR_materials_iridescence / Cycles Principled Thin Film:
    CIE XYZ Gaussian sensitivity curves in Fourier space, converted to linear Rec.709 sRGB. */
float3 evalIridescenceSensitivity(const float opd, const float3 shift)
{
    const float phase = 2.f * M_PI * opd * 1e-9f;
    const float3 val = float3(5.4856e-13f, 4.4201e-13f, 5.2481e-13f);
    const float3 pos = float3(1.6810e+06f, 1.7953e+06f, 2.2084e+06f);
    const float3 var = float3(4.3278e+09f, 9.3046e+09f, 6.6121e+09f);
    float3 xyz = val * sqrt(2.f * M_PI * var) * cos(pos * phase + shift) * exp(-(phase * phase) * var);
    xyz.x += 9.7470e-14f * sqrt(2.f * M_PI * 4.5282e+09f) * cos(2.2399e+06f * phase + shift.x) * exp(-4.5282e+09f * (phase * phase));
    xyz /= 1.0685e-7f;
    const float3x3 kXyzToRec709 = float3x3(
         3.2404542f, -1.5371385f, -0.4985314f,
        -0.9692660f,  1.8760108f,  0.0415560f,
         0.0556434f, -0.2040259f,  1.0572252f
    );
    return mul(kXyzToRec709, xyz);
}

/** Thin-film Airy Fresnel reflectance (Belcour & Barla 2017 / KHR_materials_iridescence / Cycles 4.x Thin Film).
    \param[in] outsideIor Index of refraction of medium above film (1.0 air, or lerp(1.0, 1.5, coatWeight)).
    \param[in] eta2 Thin-film dielectric index of refraction (>= 1).
    \param[in] cosTheta1 Cosine of incident angle in outside medium.
    \param[in] thinFilmThickness Film thickness in nanometers (>= 0).
    \param[in] baseF0 Base layer normal-incidence reflectance (dielectric F0 or metal baseColor).
    \return Clamped [0, 1] spectral-integrated RGB Fresnel reflectance. */
float3 evalIridescenceFresnel(const float outsideIor, const float eta2, const float cosTheta1, const float thinFilmThickness, const float3 baseF0)
{
    const float c1 = saturate(cosTheta1);
    if (thinFilmThickness <= 0.f)
    {
        const float w = pow(1.f - c1, 5.f);
        return lerp(baseF0, float3(1.f), w);
    }
    const float iridIor = lerp(outsideIor, eta2, smoothstep(0.f, 0.03f, thinFilmThickness));
    const float etaRatio = outsideIor / max(iridIor, 1e-4f);
    const float sinTheta2Sq = (etaRatio * etaRatio) * (1.f - c1 * c1);
    const float cosTheta2Sq = 1.f - sinTheta2Sq;
    if (cosTheta2Sq < 0.f) return float3(1.f);
    const float cosTheta2 = sqrt(cosTheta2Sq);

    // First interface: outside -> thin film (exact dielectric Fresnel).
    const float R12 = principledFresnelDielectric(c1, iridIor / max(outsideIor, 1e-4f));
    const float T121 = 1.f - R12;
    const float phi12 = (iridIor < outsideIor) ? M_PI : 0.f;
    const float phi21 = M_PI - phi12;

    // Second interface: thin film -> base.
    const float3 sqrtF0 = sqrt(clamp(baseF0, float3(0.f), float3(0.9999f)));
    const float3 baseIor = (1.f + sqrtF0) / max(1.f - sqrtF0, float3(1e-4f));
    const float3 r1Ratio = (baseIor - iridIor) / (baseIor + iridIor);
    const float3 R1 = r1Ratio * r1Ratio;
    const float w2 = pow(1.f - cosTheta2, 5.f);
    const float3 R23 = lerp(R1, float3(1.f), w2);
    const float3 phi23 = float3(
        baseIor.x < iridIor ? M_PI : 0.f,
        baseIor.y < iridIor ? M_PI : 0.f,
        baseIor.z < iridIor ? M_PI : 0.f
    );

    // Optical path difference (nm) and Airy summation (orders m = 1, 2).
    const float opd = 2.f * iridIor * thinFilmThickness * cosTheta2;
    const float3 phi = float3(phi21) + phi23;
    const float3 R123 = clamp(R12 * R23, float3(1e-5f), float3(0.9999f));
    const float3 r123 = sqrt(R123);
    const float3 Rs = (T121 * T121) * R23 / (float3(1.f) - R123);
    float3 I = float3(R12) + Rs;
    float3 Cm = Rs - float3(T121);
    [unroll]
    for (int m = 1; m <= 2; ++m)
    {
        Cm *= r123;
        I += Cm * (2.f * evalIridescenceSensitivity(float(m) * opd, float(m) * phi));
    }
    return saturate(I);
}

/** KHR_materials_dispersion RGB indices of refraction: halfSpread = (ior - 1) * 0.025 * dispersion. */
float3 dispersionChannelIors(const float baseIor, const float dispersion)
{
    const float halfSpread = max(baseIor - 1.f, 0.f) * 0.025f * max(dispersion, 0.f);
    return float3(max(baseIor - halfSpread, 1.f), max(baseIor, 1.f), max(baseIor, 1.f) + halfSpread);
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
struct BSDFComponents : IDifferentiable
{
    float3 diffuse;  ///< Diffuse reflection and transmission, and the sheen.
    float3 specular; ///< Base specular reflection, specular transmission and the clearcoat.
};

/** Falcor's standard surface BSDF with the WebFalcor layers above (f * cos in every method).
 */
// Keep the already-FP16 volume coefficients packed inside the material instance.
struct StandardSurfaceData : IDifferentiable
{
    float3 diffuse;
    float3 specular;
    float roughness;
    float metallic;
    float eta;
    float3 transmission;
    float diffuseTransmission;
    float specularTransmission;
    no_diff uint scatterXAndAnisotropy;
    no_diff uint scatterYZ;
    no_diff bool hasEntryPointVolumeProperties;

    [Differentiable]
    __init(const DiffMaterialData diffData)
    {
        uint offset = 0;
        diffData.read(diffuse, offset);
        diffData.read(specular, offset);
        roughness = diffData.read(offset);
        metallic = diffData.read(offset);
        eta = diffData.read(offset);
        diffData.read(transmission, offset);
        diffuseTransmission = diffData.read(offset);
        specularTransmission = diffData.read(offset);
        scatterXAndAnisotropy = 0;
        scatterYZ = 0;
        hasEntryPointVolumeProperties = false;
    }

    float3 volumeScattering()
    {
        return float3(f16tof32(scatterXAndAnisotropy & 0xffff), f16tof32(scatterYZ & 0xffff),
                      f16tof32(scatterYZ >> 16));
    }

    float volumeAnisotropy() { return f16tof32(scatterXAndAnisotropy >> 16); }
};

struct StandardMaterialInstance : MaterialInstanceBase, IMaterialInstance
{
    ShadingFrame sf;            ///< Shading frame in world space.
    StandardSurfaceData data;      ///< BSDF parameters.
    float3 emission;            ///< Radiance emitted in the incident direction (wi).
    float4 transmissionSpecular; ///< glTF Fresnel color (RGB) and strength (A), independent of refraction IOR.
    float coatWeight;           ///< WebFalcor: clearcoat factor; 0 = no coat.
    float coatAlpha;            ///< WebFalcor: clearcoat GGX alpha (roughness^2, clamped to kMinGGXAlpha).
    float3 coatN;               ///< WebFalcor: clearcoat shading normal in world space (the isotropic coat lobe needs no
                                ///< tangent; storing N alone keeps the instance within FALCOR_MATERIAL_INSTANCE_SIZE).
    float3 sheenColor;          ///< WebFalcor: KHR_materials_sheen colour; 0 = no sheen.
    float sheenRoughness;       ///< WebFalcor: sheen roughness.
    float anisotropyStrength;   ///< WebFalcor: KHR_materials_anisotropy strength; 0 = isotropic.
    float2 anisotropyDirection; ///< WebFalcor: anisotropy direction in the base tangent plane.
    float iridescenceFactor;    ///< WebFalcor (A408): KHR_materials_iridescence factor; 0 = off.
    float iridescenceIor;       ///< WebFalcor (A408): thin-film IOR (>= 1).
    float iridescenceThickness; ///< WebFalcor (A408): thin-film thickness in nm.
    float dispersion;           ///< WebFalcor (A408): KHR_materials_dispersion (20 / Abbe number); 0 = off.
    StandardEnergyTerms energy; ///< WebFalcor (A211): energy terms at the view direction.

    __init(const ShadingFrame sf, const StandardSurfaceData data, const float3 emission, const float coatWeight, const float coatRoughness, const ShadingFrame coatFrame, const float3 sheenColor, const float sheenRoughness, const float anisotropyStrength, const float2 anisotropyDirection, const StandardEnergyTerms energy, const float iridescenceFactor = 0.f, const float iridescenceIor = 1.3f, const float iridescenceThickness = 0.f, const float dispersion = 0.f, const float4 transmissionSpecular = float4(1.f))
    {
        this.sf = sf;
        this.data = data;
        this.emission = emission;
        this.transmissionSpecular = transmissionSpecular;
        this.coatWeight = coatWeight;
        this.coatAlpha = max(coatRoughness * coatRoughness, kMinGGXAlpha);
        this.coatN = coatFrame.N;
        this.sheenColor = sheenColor;
        this.sheenRoughness = sheenRoughness;
        this.anisotropyStrength = anisotropyStrength;
        this.anisotropyDirection = anisotropyDirection;
        this.iridescenceFactor = iridescenceFactor;
        this.iridescenceIor = iridescenceIor;
        this.iridescenceThickness = iridescenceThickness;
        this.dispersion = dispersion;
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

    /// Fresnel of the base specular lobes at cos(theta_h) (Cycles Principled: metal Schlick, dielectric real-Fresnel shape,
    /// modulated by KHR_materials_iridescence thin-film Airy interference when SCENE_HAS_IRIDESCENCE is defined).
    float3 specularFresnel(const float cosThetaH)
    {
        const float3 baseF = principledSpecularFresnel(energy.specularMetallic, data.specular, energy.specularDielectricF0, cosThetaH);
#ifdef SCENE_HAS_IRIDESCENCE
        if (iridescenceFactor > 0.f)
        {
            const float m = saturate(energy.specularMetallic);
            const float outsideIor = lerp(1.f, 1.5f, coatWeight);
            float3 iridD = float3(0.f);
            if (m < 1.f)
                iridD = evalIridescenceFresnel(outsideIor, iridescenceIor, cosThetaH, iridescenceThickness, energy.specularDielectricF0);
            float3 iridM = float3(0.f);
            if (m > 0.f)
            {
                const float3 metalBase = saturate((data.specular - (1.f - m) * energy.specularDielectricF0) / max(m, 1e-6f));
                iridM = evalIridescenceFresnel(outsideIor, iridescenceIor, cosThetaH, iridescenceThickness, metalBase);
            }
            return lerp(baseF, m * iridM + (1.f - m) * iridD, iridescenceFactor);
        }
#endif
        return baseF;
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

    /// A440: keep the physical IOR and upstream sampling PDF. Reweight the sampled Fresnel
    /// event to honor KHR_materials_specular. RGB scales F0, strength scales the entire
    /// Fresnel curve, and transmission takes the complement of the largest reflected channel.
    [Differentiable]
    float3 transmissionFresnelRatio(const float eta, const float cosTheta, const bool reflection, const bool sheet)
    {
        if (all(transmissionSpecular == float4(1.f))) return float3(1.f);
        float F = evalFresnelDielectric(eta, cosTheta);
        // Keep total internal reflection: a transmitted direction does not exist.
        if (F >= 1.f) return float3(1.f);

        const float r = (eta - 1.f) / (eta + 1.f);
        const float f0 = r * r;
        const float grazing = f0 < 0.9999f ? saturate((F - f0) / (1.f - f0)) : 0.f;
        float3 scaled = saturate(transmissionSpecular.a)
            * lerp(saturate(f0 * transmissionSpecular.rgb), float3(1.f), grazing);
        if (sheet)
        {
            F = 2.f * F / (1.f + F);
            scaled = 2.f * scaled / (1.f + scaled);
        }
        if (reflection) return F > 0.f ? scaled / F : float3(1.f);
        return (1.f - max(scaled.x, max(scaled.y, scaled.z))) / (1.f - F);
    }

    [Differentiable]
    float3 evalTransmissionLobe<S : ISampleGenerator>(const SpecularMicrofacetBSDF lobe,
        const float3 wi, const float3 wo, inout S sg)
    {
        const float3 result = lobe.eval(wi, wo, sg, BSDFContext());
        if (all(transmissionSpecular == float4(1.f)) || !any(result > 0.f)) return result;
        const bool reflection = wo.z > 0.f;
        const float3 h = normalize(wo + wi * (reflection ? 1.f : lobe.eta));
        return result * transmissionFresnelRatio(lobe.eta, dot(wi, h) * sign(h.z), reflection, false);
    }

    /// A186: upstream's specular transmission lobe (rough interfaces with eta 1 become delta).
    SpecularMicrofacetBSDF specularTransmissionLobeWithEta(const ShadingData sd, const float eta)
    {
        SpecularMicrofacetBSDF lobe;
        lobe.transmissionAlbedo = transmissionAlbedo(sd);
        lobe.alpha = eta == 1.f ? 0.f : baseAlpha();
        lobe.eta = eta;
        lobe.activeLobes = sd.mtl.getActiveLobes();
        return lobe;
    }

    SpecularMicrofacetBSDF specularTransmissionLobe(const ShadingData sd)
    {
        return specularTransmissionLobeWithEta(sd, data.eta);
    }

#ifdef SCENE_HAS_DISPERSION
    bool hasDispersion(const ShadingData sd)
    {
        return dispersion > 0.f && !sd.mtl.isThinSurface();
    }

    float3 dispersionEtas(const ShadingData sd)
    {
        const float baseIor = max(float(sd.mtl.getIoR()), 1.f);
        const float3 iors = dispersionChannelIors(baseIor, dispersion);
        return sd.frontFacing ? (float3(sd.IoR) / iors) : (iors / max(sd.IoR, 1e-4f));
    }
#else
    bool hasDispersion(const ShadingData sd) { return false; }
#endif

    /// Samples the specular transmission lobe. A thin smooth dielectric (A217) is a parallel-sided sheet: summing the
    /// internal reflections gives R_sheet = 2 R / (1 + R) for each interface crossing (TIR limit one), both sides enter
    /// the sheet from the surrounding medium, and the transmitted ray keeps its direction. When KHR_materials_dispersion
    /// is active on a non-thin transmissive material, one RGB channel is sampled uniformly (3x weight on delta paths,
    /// combined mixture pdf on rough paths). Everything else is upstream's lobe.
    bool sampleSpecularTransmission<S : ISampleGenerator>(const ShadingData sd, const float3 wi, out float3 wo, out float pdf,
        out float3 weight, out uint lobeType, inout S sg)
    {
#ifdef SCENE_HAS_DISPERSION
        if (hasDispersion(sd))
        {
            const uint ch = min(uint(sampleNext1D(sg) * 3.f), 2u);
            const float3 etas = dispersionEtas(sd);
            SpecularMicrofacetBSDF lobe = specularTransmissionLobeWithEta(sd, etas[ch]);
            if (!lobe.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext())) return false;
            if ((lobeType & (uint)LobeType::Delta) != 0)
            {
                const float3 channelMask = float3(ch == 0u ? 3.f : 0.f, ch == 1u ? 3.f : 0.f, ch == 2u ? 3.f : 0.f);
                weight *= channelMask * transmissionFresnelRatio(etas[ch], wi.z, wo.z > 0.f, false);
            }
            return true;
        }
#endif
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
            weight *= transmissionFresnelRatio(eta, wi.z, reflectSample, true);
            return true;
        }
        if (!lobe.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext())) return false;
        if ((lobeType & (uint)LobeType::Delta) != 0)
            weight *= transmissionFresnelRatio(lobe.eta, wi.z, wo.z > 0.f, false);
        return true;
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
    float specularReflectionScale() { return transmissionSpecular.a > 0.f ? 1.f : data.metallic; }
    float specularReflectionWeight() { return (1.f - data.specularTransmission) * specularReflectionScale(); }
    float diffuseReflectionWeight() { return (1.f - data.specularTransmission) * (1.f - data.diffuseTransmission) * energy.diffuseLayerWeight; }
    float diffuseTransmissionWeight() { return (1.f - data.specularTransmission) * data.diffuseTransmission * energy.diffuseLayerWeight; }
    float specularTransmissionWeight() { return data.specularTransmission; }

    /// Glossy shading frame: applies Cycles 4.4.3 ensure_valid_specular_reflection to sf.N while preserving sf.T
    /// (for anisotropy) and leaving the diffuse shading frame sf untouched.
    ShadingFrame specularFrame(const ShadingData sd)
    {
        const float3 validN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, sf.N);
        if (all(validN == sf.N)) return sf;
        ShadingFrame f;
        f.N = validN;
        const float3 projT = sf.T - validN * dot(validN, sf.T);
        const float projLen2 = dot(projT, projT);
        if (projLen2 > 1e-8f)
        {
            f.T = projT * rsqrt(projLen2);
            const float handedness = dot(cross(sf.N, sf.T), sf.B) < 0.f ? -1.f : 1.f;
            f.B = cross(f.N, f.T) * handedness;
            return f;
        }
        const float sgn = validN.z >= 0.f ? 1.f : -1.f;
        const float a = -1.f / (sgn + validN.z);
        const float b = validN.x * validN.y * a;
        f.T = float3(1.f + sgn * validN.x * validN.x * a, sgn * b, -sgn * validN.x);
        f.B = float3(b, sgn + validN.y * validN.y * a, -validN.y);
        return f;
    }

    /// The clearcoat and sheen contributions (constants for the differentiable evaluation, see evalLayered).
    float coatTerm(const ShadingData sd, const float3 woWorld) { return coatWeight * evalCoatLobe(coatFrame().toLocal(sd.V), coatFrame().toLocal(woWorld)); }
    float3 sheenTerm(const ShadingData sd, const float3 wi, const float3 wo) { return sheenWeight(sd) * evalSheenLobe(wi, wo); }

    /// The full BSDF for base parameters d, split into diffuse and specular parts, for local directions (both in the base
    /// frame). A211 phase 4: this one function is both the forward evaluation (d = the instance's data) and the
    /// differentiable one (evalAD passes the differentiable parameters): the analytic base lobes are differentiated; the
    /// table-derived terms (energy: multiscatter, layer weights, Fresnel F0 / metallic, coat and sheen albedos) and the
    /// clearcoat / sheen / anisotropic lobes are constants (no_diff), so they carry no gradient.
    [Differentiable]
    static BSDFComponents evalLayered<S : ISampleGenerator>(const StandardMaterialInstance mi, const StandardSurfaceData d, const float3 multiscatter, const float diffuseLayerWeight, const float specularMetallic, const float3 dielectricF0, const ShadingData sd, const float3 wi, const float3 wo, const float3 wiSpec, const float3 woSpec, const float3 woWorld, const bool sameGeomHemi, const bool oppGeomHemi, inout S sg)
    {
        BSDFComponents c;
        c.diffuse = float3(0.f);
        c.specular = float3(0.f);
        const uint active = no_diff sd.mtl.getActiveLobes();
        const float specTrans = d.specularTransmission;
        const float diffTrans = d.diffuseTransmission;
        const float alphaSq = d.roughness * d.roughness;
        const float alpha = alphaSq < kDeltaGGXAlpha ? 0.f : alphaSq;
        const float3 tAlbedo = (no_diff sd.mtl.isThinSurface()) ? d.transmission : sqrt(d.transmission);

        // Base: metallic + dielectric specular (multiscatter, in the glossy frame), diffuse under the dielectric layer (in the
        // diffuse frame), specular transmission. Cycles 4.4.3 conventions as in main: glossy lobes use the
        // ensure_valid_specular_reflection frame (wiSpec / woSpec), diffuse is evaluated on the geometric hemisphere.
        const float wSpecular = (1.f - specTrans) * no_diff mi.specularReflectionScale();
        if (sameGeomHemi && wSpecular > 0.f && wiSpec.z >= kMinCosTheta && woSpec.z >= kMinCosTheta && (active & (uint)LobeType::SpecularReflection) != 0)
        {
            float3 spec;
            if (no_diff mi.hasAnisotropy())
            {
                spec = no_diff mi.evalAnisotropicLobe(wiSpec, woSpec);
            }
            else
            {
                SpecularMicrofacetBRDF lobe;
                lobe.albedo = float3(1.f);
                lobe.alpha = alpha;
                lobe.activeLobes = active;
                const float3 h = normalize(wiSpec + woSpec);
#if defined(SCENE_HAS_IRIDESCENCE)
                // Thin-film Fresnel is a constant of the differentiable evaluation.
                const float3 F = mi.iridescenceFactor > 0.f ? no_diff mi.specularFresnel(dot(wiSpec, h)) : principledSpecularFresnel(specularMetallic, d.specular, dielectricF0, dot(wiSpec, h));
#else
                const float3 F = principledSpecularFresnel(specularMetallic, d.specular, dielectricF0, dot(wiSpec, h));
#endif
                spec = lobe.eval(wiSpec, woSpec, sg, BSDFContext()) * F;
            }
            c.specular += wSpecular * multiscatter * spec;
        }
        const float wDiffuse = (1.f - specTrans) * (1.f - diffTrans) * diffuseLayerWeight;
        if (sameGeomHemi && wDiffuse > 0.f && wo.z >= kMinCosTheta && (active & (uint)LobeType::DiffuseReflection) != 0)
        {
            c.diffuse += wDiffuse * d.diffuse * (wo.z * M_1_PI);
        }
        const float wDiffuseTransmission = (1.f - specTrans) * diffTrans * diffuseLayerWeight;
        if (oppGeomHemi && wDiffuseTransmission > 0.f && wi.z >= kMinCosTheta && wo.z <= -kMinCosTheta && (active & (uint)LobeType::DiffuseTransmission) != 0)
        {
            LambertDiffuseBTDF lobe;
            lobe.albedo = tAlbedo;
            c.diffuse += wDiffuseTransmission * lobe.eval(wi, wo, sg, BSDFContext());
        }
        if (((sameGeomHemi && wi.z > 0.f && wo.z > 0.f) || (oppGeomHemi && wi.z * wo.z < 0.f)) && specTrans > 0.f && (active & kSpecularTransmissionLobes) != 0)
        {
#ifdef SCENE_HAS_DISPERSION
            if (no_diff mi.hasDispersion(sd))
            {
                // Dispersive transmission: per-channel IoR, a constant of the differentiable evaluation.
                c.specular += specTrans * no_diff mi.evalDispersionTransmission(sd, wi, wo, sg);
            }
            else
#endif
            {
                SpecularMicrofacetBSDF lobe;
                lobe.transmissionAlbedo = tAlbedo;
                lobe.alpha = d.eta == 1.f ? 0.f : alpha;
                lobe.eta = d.eta;
                lobe.activeLobes = active;
                c.specular += specTrans * mi.evalTransmissionLobe(lobe, wi, wo, sg);
            }
        }

        // Clearcoat over the base (constants: the coat parameters are not differentiable).
        if (no_diff mi.hasCoat(sd))
        {
            const float t = no_diff mi.coatLayerWeight(sd);
            const float coat = no_diff mi.coatTerm(sd, woWorld);
            c.diffuse *= t;
            c.specular = c.specular * t + (sameGeomHemi ? coat : 0.f);
        }
        // Sheen over coat and base.
        if (no_diff mi.hasSheen(sd))
        {
            const float t = no_diff mi.sheenLayerWeight(sd);
            const float3 sheen = no_diff mi.sheenTerm(sd, wi, wo);
            c.diffuse = c.diffuse * t + (sameGeomHemi ? sheen : float3(0.f));
            c.specular *= t;
        }
        return c;
    }

#ifdef SCENE_HAS_DISPERSION
    /// The dispersive specular transmission f * cos (per-channel IoR, see hasDispersion).
    float3 evalDispersionTransmission<S : ISampleGenerator>(const ShadingData sd, const float3 wi, const float3 wo, inout S sg)
    {
        const float3 etas = dispersionEtas(sd);
        return float3(
            evalTransmissionLobe(specularTransmissionLobeWithEta(sd, etas.x), wi, wo, sg).x,
            evalTransmissionLobe(specularTransmissionLobeWithEta(sd, etas.y), wi, wo, sg).y,
            evalTransmissionLobe(specularTransmissionLobeWithEta(sd, etas.z), wi, wo, sg).z
        );
    }
#endif

    /// The full BSDF of the instance's own parameters (the forward evaluation).
    BSDFComponents evalLocal<S : ISampleGenerator>(const ShadingData sd, const float3 wi, const float3 wo, const float3 wiSpec, const float3 woSpec, const float3 woWorld, const bool sameGeomHemi, const bool oppGeomHemi, inout S sg)
    {
        return evalLayered(this, data, energy.specularMultiscatter, energy.diffuseLayerWeight, energy.specularMetallic, energy.specularDielectricF0, sd, wi, wo, wiSpec, woSpec, woWorld, sameGeomHemi, oppGeomHemi, sg);
    }

    /// WebFalcor (A211): the BSDF split into diffuse and specular parts; eval() returns their sum.
    BSDFComponents evalComponents<S : ISampleGenerator>(const ShadingData sd, const float3 wo, inout S sg)
    {
        const float geomSign = dot(sd.V, sd.faceN) * dot(wo, sd.faceN);
        const bool sameGeomHemi = geomSign > 0.f;
        const bool oppGeomHemi = geomSign < 0.f;
        if (!sameGeomHemi && !oppGeomHemi)
        {
            BSDFComponents zero;
            zero.diffuse = float3(0.f);
            zero.specular = float3(0.f);
            return zero;
        }
        const float3 wiLocal = sf.toLocal(sd.V);
        const float3 woLocal = sf.toLocal(wo);
        const ShadingFrame specSf = specularFrame(sd);
        const float3 wiSpec = specSf.toLocal(sd.V);
        const float3 woSpec = specSf.toLocal(wo);
        return evalLocal(sd, wiLocal, woLocal, wiSpec, woSpec, wo, sameGeomHemi, oppGeomHemi, sg);
    }

    float3 eval<S : ISampleGenerator>(const ShadingData sd, const float3 wo, inout S sg)
    {
        const BSDFComponents c = evalComponents(sd, wo, sg);
        return c.diffuse + c.specular;
    }

    /// A211 phase 4: the same layered Principled v2 BSDF as eval() (evalLayered), differentiated with respect to the
    /// material parameters in diffData (base colour, metallic, roughness, specular, IoR, transmissions). The table
    /// energy terms and the coat / sheen / anisotropy lobes are constants. The primal value equals eval().
    [Differentiable]
    float3 evalAD<S : ISampleGenerator>(const DiffMaterialData diffData, const ShadingData sd, const float3 wo, inout S sg)
    {
        const float3 wiLocal = diffData.sf.toLocal(sd.V);
        const float3 woLocal = diffData.sf.toLocal(wo);

        // The same geometric-hemisphere split and glossy frame as evalComponents, so the primal equals eval().
        const float geomSign = dot(sd.V, sd.faceN) * dot(wo, sd.faceN);
        const bool sameGeomHemi = geomSign > 0.f;
        const bool oppGeomHemi = geomSign < 0.f;
        if (!sameGeomHemi && !oppGeomHemi) return float3(0.f);
        const ShadingFrame specSf = no_diff specularFrame(sd);
        const float3 wiSpec = specSf.toLocal(sd.V);
        const float3 woSpec = specSf.toLocal(wo);

        const StandardSurfaceData dataAD = StandardSurfaceData(diffData);
        uint offset = 14;
        const float3 multiscatter = diffData.read<3>(offset);
        const float diffuseLayerWeight = diffData.read(offset);
        const float specularMetallic = diffData.read(offset);
        const float f0AD = diffData.read(offset);
        // The dielectric F0 (colour from KHR_materials_specular) scaled to the differentiable IoR-derived value.
        const float f0Max = max(energy.specularDielectricF0.r, max(energy.specularDielectricF0.g, energy.specularDielectricF0.b));
        const float3 dielectricF0 = f0Max > 0.f ? (energy.specularDielectricF0 / f0Max) * f0AD : energy.specularDielectricF0;
        const BSDFComponents c = evalLayered(this, dataAD, multiscatter, diffuseLayerWeight, specularMetallic, dielectricF0, sd, wiLocal, woLocal, wiSpec, woSpec, wo, sameGeomHemi, oppGeomHemi, sg);
        return c.diffuse + c.specular;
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
    float evalMixturePdf(const ShadingData sd, const float3 wi, const float3 wo, const float3 wiSpec, const float3 woSpec, const float3 woWorld, const bool sameGeomHemi, const bool oppGeomHemi, const float p[6])
    {
        float pdf = 0.f;
        if (sameGeomHemi && p[0] > 0.f) pdf += p[0] * evalSheenLobe(wi, wo);
        if (sameGeomHemi && p[1] > 0.f) pdf += p[1] * evalCoatPdf(coatFrame().toLocal(sd.V), coatFrame().toLocal(woWorld));
        if (sameGeomHemi && p[2] > 0.f) pdf += p[2] * evalSpecularLobePdf(sd, wiSpec, woSpec);
        if (sameGeomHemi && p[3] > 0.f && wo.z > 0.f) pdf += p[3] * wo.z * M_1_PI;
        if (oppGeomHemi && p[4] > 0.f && wi.z > 0.f && wo.z < 0.f) pdf += p[4] * -wo.z * M_1_PI;
        if (((sameGeomHemi && wi.z > 0.f && wo.z > 0.f) || (oppGeomHemi && wi.z * wo.z < 0.f)) && p[5] > 0.f)
        {
#ifdef SCENE_HAS_DISPERSION
            if (hasDispersion(sd))
            {
                const float3 etas = dispersionEtas(sd);
                const float pdfDisp = (
                    specularTransmissionLobeWithEta(sd, etas.x).evalPdf(wi, wo, BSDFContext()) +
                    specularTransmissionLobeWithEta(sd, etas.y).evalPdf(wi, wo, BSDFContext()) +
                    specularTransmissionLobeWithEta(sd, etas.z).evalPdf(wi, wo, BSDFContext())
                ) * (1.f / 3.f);
                pdf += p[5] * pdfDisp;
            }
            else
#endif
            pdf += p[5] * specularTransmissionLobe(sd).evalPdf(wi, wo, BSDFContext());
        }
        return pdf;
    }

    bool sample<S : ISampleGenerator>(const ShadingData sd, inout S sg, out BSDFSample result, bool useImportanceSampling = true)
    {
        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = {};

        if (!useImportanceSampling)
        {
            return sampleReference(sd, wiLocal, result.wo, result.pdf, result.weight, result.lobeType, sg);
        }

        const ShadingFrame specSf = specularFrame(sd);
        const float3 wiSpec = specSf.toLocal(sd.V);

        float p[6];
        selectionProbabilities(sd, wiLocal, p);
        const float u = sampleNext1D(sg);
        const float layers = sheenLayerWeight(sd) * coatLayerWeight(sd);

        if (u < p[0])
        {
            // Sheen (LTC). Set lobeType before early returns so NRD primary-hit classification
            // (PathTracer.slang:547 "Ignore valid on purpose") keeps rejected rays out of Residual.
            result.lobeType = (uint)LobeType::DiffuseReflection;
            if (wiLocal.z < kMinCosTheta) return false;
            woLocal = sampleSheenLobe(wiLocal, sampleNext2D(sg));
            if (woLocal.z <= 0.f) return false;
            result.wo = sf.fromLocal(woLocal);
        }
        else if (u < p[0] + p[1])
        {
            // Clearcoat (VNDF in the coat frame).
            result.lobeType = (uint)LobeType::SpecularReflection;
            const ShadingFrame cf = coatFrame();
            const float3 wiC = cf.toLocal(sd.V);
            if (wiC.z < kMinCosTheta) return false;
            float pdfH;
            const float3 h = sampleGGX_VNDF(coatAlpha, wiC, sampleNext2D(sg), pdfH);
            const float3 woC = reflect(-wiC, h);
            if (woC.z < kMinCosTheta) return false;
            result.wo = cf.fromLocal(woC);
        }
        else if (u < p[0] + p[1] + p[2])
        {
            // Base specular reflection (metal + dielectric, in specSf).
            result.lobeType = (uint)LobeType::SpecularReflection;
            float3 woSpec = {};
            if (hasAnisotropy())
            {
                if (wiSpec.z < kMinCosTheta) return false;
                const AnisotropicGGX ndf = AnisotropicGGX(anisotropicAlpha());
                const float3 h = fromAnisotropyFrame(ndf.sample(toAnisotropyFrame(wiSpec), sg));
                woSpec = reflect(-wiSpec, h);
                if (woSpec.z < kMinCosTheta) return false;
                result.wo = specSf.fromLocal(woSpec);
            }
            else
            {
                float lobePdf;
                float3 lobeWeight;
                uint lobeType;
                if (!specularReflectionLobe(sd).sample(wiSpec, woSpec, lobePdf, lobeWeight, lobeType, sg, BSDFContext())) return false;
                result.wo = specSf.fromLocal(woSpec);
                result.lobeType = lobeType;
                if ((lobeType & (uint)LobeType::Delta) != 0)
                {
                    result.pdf = 0.f;
                    result.weight = layers * specularReflectionWeight() * energy.specularMultiscatter * lobeWeight * specularFresnel(wiSpec.z) / p[2];
                    return (dot(sd.V, sd.faceN) * dot(result.wo, sd.faceN) > 0.f) && (wiSpec.z > 0.f && woSpec.z > 0.f);
                }
            }
        }
        else if (u < p[0] + p[1] + p[2] + p[3])
        {
            // Base diffuse reflection (cosine).
            result.lobeType = (uint)LobeType::DiffuseReflection;
            float pdfCosine;
            woLocal = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdfCosine);
            result.wo = sf.fromLocal(woLocal);
        }
        else if (u < p[0] + p[1] + p[2] + p[3] + p[4])
        {
            // Base diffuse transmission (cosine, lower hemisphere).
            result.lobeType = (uint)LobeType::DiffuseTransmission;
            if (wiLocal.z < kMinCosTheta) return false;
            float pdfCosine;
            woLocal = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdfCosine);
            woLocal.z = -woLocal.z;
            result.wo = sf.fromLocal(woLocal);
        }
        else if (p[5] > 0.f)
        {
            // A186: upstream's specular transmission lobe (Fresnel-coupled reflection/refraction, delta lobes).
            result.lobeType = (uint)LobeType::SpecularTransmission;
            float lobePdf;
            float3 lobeWeight;
            uint lobeType;
            if (!sampleSpecularTransmission(sd, wiLocal, woLocal, lobePdf, lobeWeight, lobeType, sg)) return false;
            result.wo = sf.fromLocal(woLocal);
            result.lobeType = lobeType;
            if ((lobeType & (uint)LobeType::Delta) != 0)
            {
                result.pdf = 0.f;
                result.weight = layers * specularTransmissionWeight() * lobeWeight / p[5];
                return isValidHemisphereReflectionOrTransmission(sd, sf, wiLocal, woLocal, result.wo);
            }
        }
        else
        {
            return false;
        }

        const float geomSign = dot(sd.V, sd.faceN) * dot(result.wo, sd.faceN);
        const bool sameGeomHemi = geomSign > 0.f;
        const bool oppGeomHemi = geomSign < 0.f;
        const bool isTransmission = (result.lobeType & (uint)LobeType::Transmission) != 0;
        if (isTransmission ? !oppGeomHemi : !sameGeomHemi) return false;
        woLocal = sf.toLocal(result.wo);
        const float3 woSpec = specSf.toLocal(result.wo);
        result.pdf = evalMixturePdf(sd, wiLocal, woLocal, wiSpec, woSpec, result.wo, sameGeomHemi, oppGeomHemi, p);
        if (!(result.pdf > 0.f)) return false;
        const BSDFComponents c = evalLocal(sd, wiLocal, woLocal, wiSpec, woSpec, result.wo, sameGeomHemi, oppGeomHemi, sg);
        result.weight = (c.diffuse + c.specular) / result.pdf;
        return true;
    }

    float evalPdf(const ShadingData sd, const float3 wo, bool useImportanceSampling = true)
    {
        const float geomSign = dot(sd.V, sd.faceN) * dot(wo, sd.faceN);
        const bool sameGeomHemi = geomSign > 0.f;
        const bool oppGeomHemi = geomSign < 0.f;
        if (!sameGeomHemi && !oppGeomHemi) return 0.f;

        float3 wiLocal = sf.toLocal(sd.V);
        float3 woLocal = sf.toLocal(wo);

        if (!useImportanceSampling)
        {
            return evalPdfReference(sd, wo);
        }
        const ShadingFrame specSf = specularFrame(sd);
        const float3 wiSpec = specSf.toLocal(sd.V);
        const float3 woSpec = specSf.toLocal(wo);
        float p[6];
        selectionProbabilities(sd, wiLocal, p);
        return evalMixturePdf(sd, wiLocal, woLocal, wiSpec, woSpec, wo, sameGeomHemi, oppGeomHemi, p);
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
        p.specularReflectance = data.specular * specularReflectionScale();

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
        const float3 scattering = data.volumeScattering();
        if (any(scattering))
        {
            // Convert color to sigmaA. See MxLayeredMaterialInstance fro details
            const float g = data.volumeAnisotropy();
            const float3 c = data.diffuse;
            const float3 s = 4.09712f + 4.20863f*c - sqrt(9.59217f + 41.6808f * c + 17.7126 * c * c);
            const float3 alpha = (1.f - s*s) / (1.f - g * s*s);

            result.sigmaA = select(alpha > 0.f, (1.f - alpha) * scattering / alpha, 0.f);
        }
        else
            result.sigmaA = 0.f;

        result.sigmaS = scattering;
        result.phaseFunction = NullPhaseFunction(); // g is taken from the volume and set in InternalPathTracer
        return result;

    }

    // Additional functions

    /// Orthonormal frame around the oriented geometric face normal (Duff et al. 2017 branchless basis).
    ShadingFrame geometricFrame(const ShadingData sd)
    {
        const float3 n = sd.getOrientedFaceNormal();
        const float sgn = n.z >= 0.f ? 1.f : -1.f;
        const float a = -1.f / (sgn + n.z);
        const float b = n.x * n.y * a;
        ShadingFrame f;
        f.N = n;
        f.T = float3(1.f + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
        f.B = float3(b, sgn + n.y * n.y * a, -n.y);
        return f;
    }

    /** Reference implementation that uses cosine-weighted sampling over the oriented geometric hemisphere
        (MinimalPathTracer useImportanceSampling=false); covers every direction visible to sf, specSf, and coatFrame.
    */
    bool sampleReference<S : ISampleGenerator>(const ShadingData sd, const float3 wi, out float3 woWorld, out float pdf, out float3 weight, out uint lobeType, inout S sg)
    {
        woWorld = {};
        weight = {};
        lobeType = {};

        const bool isTransmissive = (getLobeTypes(sd) & (uint)LobeType::Transmission) != 0;
        const ShadingFrame gf = geometricFrame(sd);
        float3 woGeom = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdf); // pdf = cos(theta_g) / pi

        if (isTransmissive)
        {
            if (sampleNext1D(sg) < 0.5f)
            {
                woGeom.z = -woGeom.z;
            }
            pdf *= 0.5f;
            if (abs(woGeom.z) < kMinCosTheta || pdf <= 0.f) return false;
        }
        else
        {
            if (woGeom.z < kMinCosTheta || pdf <= 0.f) return false;
        }

        woWorld = gf.fromLocal(woGeom);
        const bool sameGeomHemi = woGeom.z > 0.f;
        const bool oppGeomHemi = woGeom.z < 0.f;
        const float3 woLocal = sf.toLocal(woWorld);
        const ShadingFrame specSf = specularFrame(sd);
        const BSDFComponents c = evalLocal(sd, wi, woLocal, specSf.toLocal(sd.V), specSf.toLocal(woWorld), woWorld, sameGeomHemi, oppGeomHemi, sg);
        weight = (c.diffuse + c.specular) / pdf;
        lobeType = (uint)(sameGeomHemi ? LobeType::DiffuseReflection : LobeType::DiffuseTransmission);

        return true;
    }

    /** Evaluates the directional pdf for sampling the given world direction using the reference implementation. */
    float evalPdfReference(const ShadingData sd, const float3 woWorld)
    {
        const bool isTransmissive = (getLobeTypes(sd) & (uint)LobeType::Transmission) != 0;
        const float cosG = dot(woWorld, sd.getOrientedFaceNormal());

        if (isTransmissive)
        {
            if (abs(cosG) < kMinCosTheta) return 0.f;
            return 0.5f * abs(cosG) * M_1_PI;
        }
        else
        {
            if (cosG < kMinCosTheta) return 0.f;
            return cosG * M_1_PI;
        }
    }

};
