/**
 * StyleShade: deferred re-shading with a per-material style table (see StyleShade.ts).
 *
 * Per pixel the V-buffer hit is turned into ShadingData (same material stack as DeferredLighting), then two results are
 * computed in one light loop:
 *  - ref    : DeferredLighting's LambertGGX model (Lambert diffuse + GGX specular per analytic light, SH9 sky diffuse,
 *             env-map specular, emission), with the visibility input applied to the shadowed light;
 *  - styled : the same terms with the material's style record applied (diffuse model, hemisphere ambient, flat-albedo
 *             mix, specular shape, specular scale).
 * Output = styleMix == 0 ? ref : lerp(ref, styled, styleMix). Background pixels and emission are never styled.
 *
 * Style record (kRecordSize float4 per record, record 0 = default for every material without its own record):
 *  r0 = (diffuseModel, wrap, minnaertK, specModel)    diffuseModel 0 lambert | 1 wrap | 2 halfLambert | 3 minnaert
 *                                                      specModel    0 ggx | 1 blinn | 2 hardSpec
 *  r1 = (skyColor.rgb, hemiMix)                        hemisphere ambient: lerp(ground, sky, 0.5 N.y + 0.5) * albedo
 *  r2 = (groundColor.rgb, flatMix)                     diffuse = lerp(shaded diffuse, albedo, flatMix)
 *  r3 = (shininess, hardThreshold, hardSoftness, specScale)
 *  r4 = (materialId or -1, 0, 0, 0)
 * The highlight shaping (hardSpec) acts on the specular lobe only: one smooth threshold, never a lit/shadow band.
 *
 * Formulas (textbook; no code copied): wrap lighting max((N.L + w) / (1 + w), 0) (GPU Gems 1, ch. 16); half-Lambert
 * (0.5 N.L + 0.5)^2 (Valve, Mitchell et al. 2006); Minnaert (N.L)^k (N.V)^(k-1) (Minnaert 1941); normalized
 * Blinn-Phong (n + 8) / (8 pi) (N.H)^n.
 *
 * Host defines: USE_ANALYTIC_LIGHTS / USE_ENV_LIGHT / USE_ENV_BACKGROUND / USE_EMISSIVE (0/1),
 *               ENV_SPEC_OCCLUSION (0/1: env specular dropped where the reflection ray hits geometry, as DeferredLighting),
 *               is_valid_gViewW, is_valid_gVisibility, is_valid_gMaterialId, is_valid_gDiffuse, is_valid_gSpecular.
 */
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
#include "RenderPasses/RasterLighting/SkyEnvironment.slangh"
#if SAMPLED_SKY_GGX
import Scene.RaytracingInline;
import WebFalcor.Scene.BoundedRayOrigin;
import Utils.Geometry.GeometryHelpers;
#endif
import Utils.Math.MathHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Materials.StandardMaterialInstance;
import Rendering.Lights.LightHelpers;

#define is_valid(name) (is_valid_##name != 0)
static const uint kRecordSize = 5;

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;
#endif

cbuffer CB
{
    uint gSkySpecularSamples;
    uint gSkySpecularSeed;
    uint gSkyUnitVisibility;
    uint2 gFrameDim;
    int gShadowLightIndex;    ///< Analytic light the visibility input belongs to (-1: none).
    uint gRecordCount;        ///< Number of records (>= 1; record 0 = default).
    float gStyleMix;          ///< 0 = DeferredLighting LambertGGX result, 1 = fully styled.
    float gEnvSpecLodScale;   ///< Env map lod = roughness * scale.
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gViewW;          // optional
Texture2D<float4> gVisibility;     // optional: visibility of the shadowed light in r
Texture2D<float4> gMaterialId;     // optional: StyleAovs.materialId (raw id in g, alpha 0 = background)
#ifdef SKY_INDIRECT_INPUT
Texture2D<float4> gSkyIndirect;    // SkyVisibility.skyIndirect (.rgb = irradianceVisible + bounce, .a = visibility)
#endif
StructuredBuffer<float4> gStyles;  // gRecordCount * kRecordSize
#ifdef USE_CSM_BUFFER
StructuredBuffer<float4> gCascadeData; // 20 x float4 packed by CascadedShadowMap.cascadeData
#endif

RWTexture2D<float4> gOutputColor;
RWTexture2D<float4> gDiffuse;      // optional: styled diffuse radiance (analytic + ambient)
RWTexture2D<float4> gSpecular;     // optional: styled specular radiance (analytic + env)

// ---------------------------------------------------------------------------
// Reference model (identical to DeferredLighting's BRDF_MODEL 1: the material BSDF for direct light)

#include "RenderPasses/RasterLighting/SelectedSkySH.slangh"
float3 shIrradiance(float3 n) { return selectedSkyIrradiance(n); }


// ---------------------------------------------------------------------------
// Styled model

struct StyleRecord
{
    uint diffuseModel;
    float wrap;
    float minnaertK;
    uint specModel;
    float3 sky;
    float hemiMix;
    float3 ground;
    float flatMix;
    float shininess;
    float hardThreshold;
    float hardSoftness;
    float specScale;
};

StyleRecord loadRecord(uint r)
{
    const float4 r0 = gStyles[r * kRecordSize + 0];
    const float4 r1 = gStyles[r * kRecordSize + 1];
    const float4 r2 = gStyles[r * kRecordSize + 2];
    const float4 r3 = gStyles[r * kRecordSize + 3];
    StyleRecord s;
    s.diffuseModel = uint(r0.x);
    s.wrap = r0.y;
    s.minnaertK = r0.z;
    s.specModel = uint(r0.w);
    s.sky = r1.rgb;
    s.hemiMix = r1.w;
    s.ground = r2.rgb;
    s.flatMix = r2.w;
    s.shininess = r3.x;
    s.hardThreshold = r3.y;
    s.hardSoftness = r3.z;
    s.specScale = r3.w;
    return s;
}

/// Record of a material: the first record whose id matches, else record 0.
uint findRecord(uint materialId)
{
    for (uint r = 1; r < gRecordCount; r++)
        if (gStyles[r * kRecordSize + 4].x == float(materialId)) return r;
    return 0;
}

/// Diffuse light factor (multiplies albedo / pi * Li). NoL is the cosine with the shading normal.
float styledDiffuseFactor(const StyleRecord s, float NoL, float NoV)
{
    if (s.diffuseModel == 1) return max((NoL + s.wrap) / (1.f + s.wrap), 0.f);
    if (s.diffuseModel == 2) { const float h = 0.5f * NoL + 0.5f; return h * h; }
    if (s.diffuseModel == 3)
    {
        if (NoL <= 0.f) return 0.f;
        return pow(NoL, s.minnaertK) * pow(max(NoV, 1e-4f), s.minnaertK - 1.f);
    }
    return max(NoL, 0.f); // lambert (only used for the CPU reference; the shader uses the reference term)
}

/// Blinn-Phong exponent: the record's shininess, or the GGX-equivalent 2 / a^2 - 2 from the roughness when it is <= 0.
float blinnExponent(const StyleRecord s, float roughness)
{
    if (s.shininess > 0.f) return s.shininess;
    const float a = max(roughness * roughness, 0.0064f);
    return max(2.f / (a * a) - 2.f, 1.f);
}

/// Specular term per unit Li (cosine included where the model has one); 0 for NoL <= 0.
float3 styledSpecular(const StyleRecord s, const BSDFProperties p, const float3 N, const float3 V, const float3 L, float3 ggxSpec)
{
    if (s.specModel == 0) return ggxSpec;
    const float NoL = dot(N, L);
    if (NoL <= kMinCosTheta || dot(N, V) <= kMinCosTheta) return float3(0.f);
    const float NoH = saturate(dot(N, normalize(V + L)));
    const float n = blinnExponent(s, p.roughness);
    const float lobe = pow(NoH, n);
    if (s.specModel == 1) return p.specularReflectance * ((n + 8.f) / (8.f * M_PI) * lobe * NoL);
    // hardSpec: one smooth threshold on the normalized lobe; highlight only.
    const float e0 = s.hardThreshold - s.hardSoftness, e1 = s.hardThreshold + s.hardSoftness;
    const float t = e1 > e0 ? smoothstep(e0, e1, lobe) : (lobe >= s.hardThreshold ? 1.f : 0.f);
    return p.specularReflectance * t;
}

#if SAMPLED_SKY_GGX
#include "RenderPasses/RasterLighting/SampledSkyGGX.slangh"
#endif

ShadingData loadShadingData(const HitInfo hit, const float3 rayDir, out uint materialID)
{
    VertexData v = {};
    materialID = 0;
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangleHit = hit.getTriangleHit();
        v = gScene.getVertexData(triangleHit);
        materialID = gScene.getMaterialID(triangleHit.instanceID);
    }
#endif
    return gScene.materials.prepareShadingData(v, materialID, -rayDir);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex)
{
#ifdef LEGACY_TEXTURED_SH
    initWorkgroupEnvSH(groupIndex, gEnvSpecLodScale);
#endif
    const uint2 pixel = dispatchThreadId.xy;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif
    if (any(pixel >= gFrameDim)) return;

    const float3 rayDir = is_valid(gViewW) ? -gViewW[pixel].xyz : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
    const HitInfo hit = HitInfo(gVBuffer[pixel]);

    float3 diffuse = float3(0.f), specular = float3(0.f);   // reference
    float3 sDiffuse = float3(0.f), sSpecular = float3(0.f); // styled
    float3 other = float3(0.f);

    if (hit.isValid())
    {
        uint materialID;
        const ShadingData sd = loadShadingData(hit, rayDir, materialID);
        let lod = ExplicitLodTextureSampler(0.f);
        uint hints = 0u;
#if ADJUST_VBUFFER_SHADING_NORMALS
        hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
        let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
        BSDFProperties props = mi.getProperties(sd);
        {
            // As DeferredLighting's LambertGGX: the plain diffuse albedo (coat and sheen are layered by the model).
            float3 plainAlbedo;
            if (gScene.materials.getPrincipledDiffuseAlbedo(sd.materialID, sd.uv, sd.uv1, lod, plainAlbedo)) props.diffuseReflectionAlbedo = plainAlbedo;
        }
        if (is_valid(gMaterialId))
        {
            const float4 m = gMaterialId[pixel];
            if (m.a > 0.f) materialID = uint(m.g + 0.5f);
        }
        const StyleRecord st = loadRecord(findRecord(materialID));
        const float3 N = props.guideNormal;
#if ADJUST_VBUFFER_SHADING_NORMALS
        const float3 specN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, N);
#else
        const float3 specN = N;
#endif
        const float NoVs = dot(N, sd.V);
        const float3 albedo = props.diffuseReflectionAlbedo;
        // Reference model = DeferredLighting LambertGGX, including its Principled energy terms (BsdfEnergyLut.slangh).
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
        const bool hasPrincipledLobes = gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0);
        const PrincipledEnergy energy = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, NoVs);
        const PrincipledEnergy specEnergy = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(specN, sd.V));
        float3 sDirect = float3(0.f);

#if USE_EMISSIVE
        other += props.emission;
#endif

#if USE_ANALYTIC_LIGHTS
        StandardMaterialInstance smi;
        const bool stdMtl = gScene.materials.getStandardMaterialInstance(sd, lod, hints, smi);
        SampleGenerator sg = SampleGenerator(pixel, 0);
        const uint lobeTypes = mi.getLobeTypes(sd);
        const bool hasReflection = (lobeTypes & uint(LobeType::Reflection)) != 0;
        const bool hasTransmission = (lobeTypes & uint(LobeType::Transmission)) != 0;
        const float3 orientedFaceN = sd.getOrientedFaceNormal();
        const uint lightCount = gScene.getLightCount();
        for (uint i = 0; i < lightCount; i++)
        {
            AnalyticLightSample ls;
            if (!evalLightApproximate(sd.posW, gScene.getLight(i), ls)) continue;
            float vis = 1.f;
#ifdef USE_CSM_BUFFER
            const int shadowLight = asint(gCascadeData[0].x) >= 0 ? asint(gCascadeData[0].x) : gShadowLightIndex;
            if (is_valid(gVisibility) && int(i) == shadowLight) vis = gVisibility[pixel].r;
#else
            if (is_valid(gVisibility) && int(i) == gShadowLightIndex) vis = gVisibility[pixel].r;
#endif
            if (vis <= 0.f) continue;
            const float NdotL = dot(orientedFaceN, ls.dir);
            const bool culled = (NdotL <= kMinCosTheta && !hasTransmission) || (NdotL >= -kMinCosTheta && !hasReflection);
            float3 fd = float3(0.f), fs = float3(0.f);
            if (!culled)
            {
                // A211 phase 3: the reference direct term is the material BSDF split into diffuse / specular (already layered).
                if (stdMtl)
                {
                    const BSDFComponents bc = smi.evalComponents(sd, ls.dir, sg);
                    fd = bc.diffuse;
                    fs = bc.specular;
                }
                else fd = mi.eval(sd, ls.dir, sg);
                diffuse += fd * ls.Li * vis;
                specular += fs * ls.Li * vis;
            }
            // Styled diffuse: wrap / half-Lambert also light the side facing away from the light (no face culling).
            // lambert = the reference term itself (so the default record reproduces the reference bit for bit).
            const float NoL = dot(N, ls.dir);
            if (st.diffuseModel == 0) sDirect += fd * ls.Li * vis;
            else if (NoVs > kMinCosTheta && hasReflection) sDirect += albedo * (M_1_PI * styledDiffuseFactor(st, NoL, NoVs)) * ls.Li * vis;
            if (!culled) sSpecular += styledSpecular(st, props, specN, sd.V, ls.dir, fs) * ls.Li * vis;
        }
#endif
        float3 ambient = float3(0.f);
#if USE_ENV_LIGHT
        const float NoV = saturate(dot(N, sd.V));
#ifdef SKY_INDIRECT_INPUT
        const float4 skyIn = gSkyIndirect[pixel];
        ambient = props.diffuseReflectionAlbedo * skyIn.rgb * (M_1_PI * energy.diffuseWeight);
#else
        ambient = props.diffuseReflectionAlbedo * shIrradiance(N) * (M_1_PI * energy.diffuseWeight);
#endif
        diffuse += ambient;
        float3 envSpec = float3(0.f);
        if (dot(specN, sd.V) > kMinCosTheta)
        {
            float3 R = reflect(-sd.V, specN);
            float3 Lspec = sampleSkyReflection(specN, R, props.roughness, gEnvSpecLodScale);
#if SAMPLED_SKY_GGX
            const float F90 = gScene.materials.getSpecularF90(sd.materialID, sd.uv, sd.uv1, ExplicitLodTextureSampler(0.f));
            const SkyLobeFrame frame = skyBaseFrame(sd, specN, props.roughness, lod);
            Lspec = skyOpenLobe(frame, sd.V, props.roughness, gEnvSpecLodScale, R);
            const SkyLobeTrace baseTrace = traceSkyLobe(sd, frame, R, props.roughness,
                                                        hasPrincipledLobes ? lobeMetallic : 1.f, props.specularReflectance,
                                                        hasPrincipledLobes ? lobeDielectricF0 : float3(0.f), F90,
                                                        specEnergy.specularAlbedo, hasPrincipledLobes ? specEnergy.multiscatter : float3(1.f),
                                                        Lspec, pixel, 0u, 0u, 0u, 0u);
            const float3 local = baseTrace.found ? baseTrace.throughput * reflectedHitRadiance(baseTrace.hit, R, pixel) : float3(0.f);
            envSpec = (baseTrace.broad + local + baseTrace.distant) * specEnergy.specularAlbedo;
#else
            envSpec = Lspec * specEnergy.specularAlbedo;
#endif
        }
#if SAMPLED_SKY_GGX
        float coatShare;
        float3 coatLocal, coatDistant;
        const float3 coat = sampledCoatRadiance(sd, gEnvSpecLodScale, pixel, 0u, 0u, 0u, coatShare, coatLocal, coatDistant);
        envSpec = (1.f - coatShare) * envSpec + coat;
        diffuse *= 1.f - coatShare;
        ambient *= 1.f - coatShare;
#endif
        specular += envSpec;
        sSpecular += envSpec;
#endif
        const float3 hemi = albedo * lerp(st.ground, st.sky, 0.5f * N.y + 0.5f);
        sDiffuse = lerp(sDirect + lerp(ambient, hemi, st.hemiMix), albedo, st.flatMix);
        sSpecular *= st.specScale;
    }
    else
    {
#if USE_ENV_BACKGROUND
        other = sampleSkyDirection(rayDir);
#endif
    }

    const float3 ref = diffuse + specular + other;
    float3 color = ref;
    float3 outDiff = diffuse, outSpec = specular;
    if (gStyleMix != 0.f && hit.isValid())
    {
        color = lerp(ref, sDiffuse + sSpecular + other, gStyleMix);
        outDiff = lerp(diffuse, sDiffuse, gStyleMix);
        outSpec = lerp(specular, sSpecular, gStyleMix);
    }
    gOutputColor[pixel] = float4(color, 1.f);
    if (is_valid(gDiffuse)) gDiffuse[pixel] = float4(outDiff, 1.f);
    if (is_valid(gSpecular)) gSpecular[pixel] = float4(outSpec, 1.f);
}
