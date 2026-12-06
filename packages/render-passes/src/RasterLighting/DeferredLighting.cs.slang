/**
 * WebFalcor raster deferred direct lighting (V-buffer -> radiance).
 *
 * Per pixel: reconstruct the scene ShadingData from the V-buffer (same material
 * stack as GBufferRaster / MinimalPathTracer), then sum the direct light of
 *  - every point / spot / directional analytic light (evalLightApproximate),
 *    shadowed by the cascaded shadow map (PCF), by ray-traced visibility, or not at all;
 *  - the env map / constant sky as ambient light: diffuse irradiance from order-2 SH
 *    (unshadowed), specular from the env map in the reflection direction, optionally
 *    occluded using the explicit SkyVisibility input when connected, or the
 *    pre-A125 SH and mirror-ray fallback when unconnected;
 *  - emission.
 *
 * Host defines:
 *  BRDF_MODEL          0 = scene material eval (IMaterialInstance::eval; Falcor StandardBSDF:
 *                          Frostbite diffuse + GGX, height-correlated Smith, Schlick Fresnel)
 *                      1 = classic Lambert + GGX from the material's BSDFProperties
 *  SHADOW_MODE         0 = none, 1 = shadow map (cascaded, PCF), 2 = ray traced (SceneRayQuery)
 *  RT_LIGHT_VISIBILITY (SHADOW_MODE 1 with scene geometry) every light the shadow map does not cover is ray traced
 *  USE_ANALYTIC_LIGHTS / USE_ENV_LIGHT / USE_ENV_BACKGROUND / USE_EMISSIVE  (0/1)
 *  SKY_SPECULAR_OCCLUSION  uses the connected sky visibility for broad reflections and traces sharp reflections.
 *                          Independent of SHADOW_MODE.
 *  LEGACY_SKY_FALLBACK    no skyIndirect edge: use SH irradiance and optional ENV_SPEC_OCCLUSION.
 *  INSTANCE_CLIP       (only while a clip buffer is bound, with SHADOW_MODE 2 or SKY_SPECULAR_OCCLUSION) visibility rays
 *                      ignore the clipped parts of clipped instances (InstanceClip.slangh, same clip as GBufferRaster;
 *                      dither mode at the receiving pixel), so clipped geometry casts no ray-traced shadow
 *  is_valid_gViewW, is_valid_gVisibility, is_valid_gDiffuse, is_valid_gSpecular  (optional I/O)
 *  D90_PRODUCTION_FRAME  always defined by the pass since render-fix step 7 (D90 on, no switch; the #else branches are the
 *                      pre-D90 path, to be removed after the combined COMPAT):
 *                      shade with the material's normal-mapped frame (props.guideNormal, which also reverses the normal on
 *                      back faces of double-sided materials, as flipShadingNormal does) and sample textures at the primary
 *                      hit's ray-cone LOD instead of LOD 0.
 *  USE_LIGHT_COOKIE    defined only when a cookie texture is bound: one light's radiance is multiplied by the
 *                      projected cookie (see LightCookie below). Not defined = the shader is unchanged.
 */
#include "RenderPasses/RasterLighting/EnvSpecOcclusion.slangh"
#include "RenderPasses/RasterLighting/EnvPrefilter.slangh"
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import WebFalcor.Scene.BoundedRayOrigin;
import WebFalcor.Scene.ShadowTerminator;

#ifndef SHADOW_TERMINATOR_GEOMETRY_OFFSET
#define SHADOW_TERMINATOR_GEOMETRY_OFFSET 0.1
#endif
#if SHADOW_MODE == 2 || ENV_SPEC_OCCLUSION || defined(SKY_SPECULAR_OCCLUSION) || RT_LIGHT_VISIBILITY
import Scene.RaytracingInline;
#endif
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;
#ifdef D90_PRODUCTION_FRAME
import Scene.Material.ShadingUtils;
import Rendering.Materials.TexLODHelpers;
#endif
#ifdef UNWIRED_DIRECTIONAL_GLOSSY
import Rendering.Materials.IsotropicGGX;
#endif

#define is_valid(name) (is_valid_##name != 0)
static const uint kMaxCascades = 4;

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"

/** Pixel of the current thread (dither-mode clip of shadow-ray hits). */
static int2 gClipPixel;

/** Visibility-ray candidate filter: the material alpha test (as SceneRayQuery<1>) plus the per-instance clip. */
struct ClipHitFilter : ITriangleHitFilter
{
    bool accept(const uint instance, const uint primitive, const float2 barycentrics, const float t)
    {
        GeometryInstanceID id;
        id.index = instance;
        const uint3 vi = gScene.getIndices(id, primitive);
        const float3 posObj = gScene.getVertex(vi.x).position * (1.f - barycentrics.x - barycentrics.y)
            + gScene.getVertex(vi.y).position * barycentrics.x + gScene.getVertex(vi.z).position * barycentrics.y;
        if (isInstanceClipped(instance, gClipPixel, posObj)) return false;
        AlphaTestHitFilter alpha = { true };
        return alpha.accept(instance, primitive, barycentrics, t);
    }
};

/** traceVisibilityRay over triangle meshes with ClipHitFilter: true = unoccluded. */
bool traceClippedVisibilityRay(const Ray ray)
{
    ClipHitFilter filter;
    uint instance, primitive;
    float2 barycentrics;
    float t;
    return !traverseBvhFiltered(ray, true, filter, instance, primitive, barycentrics, t, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH);
}
#endif


cbuffer CB
{
    uint2 gFrameDim;
    int gShadowLightIndex;    ///< Analytic light that the shadow map belongs to (-1: none).
    uint gCascadeCount;
    float4x4 gCascadeViewProj[kMaxCascades];
    float4 gCascadeSplits;    ///< Far view depth of each cascade.
    float4 gCascadeTexelWorld;///< World-space size of one shadow texel per cascade.
    float4 gCascadeDepthScale;///< 1 / light-space depth range (world units) per cascade.
    uint gCascadeSize;        ///< Square cascade resolution (atlas = count*size x size).
    float gDepthBias;         ///< Constant depth bias in world units.
    float gNormalBias;        ///< Normal offset in shadow texels.
    int gPcfRadius;           ///< PCF kernel radius in texels (bilinear taps, (2r+1)^2 of them).
    float3 gCamForward;       ///< Camera forward (normalized) for cascade selection.
    float gEnvSpecLodScale;   ///< Env map max LOD when sampling Scene.envMap directly.
    float gEnvPrefilteredMaxLod; ///< Max mip level of EnvPrefilterPass.envPrefiltered cubemap.
    float gEnvSpecOcclusionMaxRoughness; ///< Specular occlusion is omitted above this roughness.
    uint gEnvSpecOcclusionFade;          ///< 1 = fade occlusion out toward the max roughness (EnvSpecOcclusion.slangh).
#ifdef USE_LIGHT_COOKIE
    int gCookieLightIndex;    ///< Light whose radiance the cookie modulates.
    float gCookieWorldSize;   ///< Directional lights: world size of one cookie tile.
    float2 gCookieOffset;     ///< Directional lights: uv offset (scrolling).
    int2 gCookieDim;          ///< Cookie texture size in texels.
#endif
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gViewW;          // optional
Texture2D<float> gShadowMap;       // SHADOW_MODE == 1
#ifdef USE_CSM_BUFFER
StructuredBuffer<float4> gCascadeData; // 20 x float4 packed by CascadedShadowMap.cascadeData
#endif
#ifdef SKY_INDIRECT_INPUT
Texture2D<float4> gSkyIndirect;    // SkyVisibility.skyIndirect (.rgb = irradianceVisible + bounce, .a = visibility)
#endif
#if defined(SKY_BENT_NORMAL_INPUT) || defined(AO_BENT_NORMAL_INPUT)
Texture2D<float4> gBentNormal;     // Open-sky bent normal (.xyz = unit bent normal; SkyVisibility.bentNormal or SSAO.bentNormal)
#endif
#ifdef ENV_PREFILTERED_INPUT
TextureCube<float4> gEnvPrefiltered;
SamplerState gEnvPrefilteredSampler;
#endif
#ifdef ENV_BACKGROUND_MAP_INPUT
Texture2D<float4> gEnvBackgroundMap;
SamplerState gEnvBackgroundSampler;
#endif
#ifdef AO_INPUT
Texture2D<float4> gAO; // SSAO or ContactAO visibility in red for the SH sky path.
#endif

WTexture2D<float4> gOutputColor;
WTexture2D<float> gVisibility;     // optional: visibility of the shadowed light
WTexture2D<float4> gDiffuse;       // optional: direct diffuse radiance (analytic + env)
WTexture2D<float4> gSpecular;      // optional: direct specular radiance (analytic + env)
#ifdef USE_LIGHT_COOKIE
Texture2D<float4> gCookie;         // light cookie (rgb multiplier)
#endif

#ifdef USE_LIGHT_COOKIE
// ---------------------------------------------------------------------------
// Light cookie: a texture projected from one light, multiplying its radiance (gobo, window frames, cloud shadows).
// Projection conventions follow the light-texture idea of Bevy's light_textures example (MIT OR Apache-2.0,
// https://github.com/bevyengine/bevy); the code here is written for this pass.
//  - directional / distant light: orthographic, tiled; uv = (dot(p, T), dot(p, B)) / worldSize + offset (repeat);
//  - spot light (point light with openingAngle < pi/2): perspective over the cone; uv in [0,1] maps to the square
//    that circumscribes the cone's cross-section, zero outside;
//  - other lights (omni point, area): no cookie (factor 1).
// T, B = branchless orthonormal basis of the light direction (Duff et al. 2017, "Building an Orthonormal Basis, Revisited").

void cookieBasis(float3 n, out float3 T, out float3 B)
{
    const float sgn = n.z >= 0.f ? 1.f : -1.f;
    const float a = -1.f / (sgn + n.z);
    const float b = n.x * n.y * a;
    T = float3(1.f + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
    B = float3(b, sgn + n.y * n.y * a, -n.y);
}

float3 cookieTexel(int2 t, bool tile)
{
    t = tile ? ((t % gCookieDim) + gCookieDim) % gCookieDim : clamp(t, int2(0), gCookieDim - 1);
    return gCookie.Load(int3(t, 0)).rgb;
}

/// Bilinear lookup with explicit texel fetches (same result on any texture format, reproducible on the CPU).
float3 cookieLookup(float2 uv, bool tile)
{
    const float2 tc = uv * float2(gCookieDim) - 0.5f;
    const float2 f0 = floor(tc);
    const int2 t0 = int2(f0);
    const float2 f = tc - f0;
    const float3 c00 = cookieTexel(t0, tile), c10 = cookieTexel(t0 + int2(1, 0), tile);
    const float3 c01 = cookieTexel(t0 + int2(0, 1), tile), c11 = cookieTexel(t0 + int2(1, 1), tile);
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

float3 evalCookie(const LightData light, float3 posW)
{
    float3 T, B;
    cookieBasis(light.dirW, T, B);
    if (light.type == uint(LightType::Directional) || light.type == uint(LightType::Distant))
    {
        const float2 uv = float2(dot(posW, T), dot(posW, B)) / gCookieWorldSize + gCookieOffset;
        return cookieLookup(uv - floor(uv), true);
    }
    if (light.type == uint(LightType::Point) && light.openingAngle < 0.5f * M_PI)
    {
        const float3 w = posW - light.posW;
        const float z = dot(w, light.dirW);
        if (z <= 0.f) return float3(0.f);
        const float2 uv = 0.5f + 0.5f * float2(dot(w, T), dot(w, B)) / (z * tan(light.openingAngle));
        if (any(uv < 0.f) || any(uv > 1.f)) return float3(0.f);
        return cookieLookup(uv, false);
    }
    return float3(1.f);
}
#endif

// ---------------------------------------------------------------------------
// Shadows

#ifdef USE_CSM_BUFFER
int csmLightIndex() { return asint(gCascadeData[0].x); }
uint csmCascadeCount() { return asuint(gCascadeData[0].y); }
uint csmCascadeSize() { return asuint(gCascadeData[0].z); }
float4 csmSplits() { return gCascadeData[1]; }
float4 csmTexelWorld() { return gCascadeData[2]; }
float4 csmDepthScale() { return gCascadeData[3]; }
float csmBlend() { return gCascadeData[0].w; }
float4x4 csmViewProj(uint c)
{
    const uint base = 4u + c * 4u;
    return float4x4(gCascadeData[base], gCascadeData[base + 1u], gCascadeData[base + 2u], gCascadeData[base + 3u]);
}
#else
int csmLightIndex() { return gShadowLightIndex; }
uint csmCascadeCount() { return gCascadeCount; }
uint csmCascadeSize() { return gCascadeSize; }
float4 csmSplits() { return gCascadeSplits; }
float4 csmTexelWorld() { return gCascadeTexelWorld; }
float4 csmDepthScale() { return gCascadeDepthScale; }
float csmBlend() { return 0.f; }
float4x4 csmViewProj(uint c) { return gCascadeViewProj[c]; }
#endif

float shadowCompare(uint cascade, int2 t, float z)
{
    const uint size = csmCascadeSize();
    t = clamp(t, int2(0), int2(int(size) - 1));
    const float d = gShadowMap.Load(int3(int(cascade * size) + t.x, t.y, 0));
    return z <= d ? 1.f : 0.f;
}

/// Bilinear PCF over (2r+1)^2 taps (each tap = 2x2 comparisons with bilinear weights).
/// Visibility of one cascade `c` (1 = lit). `inside` reports whether the point lies inside that cascade's map; outside it
/// (or for a non-finite input) the point counts as lit, as before.
float sampleShadowMapCascade(uint c, float3 posW, float3 faceN, float3 L, out bool inside)
{
    inside = false;

    // Normal offset (in world units, scaled by the cascade's texel size), oriented to the light side.
    const float3 n = dot(faceN, L) >= 0.f ? faceN : -faceN;
    const float3 p = posW + n * (gNormalBias * csmTexelWorld()[c]);
    const float4 q = mul(csmViewProj(c), float4(p, 1.f));
    // Defence in depth for non-finite input (e.g. a NaN face normal): a NaN uv passes the range test below, and the
    // PCF would return NaN. Treat such a point as lit, like a point outside the cascade.
    if (!isAllFinite(q)) return 1.f;
    const float2 uv = float2(q.x * 0.5f + 0.5f, 0.5f - q.y * 0.5f);
    if (any(uv < 0.f) || any(uv > 1.f) || q.z > 1.f) return 1.f;
    inside = true;
    const float z = q.z - gDepthBias * csmDepthScale()[c];

    const float2 tc = uv * float(csmCascadeSize()) - 0.5f;
    const int2 t0 = int2(floor(tc));
    const float2 f = tc - float2(t0);
    float sum = 0.f;
    for (int dy = -gPcfRadius; dy <= gPcfRadius; dy++)
    {
        for (int dx = -gPcfRadius; dx <= gPcfRadius; dx++)
        {
            const int2 t = t0 + int2(dx, dy);
            const float s00 = shadowCompare(c, t, z);
            const float s10 = shadowCompare(c, t + int2(1, 0), z);
            const float s01 = shadowCompare(c, t + int2(0, 1), z);
            const float s11 = shadowCompare(c, t + int2(1, 1), z);
            sum += lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
        }
    }
    const float k = float(2 * gPcfRadius + 1);
    return sum / (k * k);
}

float sampleShadowMap(float3 posW, float3 faceN, float3 L)
{
    const uint count = csmCascadeCount();
    if (count == 0u) return 1.f;
    const float viewZ = dot(posW - gScene.camera.getPosition(), gCamForward);
    const float4 splits = csmSplits();
    uint c = 0;
    while (c + 1 < count && viewZ > splits[c]) c++;
    bool inside;
    float v = sampleShadowMapCascade(c, posW, faceN, L, inside);
    // Cascade blending (CascadedShadowMap.blendFraction): inside the last `blend` fraction of the cascade's far depth, mix
    // with the next cascade so the seam has no step. Only where the next cascade covers the point.
    const float blend = csmBlend();
    if (blend > 0.f && c + 1 < count && splits[c] > 0.f)
    {
        const float t = saturate((viewZ - splits[c] * (1.f - blend)) / (splits[c] * blend));
        if (t > 0.f)
        {
            bool insideNext;
            const float vNext = sampleShadowMapCascade(c + 1, posW, faceN, L, insideNext);
            if (insideNext) v = lerp(v, vNext, t);
        }
    }
    return v;
}

#if defined(SCENE_HAS_ALPHA_BLEND) && (SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY || defined(SKY_SPECULAR_OCCLUSION))
/** Shadow transmittance through glTF alphaMode BLEND surfaces ((1 - alpha) per interface). When blendOnly is true
    (for CSM-covered lights where the shadow map already tested opaque occluders), an opaque hit returns the accumulated
    transmittance instead of 0. */
float traceAlphaBlendVisibility(const float3 origin, const float3 dir, const float distance, const bool blendOnly)
{
    float transmittance = 1.f;
    float3 rayOrigin = origin;
    float remaining = distance;
    for (uint layer = 0u; layer < 8u; ++layer)
    {
        if (remaining <= 0.f) return transmittance;
        uint instance, primitive;
        float2 barycentrics;
        float hitT;
#ifdef INSTANCE_CLIP
        ClipHitFilter filter;
#else
        AlphaTestHitFilter filter = { true };
#endif
        if (!traverseBvhFiltered(Ray(rayOrigin, dir, 0.f, remaining), false, filter,
                                 instance, primitive, barycentrics, hitT)) return transmittance;
        TriangleHit hit;
        hit.instanceID.index = instance;
        hit.primitiveIndex = primitive;
        hit.barycentrics = barycentrics;
        const uint materialID = gScene.getMaterialID(hit.instanceID);
        const MaterialHeader header = gScene.materials.getMaterialHeader(materialID);
        if (!header.isAlphaBlend()) return blendOnly ? transmittance : 0.f;
        StaticVertexData vertices[3];
        const VertexData vertex = gScene.getVertexData(hit, vertices);
        const float alpha = gScene.materials.getBaseColorAlpha(vertex, materialID, ExplicitLodTextureSampler(0.f));
        transmittance *= (1.f - alpha);
        if (transmittance <= 1e-5f) return 0.f;
        const float3 next = offsetBoundedRayOrigin(vertex.posW, vertex.faceNormalW, dir,
            trianglePositionErrorFromVertices(hit, vertices[0].position, vertices[1].position, vertices[2].position));
        remaining -= dot(next - rayOrigin, dir);
        rayOrigin = next;
        if (remaining <= 0.f) return transmittance;
    }
    return 0.f;
}
#endif

#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
/** Ray-traced visibility of a light sample (same ray setup as MinimalPathTracer's shadow rays). */
float traceLightVisibility(const ShadingData sd, const AnalyticLightSample ls, const HitInfo hit)
{
    const Ray shadow = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, trianglePositionError(hit));
    const Ray ray = applyShadowTerminatorGeometry(shadow, hit, sd, SHADOW_TERMINATOR_GEOMETRY_OFFSET, ls.distance == FLT_MAX);
#ifdef SCENE_HAS_ALPHA_BLEND
    return traceAlphaBlendVisibility(ray.origin, ray.dir, ray.tMax, false);
#else
    SceneRayQuery<1> query;
#ifdef INSTANCE_CLIP
    return traceClippedVisibilityRay(ray) ? 1.f : 0.f;
#else
    return query.traceVisibilityRay(ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff) ? 1.f : 0.f;
#endif
#endif
}
#endif

float evalVisibility(const ShadingData sd, const AnalyticLightSample ls, uint lightIndex, const HitInfo hit)
{
#if SHADOW_MODE == 1
    if (int(lightIndex) == csmLightIndex())
    {
        float vis = sampleShadowMap(sd.posW, sd.faceN, ls.dir);
#if defined(SCENE_HAS_ALPHA_BLEND) && (RT_LIGHT_VISIBILITY || defined(SKY_SPECULAR_OCCLUSION))
        if (vis > 0.f)
        {
            const Ray ray = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, trianglePositionError(hit));
            vis *= traceAlphaBlendVisibility(ray.origin, ray.dir, ray.tMax, true);
        }
#endif
        return vis;
    }
#if RT_LIGHT_VISIBILITY
    // render-fix P9: the lights the cascaded shadow map does not cover (point, spot, area, further suns) are shadowed by
    // a ray, as Cycles (the COMPAT oracle) shadows every light; before, they shone through walls and lamp housings.
    return traceLightVisibility(sd, ls, hit);
#else
    return 1.f;
#endif
#elif SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
    // SHADOW_MODE 0 with RT_LIGHT_VISIBILITY: ShadowMap was requested but the shadow map covers no light (no
    // directional light): every light is ray traced (P9).
    return traceLightVisibility(sd, ls, hit);
#else
    return 1.f;
#endif
}

// ---------------------------------------------------------------------------
// BRDFs

/// Lambert + GGX (height-correlated Smith, Schlick Fresnel), times cos(theta_l). Split into diffuse / specular.
void evalLambertGGX(const BSDFProperties p, const float3 N, const float3 V, const float3 L, const float f90, out float3 diff, out float3 spec)
{
    diff = float3(0.f);
    spec = float3(0.f);
    const float NoL = dot(N, L);
    const float NoV = dot(N, V);
    if (NoL <= kMinCosTheta || NoV <= kMinCosTheta) return;
    diff = p.diffuseReflectionAlbedo * (M_1_PI * NoL);
    if (p.roughness <= 0.f) return; // delta specular: no contribution from a point light (as eval())
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));
    const float a = max(p.roughness * p.roughness, 0.0064f);
    const float a2 = a * a;
    const float dd = NoH * NoH * (a2 - 1.f) + 1.f;
    const float D = a2 / (M_PI * dd * dd);
    const float vis = 0.5f / (NoL * sqrt(NoV * NoV * (1.f - a2) + a2) + NoV * sqrt(NoL * NoL * (1.f - a2) + a2));
    // WebFalcor: F90 is 1 except for KHR_materials_specular, whose weight is the dielectric's grazing reflectance.
    const float3 F = p.specularReflectance + (f90 - p.specularReflectance) * pow(1.f - VoH, 5.f);
    spec = F * (D * vis * NoL);
}

/// WebFalcor: LambertGGX with KHR_materials_anisotropy specular (anisotropic GGX D and height-correlated visibility
/// with Blender Cycles Principled alphas ax = r^2 / sqrt(1 - 0.9 a), ay = r^2 * sqrt(1 - 0.9 a) along T and B).
void evalLambertGGXAnisotropic(const BSDFProperties p, const float3 N, const float3 T, const float3 B, const float3 V, const float3 L, const float f90, const float2 alphas, out float3 diff, out float3 spec)
{
    diff = float3(0.f);
    spec = float3(0.f);
    const float NoL = dot(N, L);
    const float NoV = dot(N, V);
    if (NoL <= kMinCosTheta || NoV <= kMinCosTheta) return;
    diff = p.diffuseReflectionAlbedo * (M_1_PI * NoL);
    if (p.roughness <= 0.f) return;
    const float3 H = normalize(V + L);
    const float at = alphas.x, ab = alphas.y;
    const float ToH = dot(T, H), BoH = dot(B, H), NoH = saturate(dot(N, H));
    const float d = ToH * ToH / (at * at) + BoH * BoH / (ab * ab) + NoH * NoH;
    const float D = 1.f / (M_PI * at * ab * d * d);
    const float vis = 0.5f / (NoL * length(float3(at * dot(T, V), ab * dot(B, V), NoV)) + NoV * length(float3(at * dot(T, L), ab * dot(B, L), NoL)));
    const float VoH = saturate(dot(V, H));
    const float3 F = p.specularReflectance + (f90 - p.specularReflectance) * pow(1.f - VoH, 5.f);
    spec = F * (D * vis * NoL);
}

/// WebFalcor: the KHR_materials_clearcoat GGX reflection (dielectric Fresnel, ior 1.5, as the path tracer's coat), times cos(theta_l).
float evalCoatGGX(const float3 N, const float3 V, const float3 L, const float roughness)
{
    const float NoL = dot(N, L);
    const float NoV = dot(N, V);
    if (NoL <= kMinCosTheta || NoV <= kMinCosTheta) return 0.f;
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));
    const float a = max(roughness * roughness, 0.0064f);
    const float a2 = a * a;
    const float dd = NoH * NoH * (a2 - 1.f) + 1.f;
    const float D = a2 / (M_PI * dd * dd);
    const float vis = 0.5f / (NoL * sqrt(NoV * NoV * (1.f - a2) + a2) + NoV * sqrt(NoL * NoL * (1.f - a2) + a2));
    const float F = gScene.materials.bsdfCoatFresnel(VoH);
    return F * D * vis * NoL;
}

#if HAS_FINITE_EMITTERS
uint areaSampleHash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

/** Jitter each stratum independently. Seeds use pixel, light and stratum, without a frame clock. */
float2 areaSamplePosition(uint2 pixel, uint lightIndex, uint sampleIndex)
{
    const uint seed = areaSampleHash(pixel.x ^ areaSampleHash(pixel.y ^ areaSampleHash(lightIndex)));
    const uint u = areaSampleHash(seed ^ (2u * sampleIndex));
    const uint v = areaSampleHash(seed ^ (2u * sampleIndex + 1u));
    const float2 offset = float2(u >> 8u, v >> 8u) * (1.f / 16777216.f);
    const uint2 cell = uint2(sampleIndex % AREA_LIGHT_GRID, sampleIndex / AREA_LIGHT_GRID);
    return (float2(cell) + offset) / float(AREA_LIGHT_GRID);
}
#endif

// ---------------------------------------------------------------------------

#ifdef D90_PRODUCTION_FRAME
/** WebFalcor (D90): texture LOD of the primary hit from a ray cone, the model WhittedRayTracer and Falcor's path tracer
    use: the camera's pixel spread angle (as Camera::computeScreenSpacePixelSpreadAngle) propagated to the hit, the
    triangle's texel-to-area ratio (computeRayConeTriangleLODValue, from TEXCOORD_0) and the incidence angle. Returns the
    texture-size-free part for ExplicitRayConesLodTextureSampler (A3's slot footprint scales it per slot). Clamped to a
    finite range (grazing or degenerate triangles); non-triangle hits sample the base level. Isotropic: at grazing angles
    it blurs more than anisotropic hardware filtering would, comparable to three.js's default anisotropy of 1. */
float computePrimaryRayConeLod(const uint2 pixel, const HitInfo hit, const ShadingData sd, const float3 rayDir)
{
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangleHit = hit.getTriangleHit();
        const VertexData v = gScene.getVertexDataRayCones(triangleHit.instanceID, triangleHit.primitiveIndex, triangleHit.getBarycentricWeights());
        // Pixel spread angle from two neighbouring pinhole rays (the camera's film fields are not all populated here).
        const Ray ray0 = gScene.camera.computeRayPinhole(pixel, gFrameDim);
        const Ray ray1 = gScene.camera.computeRayPinhole(pixel + uint2(0, 1), gFrameDim);
        const float spreadAngle = asin(min(length(cross(ray0.dir, ray1.dir)), 1.f));
        const float width = distance(ray0.origin, sd.posW) * spreadAngle; // RayCone(0, spread).propagateDistance(hitT)
        const float cosine = max(abs(dot(rayDir, sd.faceN)), 1e-4f);
        const float lambda = v.coneTexLODValue + log2(max(width, 1e-12f) / cosine);
        return isfinite(lambda) ? clamp(lambda, -64.f, 64.f) : -64.f;
    }
#endif
    return -64.f;
}
#endif

#if defined(SKY_SPECULAR_OCCLUSION) || defined(LEGACY_SKY_FALLBACK)
#ifdef ENV_IRRADIANCE_SH_INPUT
StructuredBuffer<float4> gEnvIrradianceSH;

float3 shIrradiance(float3 n)
{
    return evalEnvIrradianceSH(gEnvIrradianceSH, n);
}
#else
#define NEED_WORKGROUP_ENV_SH 1
groupshared float3 sShReduce[3][256];
groupshared float3 sWorkgroupSH[9];

/** Cooperative 256-thread order-2 SH projection over 64x32 exact solid-angle latitude-longitude cells of gScene.envMap. */
void initWorkgroupEnvSH(const uint groupIndex)
{
    const float shLod = max(0.f, gEnvSpecLodScale - 6.f);
    float3 c[9];
    [unroll]
    for (uint b = 0u; b < 9u; ++b) c[b] = float3(0.f);
    for (uint k = 0u; k < 8u; ++k)
    {
        const uint idx = groupIndex + k * 256u;
        const uint ix = idx & 63u;
        const uint iy = idx >> 6u;
        const float phi = M_2PI * ((float(ix) + 0.5f) * (1.f / 64.f));
        const float theta0 = M_PI * (float(iy) * (1.f / 32.f));
        const float theta1 = M_PI * (float(iy + 1u) * (1.f / 32.f));
        const float theta = 0.5f * (theta0 + theta1);
        const float dOmega = (M_2PI * (1.f / 64.f)) * (cos(theta0) - cos(theta1));
        const float st = sin(theta);
        const float3 dir = float3(st * cos(phi), cos(theta), st * sin(phi));
        const float3 Lw = max(gScene.envMap.eval(dir, shLod), float3(0.f)) * dOmega;
        c[0] += Lw * 0.28209479f;
        c[1] += Lw * (0.48860251f * dir.y);
        c[2] += Lw * (0.48860251f * dir.z);
        c[3] += Lw * (0.48860251f * dir.x);
        c[4] += Lw * (1.09254843f * dir.x * dir.y);
        c[5] += Lw * (1.09254843f * dir.y * dir.z);
        c[6] += Lw * (0.31539157f * (3.f * dir.z * dir.z - 1.f));
        c[7] += Lw * (1.09254843f * dir.x * dir.z);
        c[8] += Lw * (0.54627422f * (dir.x * dir.x - dir.y * dir.y));
    }

    [unroll]
    for (uint passIdx = 0u; passIdx < 3u; ++passIdx)
    {
        const uint baseB = passIdx * 3u;
        sShReduce[0][groupIndex] = c[baseB];
        sShReduce[1][groupIndex] = c[baseB + 1u];
        sShReduce[2][groupIndex] = c[baseB + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (groupIndex < 64u)
        {
            [unroll]
            for (uint j = 0u; j < 3u; ++j)
                sShReduce[j][groupIndex] += sShReduce[j][groupIndex + 64u] + sShReduce[j][groupIndex + 128u] + sShReduce[j][groupIndex + 192u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (groupIndex < 8u)
        {
            [unroll]
            for (uint j = 0u; j < 3u; ++j)
            {
                sShReduce[j][groupIndex] += sShReduce[j][groupIndex + 8u] + sShReduce[j][groupIndex + 16u] + sShReduce[j][groupIndex + 24u]
                    + sShReduce[j][groupIndex + 32u] + sShReduce[j][groupIndex + 40u] + sShReduce[j][groupIndex + 48u] + sShReduce[j][groupIndex + 56u];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (groupIndex == 0u)
        {
            [unroll]
            for (uint j = 0u; j < 3u; ++j)
            {
                sWorkgroupSH[baseB + j] = sShReduce[j][0] + sShReduce[j][1] + sShReduce[j][2] + sShReduce[j][3]
                    + sShReduce[j][4] + sShReduce[j][5] + sShReduce[j][6] + sShReduce[j][7];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

float3 shIrradiance(float3 n)
{
    const float A0 = M_PI, A1 = 2.f * M_PI / 3.f, A2 = M_PI / 4.f;
    float3 E = A0 * 0.28209479f * sWorkgroupSH[0];
    E += A1 * 0.48860251f * (n.y * sWorkgroupSH[1] + n.z * sWorkgroupSH[2] + n.x * sWorkgroupSH[3]);
    E += A2 * (1.09254843f * (n.x * n.y * sWorkgroupSH[4] + n.y * n.z * sWorkgroupSH[5] + n.x * n.z * sWorkgroupSH[7])
               + 0.31539157f * (3.f * n.z * n.z - 1.f) * sWorkgroupSH[6] + 0.54627422f * (n.x * n.x - n.y * n.y) * sWorkgroupSH[8]);
    return max(E, float3(0.f));
}
#endif
#endif

#ifdef SKY_SPECULAR_OCCLUSION
// SkyReflection shades the surface hit by a sharp reflection with its own normal.
// Shared secondary-hit include (V4): only for P4 sharp mirror hit shading when skyIndirect + envSpecularOcclusion are active.
#include "RenderPasses/RasterLighting/SkyVisibility.slangh"
#endif

ShadingData loadShadingData(const HitInfo hit, const float3 rayDir)
{
    VertexData v = {};
    uint materialID = {};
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

#ifdef SKY_SPECULAR_OCCLUSION
#ifdef ENV_PREFILTERED_INPUT
/** Sharp mirror reflection path substituting gEnvPrefiltered + gEnvIrradianceSH for gScene.envMap on secondary hits. */
float3 evalPrefilteredSharpReflection(const ShadingData sd, const float3 R, const float3 Lenv,
                                      const float visibility, const uint seed, const float3 positionError, out float3 sharpDistant)
{
    const float3 origin = offsetTriangleRayOrigin(sd, R, positionError);
    bool hitFound;
    TriangleHit hit;
    float3 throughputToHit;
    sharpDistant = Lenv * skyPathTransmittance(origin, R, hitFound, hit, throughputToHit);
    float3 sharp = sharpDistant;
    if (hitFound && any(throughputToHit > float3(0.f)))
    {
        float3 hd = float3(0.f), hs = float3(0.f);
        const VertexData v = gScene.getVertexData(hit);
        const uint materialID = gScene.getMaterialID(hit.instanceID);
        const ShadingData sh = gScene.materials.prepareShadingData(v, materialID, -R);
        let lod = ExplicitLodTextureSampler(0.f);
        let mi = gScene.materials.getMaterialInstance(sh, lod);
        BSDFProperties p = mi.getProperties(sh);
#if BRDF_MODEL != 0
        {
            float3 plainAlbedo;
            if (gScene.materials.getPrincipledDiffuseAlbedo(materialID, sh.uv, sh.uv1, lod, plainAlbedo))
                p.diffuseReflectionAlbedo = plainAlbedo;
        }
#endif
#if USE_EMISSIVE
        hd += p.emission;
#endif
        if (sh.mtl.getActiveLobes() != 0)
        {
            const float3 hitN = dot(sh.frame.N, sh.V) < 0.f ? -sh.frame.N : sh.frame.N;
            const float3 hitFaceN = sh.getOrientedFaceNormal();
#if BRDF_MODEL != 0
            float metallic = 0.f;
            float3 base = float3(0.f), f0d = p.specularReflectance;
            gScene.materials.getPrincipledLobes(materialID, sh.uv, sh.uv1, lod, metallic, base, f0d);
            const PrincipledEnergy e = gScene.materials.bsdfEnergy(metallic, base, f0d, p.roughness, dot(hitN, sh.V));
            const float diffuseWeight = e.diffuseWeight;
            const float3 multiscatter = e.multiscatter, specularAlbedo = e.specularAlbedo;
#else
            const float diffuseWeight = 1.f;
            const float3 multiscatter = float3(1.f), specularAlbedo = p.specularReflectionAlbedo;
#endif
#if USE_ANALYTIC_LIGHTS
            const float3 hitPositionError = trianglePositionError(HitInfo(hit));
            const uint lightCount = gScene.getLightCount();
            const bool allLights = lightCount <= kSkySecondaryAllLights;
            const uint first = allLights ? 0u : seed % lightCount;
            const uint count = allLights ? lightCount : 1u;
            const float scale = allLights ? 1.f : float(lightCount);
            for (uint k = 0u; k < count; ++k)
            {
                const LightData light = gScene.getLight(first + k);
                AnalyticLightSample ls;
                if (!skySecondaryLightSample(sh.posW, light, float2(0.5f), ls)) continue;
                if (dot(hitFaceN, ls.dir) <= kMinCosTheta) continue;
                const float lvis = light.shadowDisabled == 0u ? skySecondaryVisibility(sh, ls, hitPositionError) : 1.f;
                if (lvis <= 0.f) continue;
                float3 fd, fs;
                skyEvalLambertGGX(p, hitN, sh.V, ls.dir, fd, fs);
                hd += (fd * diffuseWeight + fs * multiscatter) * ls.Li * (scale * lvis);
            }
#endif
            const float3 hitSpecDir = envSpecularDominantDirection(hitN, reflect(-sh.V, hitN), p.roughness);
            hs = p.diffuseReflectionAlbedo * shIrradiance(hitN) * (M_1_PI * diffuseWeight)
                + evalEnvPrefiltered(gEnvPrefiltered, gEnvPrefilteredSampler, hitSpecDir, p.roughness, gEnvPrefilteredMaxLod) * specularAlbedo;
        }
        sharp += throughputToHit * (hd + hs * visibility);
    }
    return sharp;
}
#endif

float3 occludeSkyReflection(const ShadingData sd, const float3 direction, const float3 radiance,
                            const float NoV, const float roughness, const float skyVisibility,
                            const uint seed, const float3 bentNormal, const float3 positionError)
{
    const float weight = envSpecOcclusionWeight(roughness, gEnvSpecOcclusionMaxRoughness, gEnvSpecOcclusionFade != 0);
    if (!(weight > 0.f)) return radiance;
#ifdef ENV_PREFILTERED_INPUT
    const float alpha = roughness * roughness;
    const float t = smoothstep(0.01f, 0.09f, alpha);
#ifdef SKY_BENT_NORMAL_INPUT
    const float3 broad = t > 0.f
        ? radiance * evalEnvBentNormalSpecularVisibility(direction, bentNormal, roughness, skyVisibility)
        : float3(0.f);
#else
    const float3 broad = t > 0.f ? skyReflectionBroad(radiance, NoV, roughness, skyVisibility) : float3(0.f);
#endif
    float3 sharp = float3(0.f);
    if (t < 1.f)
    {
        float3 unusedSharpDistant;
        sharp = evalPrefilteredSharpReflection(sd, direction, radiance, skyVisibility, seed, positionError, unusedSharpDistant);
    }
    const float3 occluded = lerp(sharp, broad, t);
#elif defined(SKY_BENT_NORMAL_INPUT)
    const float alpha = roughness * roughness;
    const float t = smoothstep(0.01f, 0.09f, alpha);
    const float3 broad = radiance * evalEnvBentNormalSpecularVisibility(direction, bentNormal, roughness, skyVisibility);
    const float3 occluded = t >= 1.f
        ? broad
        : lerp(skyReflection(sd, direction, radiance, NoV, 0.f, skyVisibility, seed, positionError), broad, t);
#else
    const float3 occluded = skyReflection(sd, direction, radiance, NoV, roughness, skyVisibility, seed, positionError);
#endif
    return weight >= 1.f ? occluded : lerp(radiance, occluded, weight);
}
#endif

#if ENV_SPEC_OCCLUSION
// Pre-A125 mirror-ray visibility for graphs without an explicit sky input.
float envReflectionVisibility(const ShadingData sd, const float3 direction, const float roughness, const float3 positionError)
{
    const float weight = envSpecOcclusionWeight(roughness, gEnvSpecOcclusionMaxRoughness, gEnvSpecOcclusionFade != 0);
    if (!(weight > 0.f)) return 1.f;
    const float3 origin = offsetTriangleRayOrigin(sd, direction, positionError);
    const Ray ray = Ray(origin, direction, 0.f, FLT_MAX);
#ifdef INSTANCE_CLIP
    const bool open = traceClippedVisibilityRay(ray);
#else
    SceneRayQuery<1> query;
    const bool open = query.traceVisibilityRay(ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff);
#endif
    return open ? 1.f : 1.f - weight;
}
#endif

#ifdef UNWIRED_DIRECTIONAL_GLOSSY
float envRadicalInverseVdC(uint bits)
{
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10f;
}

/**
 * Stratified 64-sample GGX VNDF glossy integral for the unwired legacy profile (no SkyVisibility, no EnvPrefilterPass):
 * preserves directional lobe visibility and strict horizon rejection at exact ray directions without the 512-ray loop
 * or unweighted lat-long box-mip silhouette bleed.
 */
float3 integrateUnwiredGlossySky(const ShadingData sd, const float3 N, const float roughness,
                                 const float3 F0, const float F90, const float3 positionError)
{
    const float NoV = dot(N, sd.V);
    if (NoV <= kMinCosTheta) return float3(0.f);

    const float3 up = abs(N.y) < 0.99f ? float3(0.f, 1.f, 0.f) : float3(1.f, 0.f, 0.f);
    const float3 T = normalize(cross(up, N));
    const float3 B = cross(N, T);
    const float3 V = float3(dot(T, sd.V), dot(B, sd.V), NoV);
    const float3 faceN = sd.getOrientedFaceNormal();
    const float alpha = roughness * roughness;
    const float a2 = alpha * alpha;
    const float smithV = sqrt(NoV * NoV * (1.f - a2) + a2);
    static const uint kSamples = 64u;
    float3 radiance = float3(0.f);
    for (uint i = 0u; i < kSamples; ++i)
    {
        const float2 u = float2(envRadicalInverseVdC(i), (float(i) + 0.5f) / float(kSamples));
        float vndfPdf;
        const float3 H = sampleGGX_VNDF(alpha, V, u, vndfPdf);
        const float3 L = reflect(-V, H);
        if (L.z <= kMinCosTheta) continue;

        const float3 direction = L.x * T + L.y * B + L.z * N;
        if (dot(faceN, direction) <= kMinCosTheta) continue;

        const float smithL = sqrt(L.z * L.z * (1.f - a2) + a2);
        const float weight = L.z * (NoV + smithV) / (L.z * smithV + NoV * smithL);
        const float3 fresnel = lerp(F0, float3(F90), pow(1.f - saturate(dot(V, H)), 5.f));
#if ENV_SPEC_OCCLUSION
        const float visibility = envReflectionVisibility(sd, direction, roughness, positionError);
#else
        const float visibility = 1.f;
#endif
        radiance += weight * visibility * fresnel * max(gScene.envMap.eval(direction, 0.f), float3(0.f));
    }
    return radiance / float(kSamples);
}

float3 evalUnwiredGlossySky(const ShadingData sd, const float3 N, const float3 R, const float roughness,
                            const float3 F0, const float F90, const float3 directionalAlbedo, const float3 multiscatter, const float3 positionError)
{
    const float broadWeight = smoothstep(0.01f, 0.09f, roughness * roughness);
    float3 sharp = float3(0.f);
    if (broadWeight < 1.f)
    {
        sharp = max(gScene.envMap.eval(R, 0.f), float3(0.f)) * directionalAlbedo;
#if ENV_SPEC_OCCLUSION
        sharp *= envReflectionVisibility(sd, R, roughness, positionError);
#endif
    }
    if (broadWeight <= 0.f) return sharp;

    const float3 broad = integrateUnwiredGlossySky(sd, N, roughness, F0, F90, positionError);
    return lerp(sharp, broad * multiscatter, broadWeight);
}
#endif

float3 sampleEnvSpecularRadiance(const float3 N, const float3 R, const float roughness, const bool isAnisotropic)
{
#ifdef ENV_PREFILTERED_INPUT
    const float3 dir = isAnisotropic ? R : envSpecularDominantDirection(N, R, roughness);
    return evalEnvPrefiltered(gEnvPrefiltered, gEnvPrefilteredSampler, dir, roughness, gEnvPrefilteredMaxLod);
#elif USE_ENV_LIGHT
    return max(gScene.envMap.eval(R, roughness * gEnvSpecLodScale), float3(0.f));
#else
    return float3(0.f);
#endif
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex)
{
#ifdef NEED_WORKGROUP_ENV_SH
    initWorkgroupEnvSH(groupIndex);
#endif
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif

    const float3 rayDir = is_valid(gViewW) ? -gViewW[pixel].xyz : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
    const HitInfo hit = HitInfo(gVBuffer[pixel]);

    float3 diffuse = float3(0.f);
    float3 specular = float3(0.f);
    float3 other = float3(0.f);
    float visOut = 1.f;

    if (hit.isValid())
    {
        const ShadingData sd = loadShadingData(hit, rayDir);
#ifdef D90_PRODUCTION_FRAME
        let lod = ExplicitRayConesLodTextureSampler(computePrimaryRayConeLod(pixel, hit, sd, rayDir));
#else
        let lod = ExplicitLodTextureSampler(0.f);
#endif
        uint hints = 0u;
#if ADJUST_VBUFFER_SHADING_NORMALS
        hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
        let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
        BSDFProperties props = mi.getProperties(sd);
#if BRDF_MODEL != 0
        // LambertGGX layers coat and sheen itself: use the plain diffuse albedo (getProperties' albedo already folds the
        // coat's 1 - c Fc and the Charlie sheen in, which double-counted both; render-fix step 9).
        {
            float3 plainAlbedo;
            if (gScene.materials.getPrincipledDiffuseAlbedo(sd.materialID, sd.uv, sd.uv1, lod, plainAlbedo)) props.diffuseReflectionAlbedo = plainAlbedo;
        }
#endif
        SampleGenerator sg = SampleGenerator(pixel, 0);

#if USE_EMISSIVE
        other += props.emission;
#endif
#if defined(D90_PRODUCTION_FRAME)
        // D90 (switch productionNormalsLod): shade with the material instance's final frame, as the material BRDF and the
        // path tracer do: the normal map on the mesh tangents (asset or MikkTSpace), then flipShadingNormal, which reverses
        // the normal on back faces of double-sided materials (so D90 on implies the A1c back-face flip). geometricN is
        // that flipped normal without the normal map: the clearcoat's normal when it has no clearcoatNormalTexture (glTF:
        // the coat ignores the base map).
        const float3 geometricN = (!sd.frontFacing && (sd.mtl.isDoubleSided() || sd.mtl.isTwoSidedShading())) ? -sd.frame.N : sd.frame.N;
        const float3 shadingN = props.guideNormal;
#else
        // A1c (always on since render-fix step 5; the backFaceShadingNormal switch is gone). glTF and the material's own
        // flipShadingNormal reverse the normal on back faces of double-sided materials, as Cycles reverses N and Ng on
        // every back face (kernel/geom/shader_data.h, 4.4.3) and three.js / Filament / Babylon flip with gl_FrontFacing:
        // normals that oppose the winding then face away from the viewer and shade black, as in Blender (DEV a1cquads
        // Q1/Q3, NEMO 8969738). The env lobes obey the view hemisphere for the same reason (below). The earlier COMPAT
        // regressions with A1c were the missing pieces it exposed (sky occlusion, bounce, rough specular occlusion; render-fix
        // ROOT_CAUSE_PLAN P3/P4), not the flip.
        const float3 shadingN = (!sd.frontFacing && (sd.mtl.isDoubleSided() || sd.mtl.isTwoSidedShading())) ? -sd.frame.N : sd.frame.N;
#endif
#if BRDF_MODEL != 0
        // WebFalcor: glTF KHR_materials_specular F90 and KHR_materials_clearcoat for the LambertGGX model (the material
        // BRDF gets both from the material instance). The coat uses the shading normal, as LambertGGX does.
        const float specularF90 = gScene.materials.getSpecularF90(sd.materialID, sd.uv, sd.uv1, lod);
        float coatWeight = 0.f, coatRoughness = 0.f;
        bool hasCoat = false;
#ifdef D90_PRODUCTION_FRAME
        float3 coatN = geometricN;
#else
        const float3 coatN = shadingN;
#endif
        if (gScene.materials.isBasicMaterial(sd.materialID))
        {
            bool coatHasNormal;
            float3 coatEncodedNormal;
            const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
            hasCoat = gScene.materials.getClearcoatExtension(md, gScene.materials.getDefaultTextureSampler(sd.materialID), sd.uv, sd.uv1, lod, coatWeight, coatRoughness, coatHasNormal, coatEncodedNormal);
#ifdef D90_PRODUCTION_FRAME
            if (hasCoat && coatHasNormal)
            {
                // clearcoatNormalTexture: the same frame the material instance builds for its coat.
                ShadingFrame coatFrame = computeShadingFrameFromNormalMap(sd, NormalMapType::RGB, coatEncodedNormal);
                flipShadingNormal(sd, coatFrame);
                coatN = coatFrame.N;
            }
#endif
        }
        float3 coatSpecular = float3(0.f);
        // KHR_materials_sheen as Cycles' Principled sheen (render-fix step 9, BsdfEnergyLut.slangh): Zeltner LTC lobe,
        // tint = sheenColor, layered on top of coat and base by 1 - max_c(tint * albedo).
        float3 sheenTint = float3(0.f);
        float sheenRoughness = 0.f;
        bool hasSheen = false;
        if (gScene.materials.isBasicMaterial(sd.materialID))
        {
            const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
            hasSheen = gScene.materials.getSheenExtension(md, gScene.materials.getDefaultTextureSampler(sd.materialID), sd.uv, sd.uv1, lod, sheenTint, sheenRoughness);
        }
        PrincipledSheen sheen = gScene.materials.bsdfSheen(shadingN, sd.V, sheenRoughness);
        const float3 sheenWeight = hasSheen ? sheenTint * sheen.albedo : float3(0.f);
        float3 sheenLight = float3(0.f);
        // Principled energy (BsdfEnergyLut.slangh, MaterialSystem data): multiscatter GGX, the dielectric specular layered over the diffuse,
        // and the lobes' directional albedo as the env specular weight, as Cycles' Principled BSDF (the COMPAT oracle).
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
        gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0);
        const PrincipledEnergy energy = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(shadingN, sd.V));
        // KHR_materials_anisotropy (render-fix step 10): UV/MikkTSpace tangent frame rotated to the anisotropy
        // direction and orthogonalised to shadingN, with Blender Cycles Principled alphas ax = r^2 / sqrt(1 - 0.9 a),
        // ay = r^2 * sqrt(1 - 0.9 a).
        float anisotropyStrength = 0.f;
        float2 anisotropyDirection = float2(1.f, 0.f);
        bool hasAnisotropy = false;
#ifdef SCENE_HAS_ANISOTROPY
        if (gScene.materials.isBasicMaterial(sd.materialID))
        {
            const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
            hasAnisotropy = gScene.materials.getAnisotropyExtension(md, gScene.materials.getDefaultTextureSampler(sd.materialID), sd.uv, sd.uv1, lod, anisotropyStrength, anisotropyDirection);
        }
#endif
        const float3 rawAnisoT = anisotropyDirection.x * sd.frame.T + anisotropyDirection.y * sd.frame.B;
        const float3 projAnisoT = rawAnisoT - shadingN * dot(shadingN, rawAnisoT);
        const float3 anisotropyT = dot(projAnisoT, projAnisoT) > 1e-8f ? normalize(projAnisoT) : sd.frame.T;
        const float3 anisotropyB = normalize(cross(shadingN, anisotropyT));
        const float anisoR2 = props.roughness * props.roughness;
        const float anisoAspect = sqrt(1.f - 0.9f * anisotropyStrength);
        const float2 anisotropyAlphas = max(float2(anisoR2 / anisoAspect, anisoR2 * anisoAspect), float2(0.0064f));
#endif

#if USE_ANALYTIC_LIGHTS
        const uint lobeTypes = mi.getLobeTypes(sd);
        const bool hasReflection = (lobeTypes & uint(LobeType::Reflection)) != 0;
        const bool hasTransmission = (lobeTypes & uint(LobeType::Transmission)) != 0;
        const float3 orientedFaceN = sd.getOrientedFaceNormal();
        const uint lightCount = gScene.getLightCount();
        for (uint i = 0; i < lightCount; i++)
        {
            const LightData light = gScene.getLight(i);
#if HAS_FINITE_EMITTERS
            const bool isArea = light.type >= uint(LightType::Rect);
            const bool softSun = SHADOW_MODE == 2 && light.type == uint(LightType::Distant)
                && light.cosSubtendedAngle < 1.f && light.shadowDisabled == 0u;
            const uint sampleCount = (isArea || softSun) ? AREA_LIGHT_GRID * AREA_LIGHT_GRID : 1;
#else
            const uint sampleCount = 1;
#endif
            for (uint sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex)
            {
                AnalyticLightSample ls;
#if HAS_FINITE_EMITTERS
                if (isArea)
                {
                    const float2 uv = areaSamplePosition(pixel, i, sampleIndex);
                    bool valid;
                    if (light.type == uint(LightType::Rect)) valid = sampleRectAreaLight(sd.posW, light, uv, ls);
                    else if (light.type == uint(LightType::Disc)) valid = sampleDiscAreaLight(sd.posW, light, uv, ls);
                    else valid = sampleSphereAreaLight(sd.posW, light, uv, ls);
                    if (!valid) continue;
                }
                else if (light.type == uint(LightType::Distant))
                {
                    if (softSun)
                    {
                        if (!sampleDistantLight(sd.posW, light, areaSamplePosition(pixel, i, sampleIndex), ls)) continue;
                    }
                    else if (!sampleDirectionalLight(sd.posW, light, ls)) continue;
                }
                else
#endif
                if (!evalLightApproximate(sd.posW, light, ls)) continue;
#ifdef USE_LIGHT_COOKIE
                if (int(i) == gCookieLightIndex) ls.Li *= evalCookie(light, sd.posW);
#endif
                const float NdotL = dot(orientedFaceN, ls.dir);
                if ((NdotL <= kMinCosTheta && !hasTransmission) || (NdotL >= -kMinCosTheta && !hasReflection)) continue;
                const float vis = light.shadowDisabled != 0u ? 1.f : evalVisibility(sd, ls, i, hit);
                if (int(i) == csmLightIndex()) visOut = vis;
                if (vis <= 0.f) continue;
#if BRDF_MODEL == 0
                // Scene material: total BSDF (diffuse/specular split not exposed by eval(); reported as diffuse).
                diffuse += mi.eval(sd, ls.dir, sg) * ls.Li * (vis / float(sampleCount));
#else
                float3 fd, fs;
                if (hasAnisotropy) evalLambertGGXAnisotropic(props, shadingN, anisotropyT, anisotropyB, sd.V, ls.dir, specularF90, anisotropyAlphas, fd, fs);
                else evalLambertGGX(props, shadingN, sd.V, ls.dir, specularF90, fd, fs);
                if (hasCoat) coatSpecular += evalCoatGGX(coatN, sd.V, ls.dir, coatRoughness) * ls.Li * (vis / float(sampleCount));
                if (hasSheen) sheenLight += sheenWeight * principledSheenEval(sheen, ls.dir) * ls.Li * (vis / float(sampleCount));
                diffuse += fd * ls.Li * (vis / float(sampleCount));
                specular += fs * energy.multiscatter * ls.Li * (vis / float(sampleCount));
#endif
            }
        }
#endif

#if USE_ENV_LIGHT
        // A connected SkyVisibility pass supplies the explicit path. Unconnected
        // graphs use the same SH irradiance as before A125.
        const float3 positionError = trianglePositionError(hit);
        const float3 N = shadingN;
        const float NoV = saturate(dot(N, sd.V));
#ifdef SKY_INDIRECT_INPUT
        // Traced SkyVisibility already computes geometric sky occlusion; do not double-occlude with baked material AO (A199 B1).
        const float materialSpecAO = 1.f;
        const float4 skyIn = gSkyIndirect[pixel];
        const float3 indirectIrradiance = skyIn.rgb;
        const float skyVis = skyIn.a;
#ifdef SKY_BENT_NORMAL_INPUT
        const float3 skyBentN = gBentNormal[pixel].xyz;
#else
        const float3 skyBentN = N;
#endif
        diffuse += props.diffuseReflectionAlbedo * indirectIrradiance * M_1_PI;
#if BRDF_MODEL != 0
        // The sheen lobe is broad (normalised LTC): its env light is its albedo times the same irradiance / pi.
        if (hasSheen) sheenLight += sheenWeight * indirectIrradiance * M_1_PI;
#endif
#else
        // Both baked and screen-space visibility can describe the same occluders.
        const float materialAO = gScene.materials.getOcclusion(sd.materialID, sd.uv, sd.uv1, lod);
#ifdef AO_INPUT
        const float diffuseAO = min(materialAO, saturate(gAO[pixel].r));
#ifdef AO_BENT_NORMAL_INPUT
        const float3 rawAoBent = gBentNormal[pixel].xyz;
        const float aoBentLen2 = dot(rawAoBent, rawAoBent);
        const float3 aoDiffuseN = aoBentLen2 > 1e-6f ? rawAoBent * rsqrt(aoBentLen2) : N;
#else
        const float3 aoDiffuseN = N;
#endif
#else
        const float diffuseAO = materialAO;
        const float3 aoDiffuseN = N;
#endif
        const float materialSpecAO = gScene.materials.computeMaterialSpecularAO(NoV, diffuseAO, props.roughness);
        diffuse += props.diffuseReflectionAlbedo * shIrradiance(aoDiffuseN) * M_1_PI * diffuseAO;
#if BRDF_MODEL != 0
        if (hasSheen) sheenLight += sheenWeight * shIrradiance(aoDiffuseN) * M_1_PI * diffuseAO;
#endif
#endif
        // Bent-normal env reflection for KHR_materials_anisotropy (three.js / Khronos glTF-Sample-Renderer): bend N
        // towards V in the rougher T-N plane (orthogonal to the smoother bitangent B), leaving the B-N plane sharp.
        float3 envSpecN = N;
#if BRDF_MODEL != 0
        if (hasAnisotropy)
        {
            const float3 anisoTangent = cross(anisotropyB, sd.V);
            const float3 anisoNormal = cross(anisoTangent, anisotropyB);
            const float anisoLen2 = dot(anisoNormal, anisoNormal);
            const float bendFactor = 1.f - anisotropyStrength * (1.f - props.roughness);
            const float bendFactor4 = (bendFactor * bendFactor) * (bendFactor * bendFactor);
            if (anisoLen2 > 1e-8f) envSpecN = normalize(lerp(anisoNormal * rsqrt(anisoLen2), N, bendFactor4));
        }
#endif
        const float3 R = reflect(-sd.V, envSpecN);
#if BRDF_MODEL == 0
        const float3 envAlbedo = props.specularReflectionAlbedo;
#else
        const float3 envAlbedo = energy.specularAlbedo;
#endif
        float3 envSpecular = float3(0.f);
        // Keep the environment lobe on the visible shading hemisphere, as for direct GGX.
        const bool frontEnvLobe = dot(N, sd.V) > kMinCosTheta;
#if BRDF_MODEL != 0
        const bool anisoEnvLobe = hasAnisotropy;
#else
        const bool anisoEnvLobe = false;
#endif
#if BRDF_MODEL == 0
        const float envSpecF90 = 1.f;
#else
        const float envSpecF90 = specularF90;
#endif
#ifdef UNWIRED_DIRECTIONAL_GLOSSY
        if (!anisoEnvLobe)
        {
            if (frontEnvLobe)
                envSpecular = evalUnwiredGlossySky(sd, N, R, props.roughness, props.specularReflectance, envSpecF90,
                                                   envAlbedo, energy.multiscatter, positionError);
        }
        else
#endif
        {
            float3 radiance = frontEnvLobe ? sampleEnvSpecularRadiance(envSpecN, R, props.roughness, anisoEnvLobe) : float3(0.f);
#ifdef SKY_SPECULAR_OCCLUSION
            const uint reflectionSeed = skyHash(pixel.x ^ skyHash(pixel.y ^ 0x2545f491u));
            radiance = occludeSkyReflection(sd, R, radiance, NoV, props.roughness, skyVis, reflectionSeed, skyBentN, positionError);
#elif ENV_SPEC_OCCLUSION
            radiance *= envReflectionVisibility(sd, R, props.roughness, positionError);
#endif
            envSpecular = radiance * envAlbedo;
        }
        specular += envSpecular * materialSpecAO;
#endif
#if BRDF_MODEL != 0
        // The dielectric specular layer over the diffuse (direct and env): Cycles' closure_layering_weight.
        diffuse *= energy.diffuseWeight;
        // WebFalcor: the clearcoat layer over everything above, attenuating it by 1 - c F(n_c . v, 1.5) (Cycles: the coat
        // closure's albedo estimate, closure_layering_weight), and its env reflection weighted by the same albedo.
        if (hasCoat)
        {
            const float coatNoV = saturate(dot(coatN, sd.V));
            const float coatFresnel = gScene.materials.bsdfCoatFresnel(coatNoV);
            float3 coatEnv = float3(0.f);
#if USE_ENV_LIGHT
            const float3 coatR = reflect(-sd.V, coatN);
            if (dot(shadingN, sd.V) > kMinCosTheta)
            {
#ifdef UNWIRED_DIRECTIONAL_GLOSSY
                coatEnv = evalUnwiredGlossySky(sd, coatN, coatR, coatRoughness, float3(0.04f), 1.f, float3(coatFresnel), float3(1.f), positionError);
#else
                float3 coatRadiance = sampleEnvSpecularRadiance(coatN, coatR, coatRoughness, false);
#ifdef SKY_SPECULAR_OCCLUSION
                coatRadiance = occludeSkyReflection(sd, coatR, coatRadiance, coatNoV, coatRoughness, skyVis,
                                                    skyHash(pixel.y ^ skyHash(pixel.x ^ 0x68bc21ebu)), skyBentN, positionError);
#elif ENV_SPEC_OCCLUSION
                coatRadiance *= envReflectionVisibility(sd, coatR, coatRoughness, positionError);
#endif
                coatEnv = coatRadiance * coatFresnel;
#endif
#ifndef SKY_INDIRECT_INPUT
                coatEnv *= gScene.materials.computeMaterialSpecularAO(coatNoV, diffuseAO, coatRoughness);
#endif
            }
#endif
            const float attenuation = 1.f - coatWeight * coatFresnel;
            diffuse *= attenuation;
            specular = specular * attenuation + coatWeight * (coatSpecular + coatEnv);
        }
        // Sheen on top of coat and base (Cycles' Principled order), layering everything below by 1 - max_c(weight).
        if (hasSheen)
        {
            const float sheenLayer = saturate(1.f - max(sheenWeight.r, max(sheenWeight.g, sheenWeight.b)));
            diffuse = diffuse * sheenLayer + sheenLight;
            specular *= sheenLayer;
        }
#endif
        // A material without active lobes (the glTF importer's KHR_materials_unlit) reflects nothing. The material
        // eval honours that, but the LambertGGX model and its env specular albedo do not, so drop both terms;
        // emission and the shadow visibility output stay.
        if (sd.mtl.getActiveLobes() == 0)
        {
            diffuse = float3(0.f);
            specular = float3(0.f);
        }
    }
    else
    {
#if USE_ENV_BACKGROUND
        const float3 bgDir = dot(rayDir, rayDir) > 1e-8f ? rayDir : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
#if defined(ENV_BACKGROUND_MAP_INPUT)
        other = max(gEnvBackgroundMap.SampleLevel(gEnvBackgroundSampler, world_to_latlong_map(normalize(bgDir)), 0.f).rgb, float3(0.f));
#elif defined(ENV_BACKGROUND_PREFILTERED)
        other = max(gEnvPrefiltered.SampleLevel(gEnvPrefilteredSampler, normalize(bgDir), 0.f).rgb, float3(0.f));
#else
        other = gScene.envMap.eval(bgDir);
#endif
#endif
    }

    gOutputColor.Store(pixel, float4(diffuse + specular + other, 1.f));
    if (is_valid(gVisibility)) gVisibility.Store(pixel, visOut);
    if (is_valid(gDiffuse)) gDiffuse.Store(pixel, float4(diffuse, 1.f));
    if (is_valid(gSpecular)) gSpecular.Store(pixel, float4(specular, 1.f));
}
