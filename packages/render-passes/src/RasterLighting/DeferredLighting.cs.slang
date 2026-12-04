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
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"
#if BRDF_MODEL != 0
#include "RenderPasses/RasterLighting/PrincipledEnergy.slangh"
#endif

import Scene.Shading;
#if SHADOW_MODE == 2 || ENV_SPEC_OCCLUSION || defined(SKY_SPECULAR_OCCLUSION) || RT_LIGHT_VISIBILITY
import Scene.RaytracingInline;
#endif
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;
#ifdef LEGACY_DIRECTIONAL_GLOSSY
import Rendering.Materials.IsotropicGGX;
#endif
#ifdef D90_PRODUCTION_FRAME
import Scene.Material.ShadingUtils;
import Rendering.Materials.TexLODHelpers;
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
    float gEnvSpecLodScale;   ///< Env map lod = roughness * scale.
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
float sampleShadowMap(float3 posW, float3 faceN, float3 L)
{
    const uint count = csmCascadeCount();
    if (count == 0u) return 1.f;
    const float viewZ = dot(posW - gScene.camera.getPosition(), gCamForward);
    const float4 splits = csmSplits();
    uint c = 0;
    while (c + 1 < count && viewZ > splits[c]) c++;

    // Normal offset (in world units, scaled by the cascade's texel size), oriented to the light side.
    const float3 n = dot(faceN, L) >= 0.f ? faceN : -faceN;
    const float3 p = posW + n * (gNormalBias * csmTexelWorld()[c]);
    const float4 q = mul(csmViewProj(c), float4(p, 1.f));
    // Defence in depth for non-finite input (e.g. a NaN face normal): a NaN uv passes the range test below, and the
    // PCF would return NaN. Treat such a point as lit, like a point outside the cascade.
    if (!isAllFinite(q)) return 1.f;
    const float2 uv = float2(q.x * 0.5f + 0.5f, 0.5f - q.y * 0.5f);
    if (any(uv < 0.f) || any(uv > 1.f) || q.z > 1.f) return 1.f;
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
        const VertexData vertex = gScene.getVertexData(hit);
        const float alpha = gScene.materials.getBaseColorAlpha(vertex, materialID, ExplicitLodTextureSampler(0.f));
        transmittance *= (1.f - alpha);
        if (transmittance <= 1e-5f) return 0.f;
        const float3 stepN = dot(vertex.faceNormalW, dir) >= 0.f ? vertex.faceNormalW : -vertex.faceNormalW;
        rayOrigin = computeRayOrigin(rayOrigin + dir * hitT, stepN);
        remaining -= hitT;
    }
    return 0.f;
}
#endif

#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
/** Ray-traced visibility of a light sample (same ray setup as MinimalPathTracer's shadow rays). */
float traceLightVisibility(const ShadingData sd, const AnalyticLightSample ls)
{
    const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, ls.dir) >= 0.f ? sd.faceN : -sd.faceN);
#ifdef SCENE_HAS_ALPHA_BLEND
    return traceAlphaBlendVisibility(origin, ls.dir, ls.distance, false);
#else
    SceneRayQuery<1> query;
    const Ray ray = Ray(origin, ls.dir, 0.f, ls.distance);
#ifdef INSTANCE_CLIP
    return traceClippedVisibilityRay(ray) ? 1.f : 0.f;
#else
    return query.traceVisibilityRay(ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff) ? 1.f : 0.f;
#endif
#endif
}
#endif

float evalVisibility(const ShadingData sd, const AnalyticLightSample ls, uint lightIndex)
{
#if SHADOW_MODE == 1
    if (int(lightIndex) == csmLightIndex())
    {
        float vis = sampleShadowMap(sd.posW, sd.faceN, ls.dir);
#if defined(SCENE_HAS_ALPHA_BLEND) && (RT_LIGHT_VISIBILITY || defined(SKY_SPECULAR_OCCLUSION))
        if (vis > 0.f)
        {
            const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, ls.dir) >= 0.f ? sd.faceN : -sd.faceN);
            vis *= traceAlphaBlendVisibility(origin, ls.dir, ls.distance, true);
        }
#endif
        return vis;
    }
#if RT_LIGHT_VISIBILITY
    // render-fix P9: the lights the cascaded shadow map does not cover (point, spot, area, further suns) are shadowed by
    // a ray, as Cycles (the COMPAT oracle) shadows every light; before, they shone through walls and lamp housings.
    return traceLightVisibility(sd, ls);
#else
    return 1.f;
#endif
#elif SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
    // SHADOW_MODE 0 with RT_LIGHT_VISIBILITY: ShadowMap was requested but the shadow map covers no light (no
    // directional light): every light is ray traced (P9).
    return traceLightVisibility(sd, ls);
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

/// WebFalcor: the KHR_materials_clearcoat GGX reflection (F0 0.04, ior 1.5), times cos(theta_l).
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
    const float F = 0.04f + 0.96f * pow(1.f - VoH, 5.f);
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
StructuredBuffer<float4> gEnvSH;

float3 shIrradiance(float3 n)
{
    // E(n) = sum_l A_l sum_m L_lm Y_lm(n); A0 = pi, A1 = 2pi/3, A2 = pi/4 (Ramamoorthi & Hanrahan 2001).
    const float A0 = M_PI, A1 = 2.f * M_PI / 3.f, A2 = M_PI / 4.f;
    float3 E = A0 * 0.282095f * gEnvSH[0].rgb;
    E += A1 * 0.488603f * (n.y * gEnvSH[1].rgb + n.z * gEnvSH[2].rgb + n.x * gEnvSH[3].rgb);
    E += A2 * (1.092548f * (n.x * n.y * gEnvSH[4].rgb + n.y * n.z * gEnvSH[5].rgb + n.x * n.z * gEnvSH[7].rgb)
               + 0.315392f * (3.f * n.z * n.z - 1.f) * gEnvSH[6].rgb + 0.546274f * (n.x * n.x - n.y * n.y) * gEnvSH[8].rgb);
    return max(E, float3(0.f));
}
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
float3 occludeSkyReflection(const ShadingData sd, const float3 direction, const float3 radiance,
                            const float NoV, const float roughness, const float skyVisibility, const uint seed)
{
    const float weight = envSpecOcclusionWeight(roughness, gEnvSpecOcclusionMaxRoughness, gEnvSpecOcclusionFade != 0);
    if (!(weight > 0.f)) return radiance;
    const float3 occluded = skyReflection(sd, direction, radiance, NoV, roughness, skyVisibility, seed);
    return weight >= 1.f ? occluded : lerp(radiance, occluded, weight);
}
#endif

#if ENV_SPEC_OCCLUSION
// Pre-A125 mirror-ray visibility for graphs without an explicit sky input.
float envReflectionVisibility(const ShadingData sd, const float3 direction, const float roughness)
{
    const float weight = envSpecOcclusionWeight(roughness, gEnvSpecOcclusionMaxRoughness, gEnvSpecOcclusionFade != 0);
    if (!(weight > 0.f)) return 1.f;
    const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, direction) >= 0.f ? sd.faceN : -sd.faceN);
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

#ifdef LEGACY_DIRECTIONAL_GLOSSY
// The visible-normal PDF cancels D and the reflection Jacobian. Weight each sky direction by
// Fresnel and Smith G2 / G1(V). Rejected or blocked samples still count in the integral.
float3 integrateLegacyGlossySky(const ShadingData sd, const float3 N, const float roughness,
                                const float3 F0, const float F90)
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
    float3 radiance = float3(0.f);
    static const uint kSamples = 512u;
    for (uint i = 0u; i < kSamples; ++i)
    {
        const float2 u = float2((float(i) + 0.5f) / float(kSamples), frac((float(i) + 0.5f) * 0.61803398875f));
        float pdf;
        const float3 H = sampleGGX_VNDF(alpha, V, u, pdf);
        const float3 L = reflect(-V, H);
        if (L.z <= kMinCosTheta) continue;

        const float smithL = sqrt(L.z * L.z * (1.f - a2) + a2);
        const float weight = L.z * (NoV + smithV) / (L.z * smithV + NoV * smithL);
        const float3 direction = L.x * T + L.y * B + L.z * N;
        if (dot(faceN, direction) <= kMinCosTheta) continue;

        const float3 fresnel = lerp(F0, float3(F90), pow(1.f - saturate(dot(V, H)), 5.f));
#if ENV_SPEC_OCCLUSION
        const float visibility = envReflectionVisibility(sd, direction, roughness);
#else
        const float visibility = 1.f;
#endif
        radiance += weight * visibility * fresnel * gScene.envMap.eval(direction, 0.f);
    }
    return radiance / float(kSamples);
}

float3 evalLegacyGlossySky(const ShadingData sd, const float3 N, const float3 R, const float roughness,
                           const float3 F0, const float F90, const float3 directionalAlbedo, const float3 multiscatter)
{
    const float broadWeight = smoothstep(0.01f, 0.09f, roughness * roughness);
    float3 sharp = float3(0.f);
    if (broadWeight < 1.f)
    {
        sharp = gScene.envMap.eval(R, 0.f) * directionalAlbedo;
#if ENV_SPEC_OCCLUSION
        sharp *= envReflectionVisibility(sd, R, roughness);
#endif
    }
    if (broadWeight <= 0.f) return sharp;

    const float3 broad = integrateLegacyGlossySky(sd, N, roughness, F0, F90);
    // The broad integral contains single-scatter GGX. Apply the same energy compensation as direct lighting.
    return lerp(sharp, broad * multiscatter, broadWeight);
}
#endif

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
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
        const float3 geometricN = (!sd.frontFacing && sd.mtl.isDoubleSided()) ? -sd.frame.N : sd.frame.N;
        const float3 shadingN = props.guideNormal;
#else
        // A1c (always on since render-fix step 5; the backFaceShadingNormal switch is gone). glTF and the material's own
        // flipShadingNormal reverse the normal on back faces of double-sided materials, as Cycles reverses N and Ng on
        // every back face (kernel/geom/shader_data.h, 4.4.3) and three.js / Filament / Babylon flip with gl_FrontFacing:
        // normals that oppose the winding then face away from the viewer and shade black, as in Blender (DEV a1cquads
        // Q1/Q3, NEMO 8969738). The env lobes obey the view hemisphere for the same reason (below). The earlier COMPAT
        // regressions with A1c were the missing pieces it exposed (sky occlusion, bounce, rough specular occlusion; render-fix
        // ROOT_CAUSE_PLAN P3/P4), not the flip.
        const float3 shadingN = (!sd.frontFacing && sd.mtl.isDoubleSided()) ? -sd.frame.N : sd.frame.N;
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
        // KHR_materials_sheen as Cycles' Principled sheen (render-fix step 9, PrincipledEnergy.slangh): Zeltner LTC lobe,
        // tint = sheenColor, layered on top of coat and base by 1 - max_c(tint * albedo).
        float3 sheenTint = float3(0.f);
        float sheenRoughness = 0.f;
        bool hasSheen = false;
        if (gScene.materials.isBasicMaterial(sd.materialID))
        {
            const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
            hasSheen = gScene.materials.getSheenExtension(md, gScene.materials.getDefaultTextureSampler(sd.materialID), sd.uv, sd.uv1, lod, sheenTint, sheenRoughness);
        }
        PrincipledSheen sheen = evalPrincipledSheen(shadingN, sd.V, sheenRoughness);
        const float3 sheenWeight = hasSheen ? sheenTint * sheen.albedo : float3(0.f);
        float3 sheenLight = float3(0.f);
        // Principled energy (PrincipledEnergy.slangh): multiscatter GGX, the dielectric specular layered over the diffuse,
        // and the lobes' directional albedo as the env specular weight, as Cycles' Principled BSDF (the COMPAT oracle).
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
        gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0);
        const PrincipledEnergy energy = evalPrincipledEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(shadingN, sd.V));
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
                const float vis = light.shadowDisabled != 0u ? 1.f : evalVisibility(sd, ls, i);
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
        const float3 N = shadingN;
        const float NoV = saturate(dot(N, sd.V));
#ifdef SKY_INDIRECT_INPUT
        // Traced SkyVisibility already computes geometric sky occlusion; do not double-occlude with baked material AO (A199 B1).
        const float materialAO = 1.f;
        const float materialSpecAO = 1.f;
        const float4 skyIn = gSkyIndirect[pixel];
        const float3 indirectIrradiance = skyIn.rgb;
        const float skyVis = skyIn.a;
        diffuse += props.diffuseReflectionAlbedo * indirectIrradiance * M_1_PI;
#if BRDF_MODEL != 0
        // The sheen lobe is broad (normalised LTC): its env light is its albedo times the same irradiance / pi.
        if (hasSheen) sheenLight += sheenWeight * indirectIrradiance * M_1_PI;
#endif
#else
        // SH-only path (no traced sky occlusion): apply glTF 2.0 occlusionTexture to indirect/env lighting only (A199).
        const float materialAO = gScene.materials.getOcclusion(sd.materialID, sd.uv, sd.uv1, lod);
        const float materialSpecAO = gScene.materials.computeMaterialSpecularAO(NoV, materialAO, props.roughness);
        diffuse += props.diffuseReflectionAlbedo * shIrradiance(N) * M_1_PI * materialAO;
#if BRDF_MODEL != 0
        if (hasSheen) sheenLight += sheenWeight * shIrradiance(N) * M_1_PI * materialAO;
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
#ifdef LEGACY_DIRECTIONAL_GLOSSY
        if (!hasAnisotropy)
        {
            if (frontEnvLobe)
                envSpecular = evalLegacyGlossySky(sd, N, R, props.roughness, props.specularReflectance, specularF90,
                                                  envAlbedo, energy.multiscatter);
        }
        else
#endif
        {
            float3 radiance = frontEnvLobe ? gScene.envMap.eval(R, props.roughness * gEnvSpecLodScale) : float3(0.f);
#ifdef SKY_SPECULAR_OCCLUSION
            const uint reflectionSeed = skyHash(pixel.x ^ skyHash(pixel.y ^ 0x2545f491u));
            radiance = occludeSkyReflection(sd, R, radiance, NoV, props.roughness, skyVis, reflectionSeed);
#elif ENV_SPEC_OCCLUSION
            radiance *= envReflectionVisibility(sd, R, props.roughness);
#endif
            envSpecular = radiance * envAlbedo;
        }
        specular += envSpecular * materialSpecAO;
#endif
#if BRDF_MODEL != 0
        // The dielectric specular layer over the diffuse (direct and env): Cycles' closure_layering_weight.
        diffuse *= energy.diffuseWeight;
        // WebFalcor: the clearcoat layer over everything above, attenuating it by 1 - c E_coat (Cycles: the coat lobe's
        // directional albedo, closure_layering_weight), and its env reflection weighted by the same albedo.
        if (hasCoat)
        {
            const float coatNoV = saturate(dot(coatN, sd.V));
            const float coatFresnel = principledCoatAlbedo(coatRoughness, coatNoV);
            float3 coatEnv = float3(0.f);
#if USE_ENV_LIGHT
            const float3 coatR = reflect(-sd.V, coatN);
#ifdef LEGACY_DIRECTIONAL_GLOSSY
            if (dot(shadingN, sd.V) > kMinCosTheta)
                coatEnv = evalLegacyGlossySky(sd, coatN, coatR, coatRoughness, float3(0.04f), 1.f, float3(coatFresnel), float3(1.f));
#else
            coatEnv = gScene.envMap.eval(coatR, coatRoughness * gEnvSpecLodScale) * coatFresnel;
            if (dot(shadingN, sd.V) <= kMinCosTheta) coatEnv = float3(0.f); // same view-hemisphere rule as the base lobe
#ifdef SKY_SPECULAR_OCCLUSION
            coatEnv = occludeSkyReflection(sd, coatR, coatEnv / max(coatFresnel, 1e-6f), coatNoV, coatRoughness, skyVis,
                                             skyHash(pixel.y ^ skyHash(pixel.x ^ 0x68bc21ebu))) * coatFresnel;
#elif ENV_SPEC_OCCLUSION
            const float visible = envReflectionVisibility(sd, coatR, coatRoughness);
            if (visible < 1.f) coatEnv *= visible;
#endif
#endif
            coatEnv *= gScene.materials.computeMaterialSpecularAO(coatNoV, materialAO, coatRoughness);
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
        other = gScene.envMap.eval(rayDir);
#endif
    }

    gOutputColor.Store(pixel, float4(diffuse + specular + other, 1.f));
    if (is_valid(gVisibility)) gVisibility.Store(pixel, visOut);
    if (is_valid(gDiffuse)) gDiffuse.Store(pixel, float4(diffuse, 1.f));
    if (is_valid(gSpecular)) gSpecular.Store(pixel, float4(specular, 1.f));
}
