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
 *  BRDF_MODEL          0 = scene material eval for direct light (IMaterialInstance::eval; for Standard materials the
 *                          Principled v2 BSDF of StandardMaterialInstance, A211 phase 2) and the material's own
 *                          directional albedos for env light
 *                      1 = the same material BSDF for direct light, split into diffuse / specular
 *                          (StandardMaterialInstance.evalComponents, A211 phase 3), with the Principled energy terms and
 *                          layers applied to the env light; to be unified with 0 in A211 phase 4
 *  SHADOW_MODE         0 = none, 1 = shadow map (cascaded, PCF), 2 = ray traced (SceneRayQuery)
 *  RT_LIGHT_VISIBILITY (SHADOW_MODE 1 with scene geometry) every light the shadow map does not cover is ray traced
 *  USE_ANALYTIC_LIGHTS / USE_ENV_LIGHT / USE_ENV_BACKGROUND / USE_EMISSIVE  (0/1)
 *  SAMPLED_SKY_GGX       samples specular visibility at the shading receiver independently of SHADOW_MODE.
 *  LEGACY_SKY_FALLBACK   supplies SH diffuse in the historical unwired sky profile.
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
#include "RenderPasses/RasterLighting/EnvPrefilter.slangh"
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import WebFalcor.Scene.BoundedRayOrigin;
import WebFalcor.Scene.ShadowTerminator;
#include "RenderPasses/RasterLighting/SkyEnvironment.slangh"

#ifndef SHADOW_TERMINATOR_GEOMETRY_OFFSET
#define SHADOW_TERMINATOR_GEOMETRY_OFFSET 0.1
#endif
#if SHADOW_MODE == 2 || SAMPLED_SKY_GGX || RT_LIGHT_VISIBILITY
import Scene.RaytracingInline;
#endif
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Materials.StandardMaterialInstance;
import Rendering.Lights.LightHelpers;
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
    return !traverseBvhFiltered(ray, true, filter, instance, primitive, barycentrics, t, defaultFrameMotionTime(), RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH);
}
#endif


cbuffer CB
{
    uint gSkySpecularSamples;
    uint gSkySpecularSeed;
    uint gSkyUnitVisibility;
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
#if SKY_INDIRECT_SPECULAR
Texture2D<float4> gSkyBounce;      // SkyVisibility.skyBounce (.rgb = bounced radiance from occluded directions, .a = occluded fraction)
#endif
#ifdef ENV_BACKGROUND_MAP_INPUT
Texture2D<float4> gEnvBackgroundMap;
SamplerState gEnvBackgroundSampler;
#endif
#ifdef AO_INPUT
Texture2D<float4> gAO; // SSAO or ContactAO visibility in red for the SH sky path.
#endif
#ifdef AO_BENT_NORMAL_INPUT
Texture2D<float4> gBentNormal; // SSAO.bentNormal (.xyz = unit world-space bent normal for SH sky AO).
#endif
#if USE_SURFACE_WETNESS
#include "RenderPasses/Weather/SurfaceWetness.slangh"
Texture2D<float4> gWetnessMap; // SurfaceWetness.wetnessMap (.r=wet, .g=puddle, .b=diffuseScale, .a=glossScale)
Texture2D<float4> gWetNormal;  // SurfaceWetness.wetNormal (.xyz=wet world normal, .w=puddleRoughness or <0)
#endif

WTexture2D<float4> gOutputColor;
WTexture2D<float> gVisibility;     // optional: visibility of the shadowed light
WTexture2D<float4> gSharpLocal;
WTexture2D<float4> gSharpDistant;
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

#if defined(SCENE_HAS_ALPHA_BLEND) && (SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY)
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
                                 instance, primitive, barycentrics, hitT, defaultFrameMotionTime())) return transmittance;
        TriangleHit hit;
        hit.instanceID.index = instance;
        hit.primitiveIndex = primitive;
        hit.barycentrics = barycentrics;
        const uint materialID = gScene.getMaterialID(hit.instanceID);
        const MaterialHeader header = gScene.materials.getMaterialHeader(materialID);
        // KHR_materials_unlit is camera-only (Blender Light Path "Is Camera Ray" mix, A387): shadow rays pass through (opacity 0: step past the hit without attenuating).
        const bool unlit = header.isUnlit();
        if (!unlit && !header.isAlphaBlend()) return blendOnly ? transmittance : 0.f;
        StaticVertexData vertices[3];
        const VertexData vertex = gScene.getVertexData(hit, vertices);
        const float alpha = unlit ? 0.f : gScene.materials.getBaseColorAlpha(vertex, materialID, ExplicitLodTextureSampler(0.f));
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
#if defined(SCENE_HAS_ALPHA_BLEND) && (RT_LIGHT_VISIBILITY)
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
    // Alpha-masked cutouts survive a mip-0 alphaTest; keep mip 0 so unpremultiplied transparent border texels never bleed (A388).
    if (sd.mtl.getAlphaMode() == AlphaMode::Mask) return -64.f;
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

#ifdef LEGACY_SKY_FALLBACK
#ifdef ENV_IRRADIANCE_SH_INPUT
StructuredBuffer<float4> gEnvIrradianceSH;

float3 shIrradiance(float3 n)
{
    return evalEnvIrradianceSH(gEnvIrradianceSH, n);
}
#else
#include "RenderPasses/RasterLighting/LegacySkySH.slangh"
float3 shIrradiance(float3 n) { return legacySkyIrradiance(n); }
#endif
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

#if SAMPLED_SKY_GGX
#define SAMPLED_SKY_MULTI_BOUNCE 1
#include "RenderPasses/RasterLighting/SampledSkyGGX.slangh"
#endif

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex)
{
#ifdef NEED_WORKGROUP_ENV_SH
    initWorkgroupEnvSH(groupIndex, gEnvSpecLodScale);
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
    float3 sharpLocal = float3(0.f), sharpDistant = float3(0.f);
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
#if BRDF_MODEL != 0
        // A211 phase 3: direct analytic light is the material BSDF itself (StandardMaterialInstance.evalComponents: Principled v2,
        // coat, sheen, anisotropy and thin/diffuse transmission layered as in the path tracer). It is accumulated apart from the
        // env terms below, which this model layers afterwards (the BSDF's own layering must not be applied twice).
        float3 directDiffuse = float3(0.f), directSpecular = float3(0.f);
        StandardMaterialInstance smi;
        const bool stdMtl = gScene.materials.getStandardMaterialInstance(sd, lod, hints, smi);
#endif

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
        float3 shadingN = props.guideNormal;
#else
        // A1c (always on since render-fix step 5; the backFaceShadingNormal switch is gone). glTF and the material's own
        // flipShadingNormal reverse the normal on back faces of double-sided materials, as Cycles reverses N and Ng on
        // every back face (kernel/geom/shader_data.h, 4.4.3) and three.js / Filament / Babylon flip with gl_FrontFacing:
        // normals that oppose the winding then face away from the viewer and shade black, as in Blender (DEV a1cquads
        // Q1/Q3, NEMO 8969738). The env lobes obey the view hemisphere for the same reason (below). The earlier COMPAT
        // regressions with A1c were the missing pieces it exposed (sky occlusion, bounce, rough specular occlusion; render-fix
        // ROOT_CAUSE_PLAN P3/P4), not the flip.
        float3 shadingN = (!sd.frontFacing && (sd.mtl.isDoubleSided() || sd.mtl.isTwoSidedShading())) ? -sd.frame.N : sd.frame.N;
#endif
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
        if (!gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0))
        {
            lobeMetallic = 1.f;
            lobeDielectricF0 = float3(0.f);
        }
#if USE_SURFACE_WETNESS
        {
            const WetnessSample wet = decodeSurfaceWetness(gWetnessMap[pixel], gWetNormal[pixel]);
            if (wet.isActive())
            {
                props.diffuseReflectionAlbedo *= wet.diffuseScale;
                props.roughness = applyWetnessRoughness(props.roughness, wet);
                lobeDielectricF0 = applyWetnessF0(lobeDielectricF0, wet);
                props.specularReflectance = lerp(lobeDielectricF0, lobeBase, lobeMetallic);
                shadingN = applyWetnessNormal(shadingN, wet);
#if BRDF_MODEL != 0
                if (stdMtl)
                {
                    smi.data.diffuse *= wet.diffuseScale;
                    smi.data.roughness = props.roughness;
                    smi.data.specular = props.specularReflectance;
                    smi.energy.specularDielectricF0 = lobeDielectricF0;
                    smi.sf = rebuildWetShadingFrame(smi.sf, shadingN);
                    const float3 wetSpecN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, smi.sf.N);
                    const PrincipledEnergy wetSpecE = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(wetSpecN, sd.V));
                    const PrincipledEnergy wetDiffE = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(smi.sf.N, sd.V));
                    smi.energy.specularMultiscatter = wetSpecE.multiscatter;
                    smi.energy.specularAlbedo = wetSpecE.specularAlbedo;
                    smi.energy.diffuseLayerWeight = wetDiffE.diffuseWeight;
                }
#endif
            }
        }
#endif
#if ADJUST_VBUFFER_SHADING_NORMALS
        const float3 specularN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, shadingN);
#else
        const float3 specularN = shadingN;
#endif
        const PrincipledEnergy energy = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(shadingN, sd.V));
        const PrincipledEnergy specEnergy = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(specularN, sd.V));
        const float specularF90 = gScene.materials.getSpecularF90(sd.materialID, sd.uv, sd.uv1, lod);
#if BRDF_MODEL != 0
        // WebFalcor: glTF KHR_materials_specular F90 and KHR_materials_clearcoat for the LambertGGX model (the material
        // BRDF gets both from the material instance). The coat uses the shading normal, as LambertGGX does.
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
#if ADJUST_VBUFFER_SHADING_NORMALS
        coatN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, coatN);
#endif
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
        const float3 projAnisoT = rawAnisoT - specularN * dot(specularN, rawAnisoT);
        const float3 anisotropyT = dot(projAnisoT, projAnisoT) > 1e-8f ? normalize(projAnisoT) : sd.frame.T;
        const float3 anisotropyB = normalize(cross(specularN, anisotropyT));
        float3 iridEnvAlbedo = specEnergy.specularAlbedo;
#ifdef SCENE_HAS_IRIDESCENCE
        if (gScene.materials.isBasicMaterial(sd.materialID))
        {
            float iridFactor, iridIor, iridThickness;
            const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
            if (gScene.materials.getIridescenceExtension(md, gScene.materials.getDefaultTextureSampler(sd.materialID), sd.uv, sd.uv1, lod, iridFactor, iridIor, iridThickness))
            {
                const float outsideIor = lerp(1.f, 1.5f, coatWeight);
                const float NoVSpec = saturate(dot(specularN, sd.V));
                const float m = saturate(lobeMetallic);
                const float3 iridD = evalIridescenceFresnel(outsideIor, iridIor, NoVSpec, iridThickness, lobeDielectricF0);
                const float3 iridM = evalIridescenceFresnel(outsideIor, iridIor, NoVSpec, iridThickness, lobeBase);
                iridEnvAlbedo = lerp(specEnergy.specularAlbedo, m * iridM + (1.f - m) * iridD, iridFactor);
            }
        }
#endif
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
#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
            // A401: a sun with an angular size is cone sampled with ray-traced visibility, also in ShadowMap mode (the cascaded
            // shadow map only covers suns without an explicit size: CascadedShadowMap.findLight; tangent.x marks a sized sun).
            const bool softSun = light.type == uint(LightType::Distant) && light.tangent.x != 0.f && light.cosSubtendedAngle < 1.f && light.shadowDisabled == 0u;
#else
            const bool softSun = false;
#endif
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
                if (stdMtl)
                {
                    const BSDFComponents bc = smi.evalComponents(sd, ls.dir, sg);
                    directDiffuse += bc.diffuse * ls.Li * (vis / float(sampleCount));
                    directSpecular += bc.specular * ls.Li * (vis / float(sampleCount));
                }
                else directDiffuse += mi.eval(sd, ls.dir, sg) * ls.Li * (vis / float(sampleCount));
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
#if SKY_INDIRECT_SPECULAR
        const float3 skyIndirectRadiance = max(gSkyBounce[pixel].rgb, float3(0.f));
#else
        const float3 skyIndirectRadiance = float3(0.f);
#endif
#ifdef SKY_INDIRECT_INPUT
        // Traced SkyVisibility already computes geometric sky occlusion; do not double-occlude with baked material AO (A199 B1).
        const float materialSpecAO = 1.f;
        const float4 skyIn = gSkyIndirect[pixel];
        const float3 indirectIrradiance = skyIn.rgb;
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
        const float materialSpecAO = gScene.materials.computeMaterialSpecularAO(saturate(dot(specularN, sd.V)), diffuseAO, props.roughness);
        diffuse += props.diffuseReflectionAlbedo * shIrradiance(aoDiffuseN) * M_1_PI * diffuseAO;
#if BRDF_MODEL != 0
        if (hasSheen) sheenLight += sheenWeight * shIrradiance(aoDiffuseN) * M_1_PI * diffuseAO;
#endif
#endif
        // Bent-normal env reflection for KHR_materials_anisotropy (three.js / Khronos glTF-Sample-Renderer): bend N
        // towards V in the rougher T-N plane (orthogonal to the smoother bitangent B), leaving the B-N plane sharp.
        float3 envSpecN = specularN;
#if BRDF_MODEL != 0
        if (hasAnisotropy)
        {
            const float3 anisoTangent = cross(anisotropyB, sd.V);
            const float3 anisoNormal = cross(anisoTangent, anisotropyB);
            const float anisoLen2 = dot(anisoNormal, anisoNormal);
            const float bendFactor = 1.f - anisotropyStrength * (1.f - props.roughness);
            const float bendFactor4 = (bendFactor * bendFactor) * (bendFactor * bendFactor);
            if (anisoLen2 > 1e-8f) envSpecN = normalize(lerp(anisoNormal * rsqrt(anisoLen2), specularN, bendFactor4));
        }
#endif
        float3 R = reflect(-sd.V, envSpecN);
#if BRDF_MODEL == 0
        const float3 envAlbedo = props.specularReflectionAlbedo;
#else
        const float3 envAlbedo = iridEnvAlbedo;
#endif
        float3 envSpecular = float3(0.f);
        // Keep the environment lobe on the visible shading hemisphere, as for direct GGX.
        const bool frontEnvLobe = dot(specularN, sd.V) > kMinCosTheta;
#if BRDF_MODEL != 0
        const bool anisoEnvLobe = hasAnisotropy;
#else
        const bool anisoEnvLobe = false;
#endif
        const float envSpecF90 = specularF90;
        if (frontEnvLobe)
        {
            float3 radiance = sampleEnvSpecularRadiance(envSpecN, R, props.roughness, anisoEnvLobe);
#if SAMPLED_SKY_GGX
#if BRDF_MODEL != 0
            const SkyLobeFrame baseFrame = skyLobeFrame(sd, specularN, props.roughness, anisotropyDirection, anisotropyStrength);
#else
            const SkyLobeFrame baseFrame = skyBaseFrame(sd, specularN, props.roughness, lod);
#endif
            radiance = skyOpenLobe(baseFrame, sd.V, props.roughness,
#ifdef ENV_PREFILTERED_INPUT
                gEnvPrefilteredMaxLod,
#else
                gEnvSpecLodScale,
#endif
                R);
#if BRDF_MODEL != 0
            const float3 lobeMultiscatter = specEnergy.multiscatter;
#else
            const float3 lobeMultiscatter = float3(1.f);
#endif
            radiance = resolveSkyLobe(sd, baseFrame, R, props.roughness,
                                      lobeMetallic, props.specularReflectance, lobeDielectricF0, envSpecF90,
                                      envAlbedo, lobeMultiscatter,
                                      radiance, pixel, 0u, sharpLocal, sharpDistant, skyIndirectRadiance);
#if BRDF_MODEL == 0
            float share;
            float3 coatLocal, coatDistant;
#ifdef ENV_PREFILTERED_INPUT
            const float maxLod = gEnvPrefilteredMaxLod;
#else
            const float maxLod = gEnvSpecLodScale;
#endif
            const float3 coat = sampledCoatRadiance(sd, maxLod, pixel, 0u, 0u, 0u, share, coatLocal, coatDistant, skyIndirectRadiance);
            const float3 baseAlbedo = max(envAlbedo - share, float3(0.f));
            sharpLocal = sharpLocal * baseAlbedo + coatLocal * share;
            sharpDistant = sharpDistant * baseAlbedo + coatDistant * share;
            envSpecular = radiance * baseAlbedo + coat;
#else
            sharpLocal *= envAlbedo;
            sharpDistant *= envAlbedo;
            envSpecular = radiance * envAlbedo;
#endif
#else
            envSpecular = radiance * envAlbedo;
#endif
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
            float3 coatLocal = float3(0.f), coatDistant = float3(0.f);
            float3 coatEnv = float3(0.f);
#if USE_ENV_LIGHT
            const float3 coatR = reflect(-sd.V, coatN);
            if (dot(coatN, sd.V) > kMinCosTheta)
            {
                float3 coatRadiance = sampleEnvSpecularRadiance(coatN, coatR, coatRoughness, false);
#if SAMPLED_SKY_GGX
                coatRadiance = resolveSkyLobe(sd, skyLobeFrame(sd, coatN, coatRoughness, float2(1, 0), 0.f),
                                              coatR, coatRoughness, 0.f, float3(0.04f), float3(0.04f), 1.f,
                                              float3(coatFresnel), float3(1.f),
                                              coatRadiance, pixel, 1u, coatLocal, coatDistant, skyIndirectRadiance);
                coatEnv = coatRadiance * coatFresnel;
#else
                coatEnv = coatRadiance * coatFresnel;
#endif
#ifndef SKY_INDIRECT_INPUT
                coatEnv *= gScene.materials.computeMaterialSpecularAO(coatNoV, diffuseAO, coatRoughness);
#endif
            }
#endif
            const float attenuation = 1.f - coatWeight * coatFresnel;
            sharpLocal = attenuation * sharpLocal + coatWeight * coatFresnel * coatLocal;
            sharpDistant = attenuation * sharpDistant + coatWeight * coatFresnel * coatDistant;
            diffuse *= attenuation;
            specular = specular * attenuation + coatWeight * coatEnv;
        }
        // Sheen on top of coat and base (Cycles' Principled order), layering everything below by 1 - max_c(weight).
        if (hasSheen)
        {
            const float sheenLayer = saturate(1.f - max(sheenWeight.r, max(sheenWeight.g, sheenWeight.b)));
            diffuse = diffuse * sheenLayer + sheenLight;
            sharpLocal *= sheenLayer;
            sharpDistant *= sheenLayer;
            specular *= sheenLayer;
        }
        diffuse += directDiffuse;
        specular += directSpecular;
#endif
        // A material without active lobes (the glTF importer's KHR_materials_unlit) reflects nothing. The material
        // eval honours that, but the LambertGGX model and its env specular albedo do not, so drop both terms;
        // emission and the shadow visibility output stay.
        if (sd.mtl.getActiveLobes() == 0)
        {
            diffuse = float3(0.f);
            specular = sharpLocal = sharpDistant = float3(0.f);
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
    if (is_valid(gSharpLocal)) gSharpLocal.Store(pixel, float4(sharpLocal, 1.f));
    if (is_valid(gSharpDistant)) gSharpDistant.Store(pixel, float4(sharpDistant, 1.f));
    if (is_valid(gDiffuse)) gDiffuse.Store(pixel, float4(diffuse, 1.f));
    if (is_valid(gSpecular)) gSpecular.Store(pixel, float4(specular, 1.f));
}
