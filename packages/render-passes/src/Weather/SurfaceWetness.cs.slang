/**
 * SurfaceWetness (A405 / G71): pre-lighting wet surface, puddle, and animated rain-ripple field computed from
 * the primary V-buffer (shared by both PathTracer and DeferredLighting).
 *
 * Outputs:
 *  - gWetnessMap: (wet, puddle, diffuseScale = 1 - darkening*max(wet,puddle), glossScale = 1 - gloss*wet)
 *  - gWetNormal : (modified world shading normal xyz, puddleRoughness or -1 when dry/background)
 *
 * Ideas: wet-surface darkening and gloss after S. Lagarde, "Water drop 2b - Dynamic rain and its effects" (2013);
 * written cleanly for this pass.
 */
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import Scene.Material.ShadingUtils;
import Rendering.Materials.TexLODHelpers;

#ifndef RAIN_USE_OCCLUSION_MAP
#define RAIN_USE_OCCLUSION_MAP 0
#endif

#if WET_SKY_OCCLUSION
#include "RenderPasses/RasterLighting/Visibility.slangh"
#elif RAIN_USE_OCCLUSION_MAP
#include "RenderPasses/Weather/RainOcclusion.slangh"
#endif

#define is_valid(name) (is_valid_##name != 0)

cbuffer CB
{
    uint2 gFrameDim;
    uint gSeed;
    float gTime;
    float3 gUp;
    float gWetness;
    float3 gT1;
    float gSideWetness;
    float3 gT2;
    float gDarkening;
    float gGloss;
    float gPuddleCoverage;
    float gPuddleEdge;
    float gPuddleScale;
    float gPuddleUpMin;
    float gPuddleRoughness;
    float gRippleStrength;
    float gRippleScale;
    float gRippleRate;
    float _pad0;
    float _pad1;
};

Texture2D<uint4> gVBuffer;
Texture2D<float4> gViewW;
RWTexture2D<float4> gWetnessMap;
RWTexture2D<float4> gWetNormal;

uint pcg(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float hash2(int2 c, uint salt)
{
    return float(pcg(uint(c.x) * 73856093u ^ pcg(uint(c.y) * 19349663u ^ pcg(gSeed * 83492791u + salt))) >> 8) * (1.f / 16777216.f);
}

float valueNoise(float2 x, uint salt)
{
    const float2 i = floor(x);
    const float2 f = x - i;
    const float2 s = f * f * (3.f - 2.f * f);
    const int2 c = int2(i);
    const float a = hash2(c, salt), b = hash2(c + int2(1, 0), salt);
    const float cc = hash2(c + int2(0, 1), salt), d = hash2(c + int2(1, 1), salt);
    return lerp(lerp(a, b, s.x), lerp(cc, d, s.x), s.y);
}

float fbm(float2 x)
{
    float v = 0.f, a = 0.5f, n = 0.f;
    for (uint o = 0; o < 4u; o++)
    {
        v += a * valueNoise(x, o);
        n += a;
        a *= 0.5f;
        x = x * 2.03f + float2(17.1f, 9.7f);
    }
    return v / n;
}

float smoothstep01(float e0, float e1, float x)
{
    const float t = saturate((x - e0) / max(e1 - e0, 1e-6f));
    return t * t * (3.f - 2.f * t);
}

float3 ripples(float2 q)
{
    float3 acc = float3(0.f);
    const float cell = max(gRippleScale, 1e-4f);
    for (uint layer = 0; layer < 2u; layer++)
    {
        const float2 g = q / cell + float2(0.37f, 0.71f) * float(layer);
        const int2 c0 = int2(floor(g));
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                const int2 c = c0 + int2(dx, dy);
                const uint salt = 100u + 10u * layer;
                const float2 centre = float2(c) + float2(hash2(c, salt), hash2(c, salt + 1u));
                const float tau = frac(gTime * gRippleRate + hash2(c, salt + 2u));
                const float2 o = (g - centre) * cell;
                const float d = length(o);
                const float r = tau * cell;
                const float wdt = 0.08f * cell;
                const float k = 6.2831853f / (0.12f * cell);
                const float x = d - r;
                const float env = exp(-(x * x) / (wdt * wdt)) * (1.f - tau);
                const float h = sin(k * x) * env;
                const float dh = (k * cos(k * x) - 2.f * x / (wdt * wdt) * sin(k * x)) * env;
                const float2 dir = d > 1e-6f ? o / d : float2(0.f);
                acc += float3(h, dh * dir) * 0.08f * cell;
            }
        }
    }
    return acc;
}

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

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint2 p = tid.xy;
    if (any(p >= gFrameDim)) return;

    const HitInfo hit = HitInfo(gVBuffer[p]);
    if (!hit.isValid() || (gWetness <= 0.f && gPuddleCoverage <= 0.f))
    {
        gWetnessMap[p] = float4(0.f, 0.f, 1.f, 1.f);
        gWetNormal[p] = float4(0.f, 0.f, 0.f, -1.f);
        return;
    }

    const float3 rayDir = is_valid(gViewW) ? -gViewW[p].xyz : gScene.camera.computeRayPinhole(p, gFrameDim).dir;
    const ShadingData sd = loadShadingData(hit, rayDir);
    let lod = ExplicitLodTextureSampler(0.f);
    uint hints = 0u;
#if ADJUST_VBUFFER_SHADING_NORMALS
    hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
    let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
    const BSDFProperties props = mi.getProperties(sd);
    const float3 N = normalize(props.guideNormal);
    const float u = dot(N, gUp);

    const float facing = u >= 0.f
        ? lerp(gSideWetness, 1.f, smoothstep01(0.f, 1.f, u))
        : gSideWetness * saturate(1.f + u);
    float wet = saturate(gWetness * facing);

    const float2 q = float2(dot(sd.posW, gT1), dot(sd.posW, gT2));
    float puddle = 0.f;
    if (gPuddleCoverage > 0.f && u > gPuddleUpMin)
    {
        const float n = fbm(q * gPuddleScale);
        const float edge = max(gPuddleEdge, 1e-4f);
        puddle = smoothstep01(gPuddleUpMin, 1.f, u) * smoothstep01(1.f - gPuddleCoverage, 1.f - gPuddleCoverage + edge, n);
    }

#if WET_SKY_OCCLUSION
    if (wet > 0.f || puddle > 0.f)
    {
        const float3 faceN = sd.getOrientedFaceNormal();
        const float3 origin = computeRayOrigin(sd.posW, faceN);
        const float skyVis = evalRayVisibility(origin, gUp, 1e6f);
        wet *= skyVis;
        puddle *= skyVis;
    }
#elif RAIN_USE_OCCLUSION_MAP
    if (wet > 0.f || puddle > 0.f)
    {
        const float skyVis = sampleRainOcclusion(sd.posW);
        wet *= skyVis;
        puddle *= skyVis;
    }
#endif

    const float w = max(wet, puddle);
    if (w <= 0.f)
    {
        gWetnessMap[p] = float4(0.f, 0.f, 1.f, 1.f);
        gWetNormal[p] = float4(N, -1.f);
        return;
    }

    float3 wetN = lerp(N, gUp, puddle);
    if (puddle > 0.f && gRippleStrength > 0.f)
    {
        const float3 rip = ripples(q);
        const float3 slopeW = rip.y * gT1 + rip.z * gT2;
        wetN -= gRippleStrength * puddle * slopeW;
    }
    wetN = normalize(wetN);

    const float diffuseScale = saturate(1.f - gDarkening * w);
    const float glossScale = saturate(1.f - gGloss * wet);
    gWetnessMap[p] = float4(wet, puddle, diffuseScale, glossScale);
    gWetNormal[p] = float4(wetN, gPuddleRoughness);
}
