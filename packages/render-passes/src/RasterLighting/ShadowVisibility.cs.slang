/**
 * ShadowVisibility: unified Cycles-aligned per-pixel shadow visibility pass covering ALL analytic lights
 * (no 4-light cap; A410 / G09).
 *
 * Writes exact float32 visibility per (light, sampleIndex) slot into `gShadowVisibilityOut` in warp-coalesced
 * layout `slot * (frameDim.x * frameDim.y) + pixel.y * frameDim.x + pixel.x`, matching DeferredLighting's
 * exact loop order so connected ShadowVisibility -> DeferredLighting is bit-for-bit identical to unconnected
 * DeferredLighting.
 *
 * Optional `gOutput` (RGBA32Float) emits single-light AOV (vis, NdotL, distance, valid) for `gLightIndex`.
 */
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import Rendering.Lights.LightHelpers;
import Rendering.Materials.StandardMaterialInstance;
import Scene.Material.ShadingUtils;
import Rendering.Materials.TexLODHelpers;
import WebFalcor.Scene.BoundedRayOrigin;
import WebFalcor.Scene.ShadowTerminator;
import Utils.Sampling.SampleGenerator;

#define is_valid(name) (is_valid_##name != 0)

#ifndef SHADOW_MODE
#define SHADOW_MODE 2
#endif
#ifndef RT_LIGHT_VISIBILITY
#define RT_LIGHT_VISIBILITY 0
#endif
#ifndef SHADOW_TERMINATOR_GEOMETRY_OFFSET
#define SHADOW_TERMINATOR_GEOMETRY_OFFSET 0.1f
#endif
#ifndef HAS_FINITE_EMITTERS
#define HAS_FINITE_EMITTERS 0
#endif
#ifndef AREA_LIGHT_GRID
#define AREA_LIGHT_GRID 2
#endif
#ifndef SHADOW_VIS_MAX_TRANSPARENT_BOUNCES
#define SHADOW_VIS_MAX_TRANSPARENT_BOUNCES 8u
#endif
#ifndef ADJUST_VBUFFER_SHADING_NORMALS
#define ADJUST_VBUFFER_SHADING_NORMALS 1
#endif

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;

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
#endif

#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
#define SHADOW_VIS_NEED_RT 1
#else
#define SHADOW_VIS_NEED_RT 0
#endif
#include "RenderPasses/RasterLighting/ShadowVisibility.slangh"

cbuffer CB
{
    uint2 gFrameDim;
    int gLightIndex;
    float gDepthBias;
    float gNormalBias;
    int gPcfRadius;
    float3 gCamForward;
    uint gMaxTransparentBounces;
    uint gTotalSlots;
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gViewW;
#if SHADOW_MODE == 1
Texture2D<float> gShadowMap;
StructuredBuffer<float4> gCascadeData;
#endif
RWStructuredBuffer<float> gShadowVisibilityOut;
RWTexture2D<float4> gOutput;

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

float evalLightVis(const ShadingData sd, const AnalyticLightSample ls, uint lightIndex, const HitInfo hit)
{
#if SHADOW_MODE == 1
    if (int(lightIndex) == svCsmLightIndex(gCascadeData))
    {
        float vis = svSampleShadowMap(
            gShadowMap, gCascadeData, sd.posW, sd.faceN, ls.dir,
            gCamForward, gDepthBias, gNormalBias, gPcfRadius);
#if defined(SCENE_HAS_ALPHA_BLEND) && (RT_LIGHT_VISIBILITY)
        if (vis > 0.f)
        {
            const Ray ray = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, trianglePositionError(hit));
            vis *= svTraceShadowTransmittance(ray.origin, ray.dir, ray.tMax, gMaxTransparentBounces, true);
        }
#endif
        return vis;
    }
#if RT_LIGHT_VISIBILITY
    {
        const Ray shadow = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, trianglePositionError(hit));
        const Ray ray = applyShadowTerminatorGeometry(shadow, hit, sd, SHADOW_TERMINATOR_GEOMETRY_OFFSET, ls.distance == FLT_MAX);
        return svTraceShadowTransmittance(ray.origin, ray.dir, ray.tMax, gMaxTransparentBounces, false);
    }
#else
    return 1.f;
#endif
#elif SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
    {
        const Ray shadow = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, trianglePositionError(hit));
        const Ray ray = applyShadowTerminatorGeometry(shadow, hit, sd, SHADOW_TERMINATOR_GEOMETRY_OFFSET, ls.distance == FLT_MAX);
        return svTraceShadowTransmittance(ray.origin, ray.dir, ray.tMax, gMaxTransparentBounces, false);
    }
#else
    return 1.f;
#endif
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif
    const uint pixelCount = gFrameDim.x * gFrameDim.y;
    const uint pixelIdx = pixel.y * gFrameDim.x + pixel.x;

    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    float4 aovOut = float4(1.f, 0.f, 0.f, 0.f);

    if (!hit.isValid())
    {
        for (uint s = 0u; s < gTotalSlots; ++s)
            gShadowVisibilityOut[s * pixelCount + pixelIdx] = 1.f;
        if (is_valid(gOutput)) gOutput[pixel] = aovOut;
        return;
    }

    const float3 rayDir = is_valid(gViewW) ? -gViewW[pixel].xyz : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
    const ShadingData sd = loadShadingData(hit, rayDir);
    const float3 orientedFaceN = sd.getOrientedFaceNormal();
    const uint lightCount = gScene.getLightCount();

    uint slot = 0u;
    for (uint i = 0u; i < lightCount; ++i)
    {
        const LightData light = gScene.getLight(i);
#if HAS_FINITE_EMITTERS
        const bool isArea = light.type >= uint(LightType::Rect);
#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
        const bool softSun = light.type == uint(LightType::Distant) && light.tangent.x != 0.f && light.cosSubtendedAngle < 1.f && light.shadowDisabled == 0u;
#else
        const bool softSun = false;
#endif
        const uint sampleCount = (isArea || softSun) ? AREA_LIGHT_GRID * AREA_LIGHT_GRID : 1u;
#else
        const uint sampleCount = 1u;
#endif
        for (uint sampleIndex = 0u; sampleIndex < sampleCount; ++sampleIndex, ++slot)
        {
            AnalyticLightSample ls;
            bool valid = false;
#if HAS_FINITE_EMITTERS
            if (isArea)
            {
                const float2 uv = areaSamplePosition(pixel, i, sampleIndex);
                if (light.type == uint(LightType::Rect)) valid = sampleRectAreaLight(sd.posW, light, uv, ls);
                else if (light.type == uint(LightType::Disc)) valid = sampleDiscAreaLight(sd.posW, light, uv, ls);
                else valid = sampleSphereAreaLight(sd.posW, light, uv, ls);
            }
            else if (light.type == uint(LightType::Distant))
            {
                if (softSun) valid = sampleDistantLight(sd.posW, light, areaSamplePosition(pixel, i, sampleIndex), ls);
                else valid = sampleDirectionalLight(sd.posW, light, ls);
            }
            else
#endif
            {
                valid = evalLightApproximate(sd.posW, light, ls);
            }

            float vis = 1.f;
            if (valid)
            {
                vis = light.shadowDisabled != 0u ? 1.f : evalLightVis(sd, ls, i, hit);
                if (int(i) == gLightIndex && sampleIndex == 0u)
                {
                    aovOut = float4(vis, dot(orientedFaceN, ls.dir), ls.distance, 1.f);
                }
            }
            gShadowVisibilityOut[slot * pixelCount + pixelIdx] = vis;
        }
    }

    if (is_valid(gOutput)) gOutput[pixel] = aovOut;
}
