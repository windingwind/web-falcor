/**
 * WebFalcor primary-hit sky visibility + one-bounce indirect diffuse pass (render-fix V4).
 * Computes per-pixel traced sky visibility and one-bounce indirect irradiance over the primary G-buffer V-buffer
 * and outputs `gSkyIndirect` (RGBA32Float: .rgb = irradianceVisible + irradianceBounce, .a = visibility) over a
 * graph edge to DeferredLighting / StyleShade.
 */
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import WebFalcor.Scene.BoundedRayOrigin;
#include "RenderPasses/RasterLighting/SkyEnvironment.slangh"
import Scene.RaytracingInline;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;
import Scene.Material.ShadingUtils;
import Rendering.Materials.TexLODHelpers;

#define is_valid(name) (is_valid_##name != 0)

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;
#endif

#if RNG_MODE_WORLD_SPACE
#include "RenderPasses/RasterLighting/WorldRngSeed.slangh"
#endif

cbuffer CB
{
    uint2 gFrameDim;
    float gEnvSpecLodScale;
    float gWorldRngPixelScale;
    float3 gWorldRngOrigin;
    float gWorldRngQuantizeScale;
};

Texture2D<uint4> gVBuffer;
Texture2D<float4> gViewW;
RWTexture2D<float4> gSkyIndirect;
#if WRITE_SKY_BOUNCE
RWTexture2D<float4> gSkyBounce;
#endif
#if WRITE_BENT_NORMAL
RWTexture2D<float4> gBentNormal;
#endif

#if HAS_FINITE_EMITTERS
uint areaSampleHash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
#endif

#include "RenderPasses/RasterLighting/SelectedSkySH.slangh"
float3 shIrradiance(float3 n) { return selectedSkyIrradiance(n); }

float computePrimaryRayConeLod(const uint2 pixel, const HitInfo hit, const ShadingData sd, const float3 rayDir)
{
    if (sd.mtl.getAlphaMode() == AlphaMode::Mask) return -64.f;
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangleHit = hit.getTriangleHit();
        const VertexData v = gScene.getVertexDataRayCones(triangleHit.instanceID, triangleHit.primitiveIndex, triangleHit.getBarycentricWeights());
        const Ray ray0 = gScene.camera.computeRayPinhole(pixel, gFrameDim);
        const Ray ray1 = gScene.camera.computeRayPinhole(pixel + uint2(0, 1), gFrameDim);
        const float spreadAngle = asin(min(length(cross(ray0.dir, ray1.dir)), 1.f));
        const float width = distance(ray0.origin, sd.posW) * spreadAngle;
        const float cosine = max(abs(dot(rayDir, sd.faceN)), 1e-4f);
        const float lambda = v.coneTexLODValue + log2(max(width, 1e-12f) / cosine);
        return isfinite(lambda) ? clamp(lambda, -64.f, 64.f) : -64.f;
    }
#endif
    return -64.f;
}

#define SKY_ENV_LOD_SCALE gEnvSpecLodScale
#include "RenderPasses/RasterLighting/SkyVisibility.slangh"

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
void main(uint3 dispatchThreadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex)
{
#ifdef LEGACY_TEXTURED_SH
    initWorkgroupEnvSH(groupIndex, gEnvSpecLodScale);
#endif
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif

    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid())
    {
#if WRITE_BENT_NORMAL
        gBentNormal[pixel] = float4(0.f);
#endif
#if WRITE_SKY_BOUNCE
        gSkyBounce[pixel] = float4(0.f);
#endif
        gSkyIndirect[pixel] = float4(0.f, 0.f, 0.f, 1.f);
        return;
    }

    const float3 rayDir = is_valid(gViewW) ? -gViewW[pixel].xyz : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
    const ShadingData sd = loadShadingData(hit, rayDir);
    let lod = ExplicitRayConesLodTextureSampler(computePrimaryRayConeLod(pixel, hit, sd, rayDir));
    uint hints = 0u;
#if ADJUST_VBUFFER_SHADING_NORMALS
    hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
    let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
    const BSDFProperties props = mi.getProperties(sd);
    const float3 shadingN = props.guideNormal;

#if USE_ENV_LIGHT
    const float3 origin = offsetTriangleRayOrigin(sd, sd.getOrientedFaceNormal(), trianglePositionError(hit));
#if RNG_MODE_WORLD_SPACE
    uint worldSeed = 0u;
    bool hasWorldSeed = false;
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit th = hit.getTriangleHit();
        worldSeed = worldRngHashSeed(sd.posW, th.instanceID.index, th.primitiveIndex, gWorldRngOrigin, gWorldRngPixelScale, gWorldRngQuantizeScale);
        hasWorldSeed = true;
    }
#endif
    const SkyVisibilityResult sky = sampleSkyVisibilityGrid(sd, shadingN, pixel, kSkyGrid, origin, hasWorldSeed, worldSeed);
#else
    const SkyVisibilityResult sky = sampleSkyVisibilityGrid(sd, shadingN, pixel, kSkyGrid, origin);
#endif
#if WRITE_BENT_NORMAL
    gBentNormal[pixel] = float4(sky.bentNormal, 0.f);
#endif
#if WRITE_SKY_BOUNCE
    // Mean bounced radiance arriving from occluded directions (irradianceBounce = pi * (1 - V) * L_blocked).
    // Zero for open sky (occluded == 0) and for non-emissive black blockers (irradianceBounce == 0).
    const float occluded = max(1.f - sky.visibility, 0.f);
    const float3 bounceRadiance = occluded > 1e-4f ? sky.irradianceBounce / (M_PI * occluded) : float3(0.f);
    gSkyBounce[pixel] = float4(bounceRadiance, occluded);
#endif
    gSkyIndirect[pixel] = float4(sky.irradianceVisible + sky.irradianceBounce, sky.visibility);
#else
#if WRITE_SKY_BOUNCE
    gSkyBounce[pixel] = float4(0.f);
#endif
    gSkyIndirect[pixel] = float4(0.f, 0.f, 0.f, 1.f);
#endif
}
