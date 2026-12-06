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

cbuffer CB
{
    uint2 gFrameDim;
    float gEnvSpecLodScale;
    uint _pad0;
};

Texture2D<uint4> gVBuffer;
Texture2D<float4> gViewW;
StructuredBuffer<float4> gEnvSH;
RWTexture2D<float4> gSkyIndirect;

#if HAS_FINITE_EMITTERS
uint areaSampleHash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
#endif

float3 shIrradiance(float3 n)
{
    const float A0 = M_PI, A1 = 2.f * M_PI / 3.f, A2 = M_PI / 4.f;
    float3 E = A0 * 0.282095f * gEnvSH[0].rgb;
    E += A1 * 0.488603f * (n.y * gEnvSH[1].rgb + n.z * gEnvSH[2].rgb + n.x * gEnvSH[3].rgb);
    E += A2 * (1.092548f * (n.x * n.y * gEnvSH[4].rgb + n.y * n.z * gEnvSH[5].rgb + n.x * n.z * gEnvSH[7].rgb)
               + 0.315392f * (3.f * n.z * n.z - 1.f) * gEnvSH[6].rgb + 0.546274f * (n.x * n.x - n.y * n.y) * gEnvSH[8].rgb);
    return max(E, float3(0.f));
}

float computePrimaryRayConeLod(const uint2 pixel, const HitInfo hit, const ShadingData sd, const float3 rayDir)
{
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
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif

    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid())
    {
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
    const SkyVisibilityResult sky = sampleSkyVisibilityGrid(sd, shadingN, pixel, kSkyGrid, origin);
    gSkyIndirect[pixel] = float4(sky.irradianceVisible + sky.irradianceBounce, sky.visibility);
#else
    gSkyIndirect[pixel] = float4(0.f, 0.f, 0.f, 1.f);
#endif
}
