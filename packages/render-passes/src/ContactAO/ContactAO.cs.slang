/** Trace the cosine-weighted hemisphere above a visible triangle. */
#include "Scene/SceneDefines.slangh"

import Scene.Shading;
import Scene.RaytracingInline;
import Utils.Geometry.GeometryHelpers;

cbuffer CB
{
    uint2 gFrameDim;
    float gRadius;
    uint gSamples;
};

Texture2D<PackedHitInfo> gVBuffer;
RWTexture2D<float4> gOutput;

// Golden angle in radians. Evenly space the sample areas over a disk
// and lift them to the hemisphere for cosine-weighted integration.
static const float kGoldenAngle = 2.39996323f;

/** Emissive fixtures fill their own contact shadows. Keep alpha coverage for other surfaces. */
struct ContactBlockerFilter : ITriangleHitFilter
{
    bool accept(const uint instance, const uint primitive, const float2 barycentrics, const float t)
    {
        GeometryInstanceID id;
        id.index = instance;
        const uint material = gScene.getMaterialID(id);
        if (gScene.materials.getMaterialHeader(material).isEmissive()) return false;
        AlphaTestHitFilter alpha = { true };
        return alpha.accept(instance, primitive, barycentrics, t);
    }
};

float contactVisibility(float3 position, float3 normal)
{
    const float3 axis = abs(normal.z) < 0.99f ? float3(0, 0, 1) : float3(0, 1, 0);
    const float3 tangent = normalize(cross(axis, normal));
    const float3 bitangent = cross(normal, tangent);
    const float3 origin = computeRayOrigin(position, normal);

    float occlusion = 0.f;
    for (uint sampleIndex = 0; sampleIndex < gSamples; ++sampleIndex)
    {
        const float area = (float(sampleIndex) + 0.5f) / float(gSamples);
        const float angle = float(sampleIndex) * kGoldenAngle;
        const float radius = sqrt(area);
        const float3 direction = radius * (cos(angle) * tangent + sin(angle) * bitangent) +
            sqrt(1.f - area) * normal;
        const Ray ray = Ray(origin, direction, 0.f, gRadius);
        SceneRayQuery<1> query;
        float hitDistance;
        ContactBlockerFilter blocker;
        if (query.traceRayFiltered(ray, blocker, hitDistance).isValid())
        {
            // Emphasize true contact and fade smoothly to zero at the radius.
            const float weight = saturate(1.f - hitDistance / gRadius);
            occlusion += weight * weight;
        }
    }
    return 1.f - occlusion / float(gSamples);
}

[numthreads(8, 8, 1)]
void main(uint3 threadID : SV_DispatchThreadID)
{
    const uint2 pixel = threadID.xy;
    if (any(pixel >= gFrameDim)) return;
    float visibility = 1.f;
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (hit.isValid() && hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangle = hit.getTriangleHit();
        const VertexData vertex = gScene.getVertexData(triangle);
        const float3 rayDirection = gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
        const uint material = gScene.getMaterialID(triangle.instanceID);
        const ShadingData shading = gScene.materials.prepareShadingData(vertex, material, -rayDirection);
        visibility = contactVisibility(shading.posW, shading.getOrientedFaceNormal());
    }
#endif
    gOutput[pixel] = float4(visibility, visibility, visibility, 1.f);
}
