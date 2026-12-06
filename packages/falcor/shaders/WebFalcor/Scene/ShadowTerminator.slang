#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import Utils.Math.Ray;
import WebFalcor.Scene.BoundedRayOrigin;

// Cycles 4.4.3, kernel/light/sample.h:164-194, uses two cosine ramps near grazing light.
float shadowTerminatorGeometryWeight(float shadingCosine, float geometryCosine, float cutoff)
{
    if (cutoff <= 0.f) return 0.f;
    return shadingCosine < cutoff
        ? saturate(2.f - (shadingCosine + geometryCosine) / cutoff)
        : saturate(1.f - geometryCosine / cutoff);
}

// Apply this only to a separated diffuse reflection contribution.
float shadowTerminatorDiffuseWeight(float cosine, float offset)
{
    if (offset <= 0.f || cosine <= 0.f) return 1.f;
    const float cosTheta = min(cosine, 1.f);
    const float shiftedAngle = acos(cosTheta) / (1.f - offset);
    return shiftedAngle < M_PI * 0.5f ? cos(shiftedAngle) / cosTheta : 0.f;
}

// Hanika's triangle-local displacement, using relative positions so the lift
// does not depend on world translation. The cutoff is applied separately.
float3 shadowTerminatorLift(const StaticVertexData vertices[3], float3 weights, float normalSide)
{
    if (all(vertices[0].normal == vertices[1].normal) && all(vertices[0].normal == vertices[2].normal))
        return float3(0.f);

    const float3 e1 = vertices[1].position - vertices[0].position;
    const float3 e2 = vertices[2].position - vertices[0].position;
    const float3 p = e1 * weights.y + e2 * weights.z;
    const float3 n0 = vertices[0].normal * normalSide;
    const float3 n1 = vertices[1].normal * normalSide;
    const float3 n2 = vertices[2].normal * normalSide;
    return -weights.x * min(0.f, dot(p, n0)) * n0
           -weights.y * min(0.f, dot(p - e1, n1)) * n1
           -weights.z * min(0.f, dot(p - e2, n2)) * n2;
}

Ray applyShadowTerminatorGeometry(Ray shadow, const HitInfo hit, const ShadingData sd, float cutoff, bool distantLight)
{
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (cutoff <= 0.f || hit.getType() != HitType::Triangle) return shadow;

    const float shadingCosine = dot(sd.frame.N, shadow.dir);
    const float side = shadingCosine < 0.f ? -1.f : 1.f;
    const float3 normal = sd.faceN * side;
    const float weight = shadowTerminatorGeometryWeight(abs(shadingCosine), dot(normal, shadow.dir), cutoff);
    if (weight <= 0.f) return shadow;

    const TriangleHit triangle = hit.getTriangleHit();
    const uint3 indices = gScene.getIndices(triangle.instanceID, triangle.primitiveIndex);
    const StaticVertexData vertices[3] = { gScene.getVertex(indices.x), gScene.getVertex(indices.y), gScene.getVertex(indices.z) };
    const float3 localLift = shadowTerminatorLift(vertices, triangle.getBarycentricWeights(), side);
    const float3 lift = mul(gScene.getWorldMatrix(triangle.instanceID), float4(localLift, 0.f)).xyz;
    if (dot(normal, lift) <= 0.f) return shadow;

    const float3 positionError = trianglePositionErrorFromVertices(triangle,
        vertices[0].position, vertices[1].position, vertices[2].position);
    const float3 origin = offsetBoundedRayOrigin(sd.posW + weight * lift, normal, normal, positionError);
    if (distantLight || shadow.tMax == FLT_MAX) return Ray(origin, shadow.dir, shadow.tMin, shadow.tMax);

    // Keep targeting the same sampled point. A zero-length segment has no interval to trace.
    const float3 toLight = (shadow.origin - origin) + shadow.tMax * shadow.dir;
    const float distance = length(toLight);
    return Ray(origin, distance > 0.f ? toLight / distance : shadow.dir, shadow.tMin, distance);
#else
    return shadow;
#endif
}
