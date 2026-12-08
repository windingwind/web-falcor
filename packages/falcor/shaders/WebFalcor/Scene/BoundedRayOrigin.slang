#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import Utils.Geometry.GeometryHelpers;
import Utils.Math.Ray;

// Triangle error bounds and outward rounding adapted from pbrt-v4 (shapes.h, ray.h,
// util/transform.h). Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// Licensed under the Apache License, Version 2.0: https://www.apache.org/licenses/LICENSE-2.0
float positionGamma(const float operations)
{
    const float unitRoundoff = 0.000000059604644775390625f;
    const float error = operations * unitRoundoff;
    return error / (1.f - error);
}

// Use the original local-space vertices, including when the hit already fetched them for shading.
float3 trianglePositionErrorFromVertices(const TriangleHit triangle, const float3 v0,
                                         const float3 v1, const float3 v2)
{
    const float3 b = triangle.getBarycentricWeights();
    const float3 p0 = v0 * b.x;
    const float3 p1 = v1 * b.y;
    const float3 p2 = v2 * b.z;
    const float3 objectError = positionGamma(7.f) * (abs(p0) + abs(p1) + abs(p2));
    const float4 pointMagnitude = float4(abs(p0 + p1 + p2), 1.f);
    const float4 errorMagnitude = float4(objectError, 0.f);
    const float4x4 toWorld = gScene.getWorldMatrix(triangle.instanceID);
    const float transformGamma = positionGamma(3.f);
    float3 error = float3(0.f);
    [unroll]
    for (int axis = 0; axis < 3; ++axis)
    {
        const float4 row = abs(toWorld[axis]);
        error[axis] = (1.f + transformGamma) * dot(row, errorMagnitude)
            + transformGamma * dot(row, pointMagnitude);
    }
    return error;
}

float3 trianglePositionError(const HitInfo hit)
{
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangle = hit.getTriangleHit();
        const uint3 indices = gScene.getIndices(triangle.instanceID, triangle.primitiveIndex);
        return trianglePositionErrorFromVertices(triangle, gScene.getVertex(indices.x).position,
            gScene.getVertex(indices.y).position, gScene.getVertex(indices.z).position);
    }
#endif
    return float3(0.f);
}

float nextFloatOutward(float value, const float direction)
{
    if (direction == 0.f || !isfinite(value)) return value;
    if (value == 0.f) return asfloat(direction > 0.f ? 1u : 0x80000001u);

    uint bits = asuint(value);
    bits = (value > 0.f) == (direction > 0.f) ? bits + 1u : bits - 1u;
    return asfloat(bits);
}

float3 offsetTriangleRayOrigin(const ShadingData sd, const float3 direction, const float3 error)
{
    return offsetBoundedRayOrigin(sd.posW, sd.faceN, direction, error);
}

/** Scatter ray origin offset along the oriented geometric face normal (+Ng for reflection, -Ng for transmission),
    matching Cycles ray_offset(P, ±Ng) with A317 floating-point triangle position error bounds. */
float3 offsetBoundedScatterOrigin(const ShadingData sd, const bool viewside, const float3 error)
{
    const float3 normal = viewside ? sd.getOrientedFaceNormal() : -sd.getOrientedFaceNormal();
    return offsetBoundedRayOrigin(sd.posW, normal, normal, error);
}

float3 offsetBoundedRayOrigin(const float3 pos, const float3 faceNormal, const float3 direction, const float3 error)
{
    const float3 normal = dot(faceNormal, direction) >= 0.f ? faceNormal : -faceNormal;
    if (!any(error > float3(0.f))) return computeRayOrigin(pos, normal);
    const float3 offset = dot(abs(normal), error) * normal;
    const float3 origin = pos + offset;
    return float3(nextFloatOutward(origin.x, offset.x),
                  nextFloatOutward(origin.y, offset.y),
                  nextFloatOutward(origin.z, offset.z));
}

/** Recompute the segment to a finite analytic light after displacing the receiver. */
Ray boundedAnalyticShadowRay(const float3 pos, const float3 faceNormal, const float3 direction,
                             const float distance, const float3 error)
{
    const float3 origin = offsetBoundedRayOrigin(pos, faceNormal, direction, error);
    if (distance == FLT_MAX) return Ray(origin, direction, 0.f, distance);
    const float3 delta = pos + distance * direction - origin;
    const float lengthToLight = length(delta);
    return Ray(origin, lengthToLight > 0.f ? delta / lengthToLight : direction, 0.f, lengthToLight);
}
