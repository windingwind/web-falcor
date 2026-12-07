/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#include "Utils/Math/MathConstants.slangh"

import Utils.Math.MathHelpers;

/**
 * Ray-sphere intersection.
 * This function implements the standard analytic test with improvements to floating-point precision
 * and returns the closest hit.
 * @param[in] rayOrigin Ray origin.
 * @param[in] rayDir Ray direction (does not have to be normalized).
 * @param[in] center Sphere center.
 * @param[in] radius Sphere radius.
 * @param[out] t Distance to the closest intersection.
 * @return True if the ray intersects the sphere.
 */
bool intersectRaySphere(
    const float3 rayOrigin,
    const float3 rayDir,
    const float3 sphereCenter,
    const float sphereRadius,
    out float t,
    const float tMin = 0.f,
    const float tMax = 1e36f,
    const bool backfaceCull = false
)
{
    t = {};

    // Implementation is taken from Chapter 7 of Ray-Tracing Gems
    float3 f = rayOrigin - sphereCenter;
    float a = dot(rayDir, rayDir);
    float b = dot(-f, rayDir);
    float discriminant = sphereRadius * sphereRadius - dot(f + b / a * rayDir, f + b / a * rayDir);

    // Negative discriminant means ray missed sphere.
    if (discriminant < 0.f)
        return false;

    // If b and discriminant are both 0, then the ray's origin lies on the sphere
    if (b == 0 && discriminant == 0 && tMin <= 0)
    {
        t = 0.f;
        return (t <= tMax);
    }

    // There are two solutions t0 and t1, but one or both may be negative.
    float c = dot(f, f) - sphereRadius * sphereRadius;
    float signB = (b < 0) ? -1 : 1;
    float q = b + signB * sqrt(a * discriminant);
    float t0 = c / q;
    float t1 = q / a;

    float tc = (t0 < tMin && !backfaceCull) ? t1 : t0; // tc is the closest hit we care about
    if (tc < tMin)
        return false;

    t = tc;
    return (t <= tMax);
}

/**
 * Ray-AABB intersection.
 * @param[in] rayOrigin Ray origin.
 * @param[in] rayDir Ray direction (does not have to be normalized).
 * @param[in] aabbMin AABB minimum.
 * @param[in] aabbMax AABB maximum.
 * @param[out] nearFar Returns intersection interval along ray.
 * @return True if the ray intersects the AABB.
 */
bool intersectRayAABB(const float3 rayOrigin, const float3 rayDir, const float3 aabbMin, const float3 aabbMax, out float2 nearFar)
{
    const float3 invDir = 1.f / rayDir;
    const float3 lo = (aabbMin - rayOrigin) * invDir;
    const float3 hi = (aabbMax - rayOrigin) * invDir;
    const float3 tmin = min(lo, hi), tmax = max(lo, hi);
    nearFar.x = max(0.f, max(tmin.x, max(tmin.y, tmin.z)));
    nearFar.y = min(tmax.x, min(tmax.y, tmax.z));
    return nearFar.x <= nearFar.y;
}

/**
 * Ray-Triangle intersection based on "Watertight Ray/Triangle Intersection"
 * Paper link: http://jcgt.org/published/0002/01/05/paper.pdf
 * @param[in] rayOrigin Ray origin.
 * @param[in] rayDir Ray direction (does not have to be normalized).
 * @param[in] vertices Triangle vertices.
 * @param[out] barycentrics Barycentric coordinates.
 * @param[out] t Intersection distance.
 * @return True if the ray intersects the triangle.
 */

/** ab - cd with extended precision (Kahan difference of products via fma). */
float webfalcorDiffOfProducts(float a, float b, float c, float d)
{
    float cd = c * d;
    float err = fma(-c, d, cd);
    float dop = fma(a, b, -cd);
    return dop + err;
}

float2 webfalcorShearTriangleVertex(float3 vertex, float3 direction, float inverseDominant)
{
    // Divide after cancellation. A rounded slope followed by a fused multiply
    // and subtract can move a vertex on the ray off the projected origin.
    return float2(
        webfalcorDiffOfProducts(vertex.x, direction.z, vertex.z, direction.x),
        webfalcorDiffOfProducts(vertex.y, direction.z, vertex.z, direction.y)) * inverseDominant;
}

// A zero edge is uncertain until the compensated path evaluates it.
float symmetricTriangleEdge(float2 a, float2 b, float ma, float mb)
{
    const float p = a.x * b.y;
    const float q = a.y * b.x;
    const float magnitude = max(p, q) - min(p, q);
    const float bound = (32.f * 5.960464477539063e-8f) * ma * mb;
    if (magnitude > bound && bound > 0.f && isfinite(magnitude))
        return p > q ? magnitude : -magnitude;
    return 0.f;
}

float compensateTriangleEdge(float3 va, float3 vb, float3 direction, float inverseDominant)
{
    const bool reverse = va.x > vb.x || (va.x == vb.x &&
        (va.y > vb.y || (va.y == vb.y && va.z > vb.z)));
    const float2 first = webfalcorShearTriangleVertex(reverse ? vb : va, direction, inverseDominant);
    const float2 second = webfalcorShearTriangleVertex(reverse ? va : vb, direction, inverseDominant);
    const float determinant = webfalcorDiffOfProducts(first.x, second.y, first.y, second.x);
    return reverse ? -determinant : determinant;
}

struct WatertightTriangleRay
{
    uint dominantAxis;
    bool reverseWinding;
    float2 slope;
    float3 shearDir;
    float inverseDominant;
    float inverseDirectionZ;
};

float3 permuteTriangleVertex(float3 vertex, uint dominantAxis, bool reverseWinding)
{
    const float3 rotated = dominantAxis == 0u ? vertex.yzx :
                           dominantAxis == 1u ? vertex.zxy : vertex;
    return reverseWinding ? rotated.yxz : rotated;
}

bool prepareWatertightTriangleRay(const float3 rayDir, out WatertightTriangleRay setup)
{
    setup = {};
    const float3 absDir = abs(rayDir);
    uint kz = absDir.y > absDir.x ? 1u : 0u;
    if (absDir.z > absDir[kz]) kz = 2u;
    if (absDir[kz] == 0.f) return false;
    const bool reverseWinding = rayDir[kz] < 0.f;
    const float3 direction = permuteTriangleVertex(rayDir, kz, reverseWinding);

    // Scale by a power of two before forming products so an unnormalized ray
    // does not magnify or shrink the intermediate values. The scale cancels.
    const uint dominantExponent = asuint(absDir[kz]) >> 23u;
    const float directionScale = asfloat((254u - clamp(dominantExponent, 1u, 253u)) << 23u);
    const float3 shearDir = direction * directionScale;
    const float inverseDominant = 1.f / shearDir.z;
    const float Sz = 1.f / rayDir[kz];

    setup = { kz, reverseWinding, shearDir.xy * inverseDominant, shearDir, inverseDominant, Sz };
    return true;
}

bool intersectPreparedRayTriangle(const float3 rayOrigin, const WatertightTriangleRay setup,
                                  float3 v0, float3 v1, float3 v2, float tMin, float tMax,
                                  out float3 barycentrics, out float t, out float tError)
{
    barycentrics = {};
    t = {};
    tError = 0.f;
    const float3 va = permuteTriangleVertex(v0 - rayOrigin, setup.dominantAxis, setup.reverseWinding);
    const float3 vb = permuteTriangleVertex(v1 - rayOrigin, setup.dominantAxis, setup.reverseWinding);
    const float3 vc = permuteTriangleVertex(v2 - rayOrigin, setup.dominantAxis, setup.reverseWinding);
    const float2 a = va.xy - va.z * setup.slope;
    const float2 b = vb.xy - vb.z * setup.slope;
    const float2 c = vc.xy - vc.z * setup.slope;
    const float ma = max(abs(va.x), abs(va.y)) + abs(va.z);
    const float mb = max(abs(vb.x), abs(vb.y)) + abs(vb.z);
    const float mc = max(abs(vc.x), abs(vc.y)) + abs(vc.z);
    float U = symmetricTriangleEdge(c, b, mc, mb);
    float V = symmetricTriangleEdge(a, c, ma, mc);
    float W = symmetricTriangleEdge(b, a, mb, ma);

    // Rejected signs are certified independent of any remaining uncertain edge.
    if (min(U, min(V, W)) < 0.f && max(U, max(V, W)) > 0.f)
        return false;
    if (U == 0.f || V == 0.f || W == 0.f)
    {
        if (U == 0.f) U = compensateTriangleEdge(vc, vb, setup.shearDir, setup.inverseDominant);
        if (V == 0.f) V = compensateTriangleEdge(va, vc, setup.shearDir, setup.inverseDominant);
        if (W == 0.f) W = compensateTriangleEdge(vb, va, setup.shearDir, setup.inverseDominant);
        if (min(U, min(V, W)) < 0.f && max(U, max(V, W)) > 0.f)
            return false;
    }
    const float det = U + V + W;
    if (det == 0.f)
        return false;

    const float Az = setup.inverseDirectionZ * va.z;
    const float Bz = setup.inverseDirectionZ * vb.z;
    const float Cz = setup.inverseDirectionZ * vc.z;
    const float T = U * Az + V * Bz + W * Cz;
    const float rcpDet = 1.f / det;

    t = T * rcpDet;
    if (!(t >= tMin && t <= tMax)) return false;
    barycentrics = float3(U, V, W) * rcpDet;

    // See PBRT-v4 §6.8.4 for the conservative error on the hit distance after shearing.
    const float eps = 5.960464477539063e-8f;
    const float gamma2 = (2.f * eps) / (1.f - 2.f * eps);
    const float gamma3 = (3.f * eps) / (1.f - 3.f * eps);
    const float gamma5 = (5.f * eps) / (1.f - 5.f * eps);
    const float maxZ = max(abs(Az), max(abs(Bz), abs(Cz)));
    const float maxX = max(abs(a.x), max(abs(b.x), abs(c.x)));
    const float maxY = max(abs(a.y), max(abs(b.y), abs(c.y)));
    const float maxE = max(abs(U), max(abs(V), abs(W)));
    const float errorZ = gamma3 * maxZ;
    const float coordinateError = gamma5 * max(ma, max(mb, mc));
    const float errorX = coordinateError;
    const float errorY = coordinateError;
    const float errorE = 2.f * (gamma2 * maxX * maxY + errorY * maxX + errorX * maxY);
    tError = 3.f * (gamma3 * maxE * maxZ + errorE * maxZ + errorZ * maxE) * abs(rcpDet);
    return true;
}

bool intersectRayTriangleWithError(const float3 rayOrigin, const float3 rayDir, const float3 vertices[3],
                                   out float3 barycentrics, out float t, out float tError)
{
    WatertightTriangleRay setup;
    // Displacement shell intersections can lie behind the ray origin.
    // Keep the entire finite distance range, including negative values.
    if (prepareWatertightTriangleRay(rayDir, setup))
        return intersectPreparedRayTriangle(rayOrigin, setup, vertices[0], vertices[1], vertices[2], -FLT_MAX, FLT_MAX, barycentrics, t, tError);
    barycentrics = {};
    t = 0.f;
    tError = 0.f;
    return false;
}

bool intersectRayTriangle(const float3 rayOrigin, const float3 rayDir, const float3 vertices[3], out float3 barycentrics, out float t)
{
    float tError;
    return intersectRayTriangleWithError(rayOrigin, rayDir, vertices, barycentrics, t, tError);
}

/**
 * Ray intersection against linear swept sphere based on [Han et al. 2019], Ray Tracing Generalized Tube Primitives: Method and
 * Applications. Paper link: http://www.sci.utah.edu/publications/Han2019a/tubes-final.pdf
 * @param[in] rayOrigin Ray origin position.
 * @param[in] rayDir Unit ray direction vector.
 * @param[in] sphereA Sphere (3D position + radius) at one end point.
 * @param[in] sphereB Sphere at the other end point.
 * @param[in] useSphereJoints Indicating whether we test ray-sphere intersection at curve joints or not.
 * @param[out] result The closest intersection distance t, and a parameter u for linear interpolation (between 0 and 1).
 * @return True if the ray intersects the linear swept sphere segment.
 */
bool intersectLinearSweptSphereHan19(
    float3 rayOrigin,
    float3 rayDir,
    float4 sphereA,
    float4 sphereB,
    bool useSphereJoints,
    out float2 result
)
{
    result = float2(FLT_MAX);

    bool reversed = false;
    if (sphereA.w > sphereB.w)
    {
        float4 tmp = sphereA;
        sphereA = sphereB;
        sphereB = tmp;
        reversed = true;
    }

    const float3 P1 = sphereA.xyz;
    const float3 P2 = sphereB.xyz;
    const float r1 = sphereA.w;
    const float r2 = sphereB.w;

    // Perpendicular distance to closest of (p0, p1) minus the max radius.
    float t0 = min(dot(rayDir, P1 - rayOrigin), dot(rayDir, P2 - rayOrigin)) - max(r1, r2);
    t0 = max(0.f, t0);
    // For better numerical stability, push the ray to be as close as possible to the curve.
    rayOrigin += t0 * rayDir;

    if (useSphereJoints)
    {
        // Intersecting two sphere endcaps.
        float t;
        if (intersectRaySphere(rayOrigin, rayDir, P1, r1, t))
        {
            if (t < result.x)
            {
                result.x = t;
                result.y = (reversed ? 1.f : 0.f);
            }
        }
        if (intersectRaySphere(rayOrigin, rayDir, P2, r2, t))
        {
            if (t < result.x)
            {
                result.x = t;
                result.y = (reversed ? 0.f : 1.f);
            }
        }
    }

    // WebFalcor fix (docs §9): with equal end radii the cone below has its apex
    // at infinity; upstream divides by (r2 - r1) = 0 and every term turns into
    // inf/NaN, so a constant-width strand only hits its sphere joints and
    // renders as beads. Intersect the cylinder directly instead. Segments whose
    // radii differ take the unchanged upstream path.
    if (r2 - r1 <= 1e-6f * r2)
    {
        float3 axis = P2 - P1;
        const float axisLength = length(axis);
        axis /= axisLength;
        const float3 o = rayOrigin - P1;
        const float3 dPerp = rayDir - dot(rayDir, axis) * axis;
        const float3 oPerp = o - dot(o, axis) * axis;
        const float a = dot(dPerp, dPerp);
        const float b = 2.f * dot(oPerp, dPerp);
        const float c = dot(oPerp, oPerp) - r1 * r1;
        const float disc = b * b - 4.f * a * c;
        if (a > 0.f && disc >= 0.f)
        {
            const float sqrtDisc = sqrt(disc);
            const float inv2a = 0.5f / a;
            [unroll]
            for (int i = 0; i < 2; i++)
            {
                float t = (-b + (i * 2.f - 1.f) * sqrtDisc) * inv2a;
                if (t >= 0 && t < result.x)
                {
                    // Only the part between the two end planes belongs to this segment.
                    const float h = dot(o + t * rayDir, axis);
                    if (h >= 0.f && h <= axisLength)
                    {
                        const float u = h / axisLength;
                        result.x = t;
                        result.y = (reversed ? 1.f - u : u);
                    }
                }
            }
        }
        result.x += t0;
        return (result.x < FLT_MAX);
    }

    // Intersecting cone.
    float3 C = P2 - P1;
    const float lengthC = length(C);
    C /= lengthC;

    const float p1 = lengthC * r1 / (r2 - r1);
    const float p2 = p1 * r2 / r1;
    const float3 A = P1 - p1 * C;
    const float z1 = p1 - r1 * r1 / p1;
    const float z2 = p2 - r2 * r2 / p2;
    const float w = p2 * r2 / sqrt(p2 * p2 - r2 * r2);

    const float3 vz = C;
    const float3 vx = perp_stark(vz);
    const float3 vy = cross(vz, vx);

    const float tmp1 = 1.f / z2;
    const float tmp2 = p2 / w;

    // Row-major matrix.
    float4x4 M = {
        tmp1 * tmp2 * float4(vx, -dot(vx, A)), // row 0
        tmp1 * tmp2 * float4(vy, -dot(vy, A)), // row 1
        tmp1 * float4(vz, -dot(vz, A)),        // row 2
        float4(0, 0, 0, 1)                     // row 3
    };

    const float zCap = z1 * tmp1;
    const float3 rayOriginXf = mul(M, float4(rayOrigin, 1.f)).xyz;
    const float3 rayDirXf = mul((float3x3)M, rayDir);

    const float a = rayDirXf.x * rayDirXf.x + rayDirXf.y * rayDirXf.y - rayDirXf.z * rayDirXf.z;
    const float b = 2.f * (rayOriginXf.x * rayDirXf.x + rayOriginXf.y * rayDirXf.y - rayOriginXf.z * rayDirXf.z);
    const float c = rayOriginXf.x * rayOriginXf.x + rayOriginXf.y * rayOriginXf.y - rayOriginXf.z * rayOriginXf.z;
    const float disc = b * b - 4 * a * c;
    if (disc >= 0)
    {
        const float sqrtDisc = sqrt(disc);
        const float inv2a = 0.5f / a;

        [unroll]
        for (int i = 0; i < 2; i++)
        {
            float t = (-b + (i * 2.f - 1.f) * sqrtDisc) * inv2a;
            if (t >= 0 && t < result.x)
            {
                // Check if z is in the valid range.
                const float z = rayOriginXf.z + t * rayDirXf.z;
                if (z >= zCap && z <= 1.f)
                {
                    const float u = (z - zCap) / (1.f - zCap);
                    result.x = t;
                    result.y = (reversed ? 1.f - u : u);
                }
            }
        }
    }

    result.x += t0;
    return (result.x < FLT_MAX);
}
