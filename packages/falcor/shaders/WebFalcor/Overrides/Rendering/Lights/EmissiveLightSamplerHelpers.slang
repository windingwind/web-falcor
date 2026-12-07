/**
 * WebFalcor override of Rendering/Lights/EmissiveLightSamplerHelpers.slang: emissive triangles flagged
 * twoSidedEmission (glTF unlit and emissive materials) emit and are sampled from both faces (|cos|),
 * matching StandardMaterial's emitsTowardViewer and Blender Cycles. Materials without the flag (native
 * Falcor .pyscene materials) keep upstream front-only sampling.
 */
/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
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

/** Shared utility functions for emissive light sampler implementations.

     These functions rely on LightCollection, which is a container holding the
     global list of all emissive triangles in the scene.

     TODO: It would've been nice if we could have these functions in the interface
     struct (representing the "base" class that "derived" classes can use).
 */

#include "Utils/Math/MathConstants.slangh"

import Scene.Scene;
import WebFalcor.Scene.BoundedRayOrigin;
__exported import Scene.Lights.LightCollection;
import Utils.Math.MathHelpers;
import Rendering.Lights.EmissiveLightSamplerInterface;

/** Reconstruct the sampling error in world space using the same barycentrics as sampleTriangle. */
float3 getOffsetEmissiveSamplePosition(const TriangleLightSample ls, const float3 receiver, out uint2 endpoint)
{
    const EmissiveTriangle triangle = gScene.lightCollection.getTriangle(ls.triangleIndex);
    const MeshLightData mesh = gScene.lightCollection.meshData[triangle.lightIdx];
    endpoint = uint2(mesh.instanceID, ls.triangleIndex - mesh.triangleOffset);
    const float3 weights = sample_triangle(ls.uv);
    const float3 p0 = triangle.getPosition(float3(1.f, 0.f, 0.f));
    const float3 p1 = triangle.getPosition(float3(0.f, 1.f, 0.f));
    const float3 p2 = triangle.getPosition(float3(0.f, 0.f, 1.f));
    const float3 error = positionGamma(7.f) * (abs(p0 * weights.x) + abs(p1 * weights.y) + abs(p2 * weights.z));
    return offsetBoundedRayOrigin(ls.posW, ls.normalW, receiver - ls.posW, error);
}

#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
/** Retargets a frame-time TriangleLightSample onto the same triangle's geometry at `rayTime` (A6). */
bool retargetEmissiveSampleAtTime(const float3 posW, const float rayTime, inout TriangleLightSample ls)
{
    const EmissiveTriangle triStatic = gScene.lightCollection.getTriangle(ls.triangleIndex);
    const EmissiveTriangle triMotion = gScene.getEmissiveTriangleAtTime(ls.triangleIndex, rayTime);
    const bool twoSided = gScene.materials.getMaterialHeader(triMotion.materialID).isTwoSidedEmission();
    const float staticRawCos = dot(triStatic.normal, -ls.dir);
    const float staticCos = twoSided ? abs(staticRawCos) : staticRawCos;
    const float staticDistSqr = max(FLT_MIN, ls.distance * ls.distance);
    const float pTri = ls.pdf * (max(FLT_MIN, staticCos * triStatic.area) / staticDistSqr);

    const float3 barycentrics = sample_triangle(ls.uv);
    ls.posW = triMotion.getPosition(barycentrics);
    const float3 toLight = ls.posW - posW;
    const float distSqr = max(FLT_MIN, dot(toLight, toLight));
    ls.distance = sqrt(distSqr);
    ls.dir = toLight / ls.distance;

    const float rawCos = dot(triMotion.normal, -ls.dir);
    ls.normalW = (twoSided && rawCos < 0.f) ? -triMotion.normal : triMotion.normal;
    const float cosTheta = twoSided ? abs(rawCos) : rawCos;
    if (cosTheta <= 0.f || triMotion.area <= FLT_MIN) return false;
    ls.pdf = pTri * (distSqr / max(FLT_MIN, cosTheta * triMotion.area));
    return true;
}

float3 getOffsetEmissiveSamplePositionAtTime(const TriangleLightSample ls, const float3 receiver, const float rayTime, out uint2 endpoint)
{
    const EmissiveTriangle triangle = gScene.getEmissiveTriangleAtTime(ls.triangleIndex, rayTime);
    const MeshLightData mesh = gScene.lightCollection.meshData[triangle.lightIdx];
    endpoint = uint2(mesh.instanceID, ls.triangleIndex - mesh.triangleOffset);
    const float3 weights = sample_triangle(ls.uv);
    const float3 p0 = triangle.getPosition(float3(1.f, 0.f, 0.f));
    const float3 p1 = triangle.getPosition(float3(0.f, 1.f, 0.f));
    const float3 p2 = triangle.getPosition(float3(0.f, 0.f, 1.f));
    const float3 error = positionGamma(7.f) * (abs(p0 * weights.x) + abs(p1 * weights.y) + abs(p2 * weights.z));
    return offsetBoundedRayOrigin(ls.posW, ls.normalW, receiver - ls.posW, error);
}
#endif

/** Samples an emissive triangle uniformly by area and evaluates the probability density function.
    \param[in] posW Shading point in world space.
    \param[in] triangleIndex Triangle index of sampled triangle.
    \param[in] u Uniform random number (2D).
    \param[out] ls Light sample. Only valid if true is returned.
    \return True if a sample was generated, false otherwise.
*/
bool sampleTriangle(const float3 posW, const uint triangleIndex, const float2 u, out TriangleLightSample ls)
{
    ls = {};
    ls.triangleIndex = triangleIndex;
    const EmissiveTriangle tri = gScene.lightCollection.getTriangle(triangleIndex);

    // Sample the triangle uniformly.
    const float3 barycentrics = sample_triangle(u);
    ls.posW = tri.getPosition(barycentrics);

    // Compute light vector and squared distance.
    float3 toLight = ls.posW - posW; // Unnormalized light vector
    const float distSqr = max(FLT_MIN, dot(toLight, toLight)); // Clamp to avoid NaNs below
    ls.distance = sqrt(distSqr);
    ls.dir = toLight / ls.distance; // Note: toLight can be zero.

    // WebFalcor: two-sided emitters (glTF) emit and sample from both faces (|cos|); native Falcor materials stay front-only.
    // Flip ls.normalW toward the shading point on back faces so PathTracer's computeRayOrigin(tls.posW, tls.normalW)
    // offsets the visibility ray endpoint to the emitting side instead of behind the triangle (self-occlusion).
    const bool twoSided = gScene.materials.getMaterialHeader(tri.materialID).isTwoSidedEmission();
    const float rawCos = dot(tri.normal, -ls.dir);
    ls.normalW = (twoSided && rawCos < 0.f) ? -tri.normal : tri.normal;
    float cosTheta = twoSided ? abs(rawCos) : rawCos;
    if (cosTheta <= 0.f) return false;

    // Evaluate emitted radiance.
    float2 uv = tri.getTexCoord(barycentrics);
    ls.Le = gScene.materials.evalEmissive(tri.materialID, uv);

    // DEMO21: Evaluate light profile.
    if (gScene.materials.hasLightProfile(tri.materialID))
    {
        ls.Le *= gScene.materials.evalLightProfile(cosTheta);
    }

    // Compute probability density with respect to solid angle from the shading point.
    float denom = max(FLT_MIN, cosTheta * tri.area);
    ls.pdf = distSqr / denom;

    // Save light sample triangle barycentric coordinates
    ls.uv = u;

    return true;
}

/** Evaluates the PDF for a light sample given a hit point on an emissive triangle.
    \param[in] posW Shading point in world space.
    \param[in] hit Triangle hit data.
    \return Probability density with respect to solid angle at the shading point.
*/
float evalTrianglePdf(const float3 posW, const TriangleLightHit hit)
{
    // Compute light vector and squared distance.
    float3 toLight = hit.posW - posW; // Unnormalized light vector
    const float distSqr = dot(toLight, toLight);
    if (distSqr <= FLT_MIN) return 0.f; // Avoid NaNs below
    float3 L = toLight / sqrt(distSqr);

    const EmissiveTriangle tri = gScene.lightCollection.getTriangle(hit.triangleIndex);
    const bool twoSided = gScene.materials.getMaterialHeader(tri.materialID).isTwoSidedEmission();
    const float rawCos = dot(hit.normalW, -L);
    float cosTheta = twoSided ? abs(rawCos) : rawCos;
    if (cosTheta <= 0.f) return 0.f;

    // Compute probability density with respect to solid angle from the shading point.
    float denom = max(FLT_MIN, cosTheta * tri.area);
    return distSqr / denom;
}
