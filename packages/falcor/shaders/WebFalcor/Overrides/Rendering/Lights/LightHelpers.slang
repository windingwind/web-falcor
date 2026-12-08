/***************************************************************************
 # Copyright (c) 2015-22, NVIDIA CORPORATION. All rights reserved.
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

/** This file contains helper functions for analytic light source sampling.
    The code supports Falcor's analytic point, directional, and area lights,
    which are all defined in the scene description.

    Mesh lights (emissive geometry) and light probes are handled separately.

    This is work in progress. The code is not very well-tested.
*/

#include "Utils/Math/MathConstants.slangh"

import Scene.Lights.LightData;
import Utils.Math.MathHelpers;
import Utils.Sampling.SampleGeneratorInterface;

static const float kMinLightDistSqr = 1e-9f;
static const float kMaxLightDistance = FLT_MAX;

/** Describes a light sample for Falcor's analytic light sources.

    The struct contains a superset of what is normally needed for evaluating
    lighting integrals. Be careful not to access fields that are not needed,
    to make sure dead code elimination removes the computations.
*/
struct AnalyticLightSample
{
    float3  posW;           ///< Sampled point on the light source in world space (for local lights only).
    float3  normalW;        ///< Normal of the sampled point on the light source in world space (normalized).
    float3  dir;            ///< Direction from the shading point to the sampled point on the light in world space (normalized).
    float   distance;       ///< Distance from the shading point to sampled point on the light.
    float3  Li;             ///< Incident radiance at the shading point (unshadowed). Note: Already divided by the pdf.
    float   pdf;            ///< Probability density function with respect to solid angle at the shading point.
};

/** Returns true when an analytic light has finite area geometry (Rect, Disc, or Sphere). */
bool isAnalyticAreaLight(const LightData light)
{
    return light.type == uint(LightType::Rect) || light.type == uint(LightType::Disc) || light.type == uint(LightType::Sphere);
}

/** Local-to-world surface Jacobian for a unit sphere transformed by light.transMat (handles non-uniform ellipsoids). */
float analyticSphereEffectiveArea(const LightData light, const float3 localNormal)
{
    const float3x3 A = (float3x3)light.transMat;
    const float detA = abs(determinant(A));
    const float3 nW = mul((float3x3)light.transMatIT, localNormal);
    return (float)M_4PI * detA * length(nW);
}

/** Spot cone and glTF punctual range falloff of a point (spot) light seen at angle `cosTheta` from its axis and `distance` from
    its position. Shared by delta point lights and by point lights with a radius, which are packed as Sphere area lights (A401). */
float analyticSpotFalloff(const LightData light, const float cosTheta, const float distance)
{
    float falloff = 1.f;
    if (light.spotFalloff == uint(SpotFalloff::Khronos))
    {
        const float innerAngle = max(0.f, light.openingAngle - light.penumbraAngle);
        const float coneSpan = cos(innerAngle) - light.cosOpeningAngle;
        // A degenerate ramp is a hard cone, as in the A202 reference.
        if (coneSpan < 1e-6f)
            falloff = cosTheta > light.cosOpeningAngle ? 1.f : 0.f;
        else
        {
            const float ramp = saturate((cosTheta - light.cosOpeningAngle) / coneSpan);
            falloff = ramp * ramp;
        }
    }
    else if (cosTheta < light.cosOpeningAngle)
    {
        falloff = 0.f;
    }
    else if (light.penumbraAngle > 0.f)
    {
        float deltaAngle = light.openingAngle - acos(cosTheta);
        falloff = smoothstep(0.f, light.penumbraAngle, deltaAngle);
    }

    // UsdLuxShapingAPI shaping:focus (A443): concentrates emission along the spot axis as max(cosTheta, 0)^focus.
    const float focus = light.bitangent.x;
    if (focus > 0.f)
    {
        falloff *= cosTheta > 0.f ? pow(cosTheta, focus) : 0.f;
    }

    // glTF punctual range fades the inverse-square term to zero at the cutoff.
    if (light.range > 0.f)
    {
        const float ratio = distance / light.range;
        const float ratioSquared = ratio * ratio;
        falloff *= saturate(1.f - ratioSquared * ratioSquared);
    }
    return falloff;
}

/** True for a Sphere light that stands for a point/spot light with a radius (A401): the host packs those with tangent = (0, 0, 0),
    while every other analytic Sphere light (USD SphereLight, pyscene SphereLight) has tangent = (1, 0, 0). */
bool isSizedPointLight(const LightData light)
{
    return light.type == uint(LightType::Sphere) && light.tangent.x == 0.f;
}

/** Spot cone and range falloff of a sized point/spot light seen from `receiverPosW` (A401). Evaluated at the sphere centre, as Cycles'
    spot_attenuation. Every other light returns 1 exactly. */
float sphereSpotFalloff(const LightData light, const float3 receiverPosW)
{
    if (!isSizedPointLight(light)) return 1.f;
    const float3 toCenter = light.posW - receiverPosW;
    const float dist = max(length(toCenter), 1e-6f);
    return analyticSpotFalloff(light, -dot(toCenter / dist, light.dirW), dist);
}

/** Internal helper function to finalize the shared computations for area light samples.
    The input sample must already have posW and normalW computed.
    \return True if the sample is valid, false otherwise.
*/
bool finalizeAreaLightSampleWithArea(const float3 shadingPosW, const LightData light, const float effectiveArea, inout AnalyticLightSample ls)
{
    if (effectiveArea <= 0.f) return false;

    // Compute direction and distance to light.
    // The distance is clamped to a small epsilon to avoid div-by-zero below.
    float3 toLight = ls.posW - shadingPosW;
    float distSqr = max(dot(toLight, toLight), kMinLightDistSqr);
    ls.distance = sqrt(distSqr);
    ls.dir = toLight / ls.distance;

    // Compute incident radiance at shading point.
    // The area lights are single-sided by default, so radiance is zero when seen from the back-facing side.
    float cosTheta = dot(ls.normalW, -ls.dir);
    if (cosTheta <= 0.f) return false;
    ls.Li = light.intensity * (effectiveArea * cosTheta / distSqr);
    ls.Li *= sphereSpotFalloff(light, shadingPosW);

    // Compute the PDF with respect to solid angle. Note this may be +inf.
    ls.pdf = distSqr / (cosTheta * effectiveArea);
    return true;
}

bool finalizeAreaLightSample(const float3 shadingPosW, const LightData light, inout AnalyticLightSample ls)
{
    return finalizeAreaLightSampleWithArea(shadingPosW, light, light.surfaceArea, ls);
}

/** Intersects a world-space ray with a finite analytic area light (Rect, Disc, or Sphere) over (tMin, tMax).
    Uses the exact same local shape, one-sidedness, and solid-angle PDF contract as PathTracer's analytic light sampler,
    evaluating the solid-angle density from the preserved receiver position `receiverPosW` (= vertex.pos).
*/
bool intersectAnalyticAreaLight(
    const float3 receiverPosW,
    const float3 rayOriginW,
    const float3 rayDirW,
    const float tMin,
    const float tMax,
    const LightData light,
    out float hitDist,
    out float solidAnglePdf)
{
    hitDist = 0.f;
    solidAnglePdf = 0.f;
    if (!isAnalyticAreaLight(light)) return false;

    // light.transMatIT = inverse(transpose(transMat)), so transpose(transMatIT) = inverse(transMat).
    // Row-vector mul(v, transMatIT) computes inverse(transMat) * v in Slang.
    const float3 oL = mul(float4(rayOriginW, 1.f), light.transMatIT).xyz;
    const float3 dL = mul(float4(rayDirW, 0.f), light.transMatIT).xyz;

    float t = 0.f;
    float3 normalW = float3(0.f);
    float effectiveArea = light.surfaceArea;

    if (light.type == uint(LightType::Rect) || light.type == uint(LightType::Disc))
    {
        if (abs(dL.z) <= 1e-8f) return false;
        t = -oL.z / dL.z;
        if (t <= tMin || t >= tMax) return false;
        const float2 pL = oL.xy + t * dL.xy;
        if (light.type == uint(LightType::Rect))
        {
            if (abs(pL.x) > 1.f || abs(pL.y) > 1.f) return false;
        }
        else
        {
            if (dot(pL, pL) > 1.f) return false;
        }
        normalW = normalize(mul(light.transMatIT, float4(0.f, 0.f, 1.f, 0.f)).xyz);
    }
    else // LightType::Sphere
    {
        const float a = dot(dL, dL);
        if (a <= 1e-12f) return false;
        const float b = dot(oL, dL);
        const float c = dot(oL, oL) - 1.f;
        const float disc = b * b - a * c;
        if (disc < 0.f) return false;
        const float sqrtDisc = sqrt(disc);
        // Outward-facing unit sphere: only the entry root t0 can be front-facing (cosTheta > 0).
        t = (-b - sqrtDisc) / a;
        if (t <= tMin || t >= tMax) return false;
        const float3 localNormal = normalize(oL + t * dL);
        normalW = normalize(mul((float3x3)light.transMatIT, localNormal));
        effectiveArea = analyticSphereEffectiveArea(light, localNormal);
    }

    if (effectiveArea <= 0.f) return false;
    const float3 hitPosW = rayOriginW + t * rayDirW;
    const float3 toLight = hitPosW - receiverPosW;
    const float distSqr = max(dot(toLight, toLight), kMinLightDistSqr);
    const float3 dirFromReceiver = toLight / sqrt(distSqr);
    const float cosTheta = dot(normalW, -dirFromReceiver);
    if (cosTheta <= 0.f) return false;

    hitDist = t;
    solidAnglePdf = distSqr / (cosTheta * effectiveArea);
    return true;
}

/** Samples a rectangular area light source.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[in] u Uniform random numbers.
    \param[out] ls Light sample struct.
    \return True if a sample was generated, false otherwise.
*/
bool sampleRectAreaLight(const float3 shadingPosW, const LightData light, const float2 u, out AnalyticLightSample ls)
{
    // Pick a random sample on the quad.
    // The quad is from (-1,-1,0) to (1,1,0) in object space, but may be scaled by its transform matrix.
    float3 pos = float3(u.x * 2.f - 1.f, u.y * 2.f - 1.f, 0.f);

    // Apply model to world transformation matrix.
    ls.posW = mul(light.transMat, float4(pos, 1.f)).xyz;

    // Setup world space normal.
    // TODO: normalW is not correctly oriented for mesh instances that have flipped triangle winding.
    ls.normalW = normalize(mul(light.transMatIT, float4(0.f, 0.f, 1.f, 0.f)).xyz);

    return finalizeAreaLightSample(shadingPosW, light, ls);
}

/** Samples a spherical area light source.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[in] u Uniform random numbers.
    \param[out] ls Light sample struct.
    \return True if a sample was generated, false otherwise.
*/
bool sampleSphereAreaLight(const float3 shadingPosW, const LightData light, const float2 u, out AnalyticLightSample ls)
{
    // Sample a random point on the sphere.
    // TODO: We should pick a random point on the hemisphere facing the shading point.
    float3 pos = sample_sphere(u);

    // Apply model to world transformation matrix.
    ls.posW = mul(light.transMat, float4(pos, 1.f)).xyz;

    // Setup world space normal.
    ls.normalW = normalize(mul(light.transMatIT, float4(pos, 0.f)).xyz);

    return finalizeAreaLightSample(shadingPosW, light, ls);
}

/** PathTracer-scoped spherical/ellipsoidal area light sampler using the exact local-to-world surface Jacobian.
    Keeps shared sampleSphereAreaLight unchanged for MinimalPathTracer and WhittedRayTracer.
*/
bool sampleSphereAreaLightExact(const float3 shadingPosW, const LightData light, const float2 u, out AnalyticLightSample ls)
{
    float3 pos = sample_sphere(u);
    ls.posW = mul(light.transMat, float4(pos, 1.f)).xyz;
    ls.normalW = normalize(mul(light.transMatIT, float4(pos, 0.f)).xyz);
    return finalizeAreaLightSampleWithArea(shadingPosW, light, analyticSphereEffectiveArea(light, pos), ls);
}

/** PathTracer-scoped wrapper over sampleLight that uses exact ellipsoid Jacobian for Sphere lights
    while keeping shared sampleLight/sampleSphereAreaLight unchanged for other passes.
*/
bool sampleLightForPathTracer<S : ISampleGenerator>(const float3 shadingPosW, const LightData light, inout S sg, out AnalyticLightSample ls)
{
    if (light.type == uint(LightType::Sphere))
    {
        return sampleSphereAreaLightExact(shadingPosW, light, sampleNext2D(sg), ls);
    }
    return sampleLight(shadingPosW, light, sg, ls);
}

/** Samples disc area light source.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[in] Uniform random numbers.
    \param[out] ls Light sample struct.
    \return True if a sample was generated, false otherwise.
*/
bool sampleDiscAreaLight(const float3 shadingPosW, const LightData light, const float2 u, out AnalyticLightSample ls)
{
    // Sample a random point on the disk.
    // TODO: Fix spelling disagreement between disc vs disk.
    float3 pos = float3(sample_disk(u), 0.f);

    // Transform to world space.
    ls.posW = mul(light.transMat, float4(pos, 1.f)).xyz;

    // Setup world space normal.
    ls.normalW = normalize(mul(light.transMatIT, float4(0.f, 0.f, 1.f, 0.f)).xyz);

    return finalizeAreaLightSample(shadingPosW, light, ls);
}

/** Samples a distant light source.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[in] u Uniform random numbers.
    \param[out] ls Light sample struct.
    \return True if a sample was generated, false otherwise.
*/
bool sampleDistantLight(const float3 shadingPosW, const LightData light, const float2 u, out AnalyticLightSample ls)
{
    // A distant light doesn't have a position. Just clear to zero.
    ls.posW = float3(0.f, 0.f, 0.f);

    // Sample direction.
    float3 dir = sample_cone(u, light.cosSubtendedAngle);

    // Transform sampled direction to world space
    ls.dir = normalize(mul((float3x3)light.transMat, dir));
    ls.normalW = -ls.dir;
    ls.distance = kMaxLightDistance;

    // Compute incident radiance at shading point.
    // A DistantLight's angle defines the solid angle it subtends.
    // But because the angle is intended to affect penumbra size, but not
    // perceived brigthness, we treat intensity as radiance.
    float solidAngle = (float)M_2PI * (1.f - light.cosSubtendedAngle);
    ls.Li = light.intensity;
    ls.pdf = 1.f / solidAngle;
    return true;
}

/** Samples a directional light source.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[out] ls Light sample struct.
    \return True if a sample was generated, false otherwise.
*/
bool sampleDirectionalLight(const float3 shadingPosW, const LightData light, out AnalyticLightSample ls)
{
    // A directional light doesn't have a position. Just clear to zero.
    ls.posW = float3(0, 0, 0);

    // For a directional light, the normal is always along its light direction.
    ls.normalW = light.dirW;

    // Setup direction and distance to light.
    ls.distance = kMaxLightDistance;
    ls.dir = -light.dirW;

    // Setup incident radiance. For directional lights there is no falloff or cosine term.
    ls.Li = light.intensity;

    // For a directional light, the PDF with respect to solid angle is a Dirac function. Set to zero.
    ls.pdf = 0.f;

    return true;
}

/** Samples a point (spot) light.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[out] ls Light sample struct.
    \return True if a sample was generated, false otherwise.
*/
bool samplePointLight(const float3 shadingPosW, const LightData light, out AnalyticLightSample ls)
{
    // Get the position and normal.
    ls.posW = light.posW;
    ls.normalW = light.dirW;

    // Compute direction and distance to light.
    // The distance is clamped to a small epsilon to avoid div-by-zero below.
    float3 toLight = ls.posW - shadingPosW;
    float distSqr = max(dot(toLight, toLight), kMinLightDistSqr);
    ls.distance = sqrt(distSqr);
    ls.dir = toLight / ls.distance;

    // Spot cone and glTF range falloff (shared with spot lights that have a radius, A401).
    const float falloff = analyticSpotFalloff(light, -dot(ls.dir, light.dirW), ls.distance);

    // Compute incident radiance at shading point.
    ls.Li = light.intensity * falloff / distSqr;

    // For a point light, the PDF with respect to solid angle is a Dirac function. Set to zero.
    ls.pdf = 0.f;

    return true;
}

/** Samples an analytic light source.
    This function calls the correct sampling function depending on the type of light.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[in,out] sg Sample generator.
    \param[out] ls Sampled point on the light and associated sample data, only valid if true is returned.
    \return True if a sample was generated, false otherwise.
*/
bool sampleLight<S : ISampleGenerator>(const float3 shadingPosW, const LightData light, inout S sg, out AnalyticLightSample ls)
{
    // Sample the light based on its type: point, directional, or area.
    switch (light.type)
    {
    case LightType::Point:
        return samplePointLight(shadingPosW, light, ls);
    case LightType::Directional:
        return sampleDirectionalLight(shadingPosW, light, ls);
    case LightType::Rect:
        return sampleRectAreaLight(shadingPosW, light, sampleNext2D(sg), ls);
    case LightType::Sphere:
        return sampleSphereAreaLight(shadingPosW, light, sampleNext2D(sg), ls);
    case LightType::Disc:
        return sampleDiscAreaLight(shadingPosW, light, sampleNext2D(sg), ls);
    case LightType::Distant:
        if (light.cosSubtendedAngle >= 1.f) return sampleDirectionalLight(shadingPosW, light, ls);
        return sampleDistantLight(shadingPosW, light, sampleNext2D(sg), ls);
    default:
        ls = {};
        return false; // Should not happen
    }
}

/** Evaluates a light approximately. This is useful for raster passes that don't use stochastic integration.
    For now only point and directional light sources are supported.
    \param[in] shadingPosW Shading point in world space.
    \param[in] light Light data.
    \param[out] ls Sampled point on the light and associated sample data (zero initialized if no sample is generated).
    \return True if a sample was generated, false otherwise.
*/
bool evalLightApproximate(const float3 shadingPosW, const LightData light, out AnalyticLightSample ls)
{
    ls = {};

    switch (light.type)
    {
    case LightType::Point:
        return samplePointLight(shadingPosW, light, ls);
    case LightType::Directional:
        return sampleDirectionalLight(shadingPosW, light, ls);
    case LightType::Sphere:
        if (isSizedPointLight(light))
        {
            // A point/spot light with a radius, approximated by its centre: the far-field intensity of a sphere of radiance L
            // and area A is L * A / 4. Raster passes that do not sample the sphere (hard shadows) see the light as before.
            LightData centre = light;
            centre.type = uint(LightType::Point);
            centre.intensity = light.intensity * (0.25f * light.surfaceArea);
            return samplePointLight(shadingPosW, centre, ls);
        }
        return false;
    }

    // All other light types are not supported.
    return false;
}
