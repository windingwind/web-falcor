/**
 * WebFalcor override of RenderPasses/MinimalPathTracer/MinimalPathTracer.rt.slang
 * (docs §5 megakernel lowering). Diffs vs upstream:
 * - RT pipeline (TraceRay + raygen/miss/hit shaders) -> compute megakernel over
 *   SceneRayQuery (software BVH); shadow rays via visibility queries; miss
 *   logic inlined from scatterMiss.
 * - gOutputColor write-only (WGSL storage-texture rule); frame dim via CB.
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

/**
 * Minimal path tracer.
 *
 * The purpose is to use it for validation of more complex renderers.
 * The implementation here should be kept as simple/naive as possible.
 *
 * At each hit point (including the primary hit loaded from the V-buffer),
 * analytic light sources (point, directional) are sampled uniformly using
 * 1 shadow ray, and 1 scatter ray is traced to sample the hemisphere.
 * At hit/miss the scatter ray includes light from emissive surface and
 * the environment map, respectively. Traversal stops at a fixed path length.
 *
 * Each type of light (analytic, emissive, env map) can be individually
 * enabled/disabled from the host. This clutters the code a bit, but it is
 * important as not all other renderes may support all three light types.
 *
 * The host sets the following defines:
 *
 * MAX_BOUNCES             Maximum number of indirect bounces (0 means no indirect).
 * COMPUTE_DIRECT          Nonzero if direct illumination should be included.
 * USE_IMPORTANCE_SAMPLING Nonzero if importance sampling should be used for sampling materials.
 * USE_ANALYTIC_LIGHTS     Nonzero if Falcor's analytic lights should be used.
 * USE_EMISSIVE_LIGHTS     Nonzero if emissive geometry should be used as lights.
 * USE_ENV_LIGHT           Nonzero if env map is available and should be used as light source.
 * USE_ENV_BACKGROUND      Nonzero if env map is available and should be used as background.
 * is_valid_<name>         1 if optional I/O buffer with this name should be used.
 */

#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.RaytracingInline; // WebFalcor: software ray queries replace the RT pipeline
import Scene.Intersection;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;

cbuffer CB
{
    uint2 gFrameDim;     // WebFalcor: DispatchRaysDimensions() replacement.
    uint gFrameCount;    // Frame count since scene was loaded.
    uint gPRNGDimension; // First available PRNG dimension.
}

// Inputs
Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gViewW; // Optional

// Outputs
WTexture2D<float4> gOutputColor;

// Static configuration based on defines set from the host.
#define is_valid(name) (is_valid_##name != 0)
static const uint kMaxBounces = MAX_BOUNCES;
#ifdef MAX_TRANSMISSION_BOUNCES
static const uint kMaxTransmissionBounces = MAX_TRANSMISSION_BOUNCES;
#else
static const uint kMaxTransmissionBounces = 10;
#endif
static const bool kComputeDirect = COMPUTE_DIRECT;
static const bool kUseImportanceSampling = USE_IMPORTANCE_SAMPLING;
static const bool kUseAnalyticLights = USE_ANALYTIC_LIGHTS;
static const bool kUseEmissiveLights = USE_EMISSIVE_LIGHTS;
static const bool kUseEnvLight = USE_ENV_LIGHT;
static const bool kUseEnvBackground = USE_ENV_BACKGROUND;
static const float3 kDefaultBackgroundColor = float3(0, 0, 0);
static const float kRayTMax = FLT_MAX;

/**
 * Payload for shadow ray.
 */
struct ShadowRayData
{
    bool visible;
};

/**
 * Payload for scatter ray (up to 72B).
 */
struct ScatterRayData
{
    float3 radiance;  ///< Accumulated outgoing radiance from path.
    bool terminated;  ///< Set to true when path is terminated.
    float3 thp;       ///< Current path throughput. This is updated at each path vertex.
    uint pathLength;          ///< Upstream's surface budget: non-transmission scatters at secondary hits (the primary hit's scatter is free, as upstream).
    uint transmissionBounces; ///< A186: transmission scatters at secondary hits, bounded by kMaxTransmissionBounces.
    uint depth;               ///< Scatters at secondary hits of any lobe (upstream's pathLength for the kComputeDirect tests).
    bool transmissionOnly;    ///< A186: every scatter so far was a transmission (the vertex is primary visibility through glass).
    float3 origin;            ///< Next path segment origin.
    float3 direction; ///< Next path segment direction.

    SampleGenerator sg; ///< Per-ray state for the sample generator (up to 16B).

    /**
     * Initializes ray payload with default parameters.
     */
    __init(SampleGenerator sg)
    {
        this.terminated = false;
        this.pathLength = 0;
        this.transmissionBounces = 0;
        this.depth = 0;
        this.transmissionOnly = true;
        this.radiance = float3(0, 0, 0);
        this.thp = float3(1, 1, 1);
        this.origin = float3(0, 0, 0);
        this.direction = float3(0, 0, 0);
        this.sg = sg;
    }
};

/**
 * Setup ShadingData based on loaded vertex/material attributes for a hit point.
 * @param[in] hit Hit information.
 * @param[in] rayOrigin Ray origin.
 * @param[in] rayDir Normalized ray direction.
 * @return ShadingData struct.
 */
ShadingData loadShadingData(const HitInfo hit, const float3 rayOrigin, const float3 rayDir)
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
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_DISPLACED_TRIANGLE_MESH)
    if (hit.getType() == HitType::DisplacedTriangle)
    {
        const DisplacedTriangleHit displacedTriangleHit = hit.getDisplacedTriangleHit();
        v = gScene.getVertexData(displacedTriangleHit, -rayDir);
        materialID = gScene.getMaterialID(displacedTriangleHit.instanceID);
    }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_CURVE)
    if (hit.getType() == HitType::Curve)
    {
        const CurveHit curveHit = hit.getCurveHit();
        v = gScene.getVertexDataFromCurve(curveHit);
        materialID = gScene.getMaterialID(curveHit.instanceID);
    }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_SDF_GRID)
    if (hit.getType() == HitType::SDFGrid)
    {
        const SDFGridHit sdfGridHit = hit.getSDFGridHit();
        v = gScene.getVertexDataFromSDFGrid(sdfGridHit, rayOrigin, rayDir);
        materialID = gScene.getMaterialID(sdfGridHit.instanceID);
    }
#endif

    ShadingData sd = gScene.materials.prepareShadingData(v, materialID, -rayDir);

    return sd;
}

/**
 * Returns the primary ray's direction.
 */
float3 getPrimaryRayDir(uint2 launchIndex, uint2 launchDim, const Camera camera)
{
    if (is_valid(gViewW))
    {
        // If we have the view vector bound as a buffer, just fetch it. No need to compute anything.
        return -gViewW[launchIndex].xyz;
    }
    else
    {
        // Compute the view vector. This must exactly match what the G-buffer pass is doing (jitter etc.).
        // Note that we do not take depth-of-field into account as it would require exactly matching the
        // sample generator between the passes, which is error prone. The host side will issue a warning instead.
        return camera.computeRayPinhole(launchIndex, launchDim).dir;
    }
}

/**
 * Traces a shadow ray towards a light source.
 * @param[in] origin Ray origin for the shadow ray.
 * @param[in] dir Direction from shading point towards the light source (normalized).
 * @param[in] distance Distance to the light source.
 * @return Transmittance toward the light.
 */
float traceShadowRay(float3 origin, float3 dir, float distance, uint transparentBudget)
{
    // WebFalcor: shadow ray via software BVH visibility query.
    SceneRayQuery<1> query; // native anyHit shaders alpha-test
    const Ray ray = Ray(origin, dir, 0.f, distance);
    return query.traceAlphaTransmittance(ray, transparentBudget);
}

/**
 * Traces a scatter ray based on ray parameters stored in the ray payload.
 * @param[in] rayData Describes the ray parameters. The struct is modified based on the result.
 */
void traceScatterRay(inout ScatterRayData rayData, inout uint transparentBounces)
{
    // WebFalcor: closest-hit via software BVH; miss logic inlined from scatterMiss.
    SceneRayQuery<1> query; // native anyHit shaders alpha-test
    const Ray ray = Ray(rayData.origin, rayData.direction, 0.f, kRayTMax);
    float hitT;
    HitInfo hit;
    if (!query.traceAlphaScatter(ray, MAX_TRANSPARENT_BOUNCES, transparentBounces, rayData.sg, hit, hitT))
    {
        rayData.terminated = true;
        return;
    }
    if (hit.isValid())
    {
        handleHit(hit, rayData, transparentBounces);
    }
    else
    {
        // Ray missed the scene. Mark the ray as terminated.
        rayData.terminated = true;

        // Add contribution from distant light (env map) in this direction.
        if (kUseEnvLight && (kComputeDirect || rayData.depth > 0))
        {
            float3 Le = gScene.envMap.eval(rayData.direction);
            rayData.radiance += rayData.thp * Le;
        }
    }
}

/**
 * Evaluates the direct illumination from analytic lights.
 * This function samples Falcor's light list uniformly with one shadow ray.
 * @param[in] sd Shading data.
 * @param[in] mi Material instance.
 * @param[in,out] sg SampleGenerator object.
 * @return Outgoing radiance in view direction.
 */
float3 evalDirectAnalytic(const ShadingData sd, const IMaterialInstance mi, inout SampleGenerator sg, uint transparentBounces)
{
    const uint lightCount = gScene.getLightCount();
    if (lightCount == 0)
        return float3(0.f);

    // Pick one of the analytic light sources randomly with equal probability.
    const uint lightIndex = min(uint(sampleNext1D(sg) * lightCount), lightCount - 1);
    float invPdf = lightCount; // Light selection pdf = 1.0 / lightCount.

    // Sample local light source.
    AnalyticLightSample ls;
    const LightData light = gScene.getLight(lightIndex);
    if (!sampleLight(sd.posW, light, sg, ls))
        return float3(0.f);

    // Reject sample if not in the hemisphere of a BSDF lobe.
    const uint lobeTypes = mi.getLobeTypes(sd);
    const bool hasReflection = lobeTypes & uint(LobeType::Reflection);
    const bool hasTransmission = lobeTypes & uint(LobeType::Transmission);
    float NdotL = dot(sd.getOrientedFaceNormal(), ls.dir);
    if ((NdotL <= kMinCosTheta && !hasTransmission) || (NdotL >= -kMinCosTheta && !hasReflection))
        return float3(0.f);

    // Get origin with offset applied in direction of the geometry normal to avoid self-intersection.
    const float3 origin = computeRayOrigin(sd.posW, dot(sd.faceN, ls.dir) >= 0.f ? sd.faceN : -sd.faceN);

    // Test visibility by tracing a shadow ray.
    const float transmittance = light.shadowDisabled != 0u ? 1.f : traceShadowRay(origin, ls.dir, ls.distance, MAX_TRANSPARENT_BOUNCES - transparentBounces);
    if (transmittance == 0.f)
        return float3(0.f);

    // Evaluate contribution.
    return mi.eval(sd, ls.dir, sg) * ls.Li * (transmittance * invPdf);
}

/**
 * Generate a new scatter ray or terminate.
 * A186: each lobe has its own budget, checked before the outgoing segment is traced. Scatters at secondary hits use
 * the surface budget kMaxBounces (non-transmission) or kMaxTransmissionBounces (transmission); the primary hit's
 * scatter is free for both, as upstream counts it and as native PathTracer counts transmission (N panes of glass need
 * N - 1 transmission bounces). When the surface budget is spent and the material has no transmission lobe
 * (or no transmission budget is left), the path ends without sampling, so opaque paths end where upstream's do and
 * draw the same random numbers.
 * @param[in] sd Shading data.
 * @param[in] mi Material instance.
 * @param[in] isCurveHit True if on curve hit.
 * @param[in] rayOrigin Ray origin for the new ray.
 * @param[in] isPrimary True for the scatter at the primary hit.
 * @param[in,out] rayData Ray payload.
 * @return True if the path continues.
 */
bool generateScatterRay(const ShadingData sd, const IMaterialInstance mi, bool isCurveHit, float3 rayOrigin, bool isPrimary, inout ScatterRayData rayData)
{
    const bool surfaceBudget = isPrimary || rayData.pathLength < kMaxBounces;
    const bool transmissionBudget = isPrimary || rayData.transmissionBounces < kMaxTransmissionBounces;
    const bool canTransmit = transmissionBudget && (mi.getLobeTypes(sd) & (uint)LobeType::Transmission) != 0;
    if (!surfaceBudget && !canTransmit) return false;

    // Sample material.
    BSDFSample bsdfSample;
    if (mi.sample(sd, rayData.sg, bsdfSample, kUseImportanceSampling))
    {
        const bool isTransmission = bsdfSample.isLobe(LobeType::Transmission);
        if (isTransmission)
        {
            if (!transmissionBudget) return false;
            if (!isPrimary) rayData.transmissionBounces++;
        }
        else
        {
            if (!surfaceBudget) return false;
            if (!isPrimary) rayData.pathLength++;
            rayData.transmissionOnly = false;
        }
        if (!isPrimary) rayData.depth++;
        rayData.origin = rayOrigin;
        if (!isCurveHit && isTransmission)
        {
            rayData.origin = sd.computeRayOrigin(false);
        }
        rayData.direction = bsdfSample.wo;
        rayData.thp *= bsdfSample.weight;
        return any(rayData.thp > 0.f);
    }

    return false;
}

/**
 * Process a hit.
 * Loads the shading data, samples analytic lights and samples a new scatter ray.
 * Terminates the path if maximum number of bounces is reached.
 * @param[in] hit Hit info.
 * @param[in,out] rayData Ray payload.
 *
 */
void handleHit(const HitInfo hit, inout ScatterRayData rayData, uint transparentBounces)
{
    const bool isCurveHit = hit.getType() == HitType::Curve;

    // Load shading data.
    ShadingData sd = loadShadingData(hit, rayData.origin, rayData.direction);

    // Create material instance.
    let lod = ExplicitLodTextureSampler(0.f);
    let mi = gScene.materials.getMaterialInstance(sd, lod);

    // Add emitted light.
    if (kUseEmissiveLights && (kComputeDirect || rayData.depth > 0))
    {
        rayData.radiance += rayData.thp * mi.getProperties(sd).emission;
    }

    // Compute ray origin for new rays spawned from the hit.
    float3 rayOrigin;
    if (isCurveHit)
    {
        // For curves, we set the new origin at the sphere center.
        rayOrigin = sd.posW - sd.curveRadius * sd.frame.N;
    }
    else
    {
        rayOrigin = sd.computeRayOrigin();
    }

    // Add contribution of direct light from analytic lights while the surface budget remains (upstream), or at a
    // vertex seen only through transmission, which is lit like the primary hit (A186).
    if (kUseAnalyticLights && (rayData.pathLength < kMaxBounces || rayData.transmissionOnly))
    {
        float3 Lr = evalDirectAnalytic(sd, mi, rayData.sg, transparentBounces);
        rayData.radiance += rayData.thp * Lr;
    }

    // Generate scatter ray for the next path segment (checked against its lobe's budget before it is traced).
    // The raygen shader will continue the path based on the returned payload.
    if (!generateScatterRay(sd, mi, isCurveHit, rayOrigin, false, rayData))
    {
        rayData.terminated = true;
        return;
    }
}

/**
 * This is the main entry point for the minimal path tracer.
 *
 * One path per pixel is generated, which is traced into the scene.
 * The path tracer is written as a for-loop over path segments.
 *
 * Built-in light sources (point, directional) are sampled explicitly at each
 * path vertex. The contributions from area lights (env map and mesh lights)
 * are explicitly added by the scatter ray hit/miss shaders.
 *
 * @param[in] pixel Pixel to trace a path for.
 * @param[in] frameDim Dimension of the frame in pixels.
 * @return Returns the estimated color (radiance).
 */
float3 tracePath(const uint2 pixel, const uint2 frameDim)
{
    float3 outColor = float3(0.f);

    const float3 primaryRayOrigin = gScene.camera.getPosition();
    const float3 primaryRayDir = getPrimaryRayDir(pixel, frameDim, gScene.camera);

    HitInfo hit = HitInfo(gVBuffer[pixel]);
    SampleGenerator sg = SampleGenerator(pixel, gFrameCount);
    for (uint i = 0; i < gPRNGDimension; i++) sampleNext1D(sg);
    uint transparentBounces = 0u;
#ifdef SCENE_HAS_ALPHA_BLEND
    if (hit.isValid() && sampleAlphaBlendPassThrough(hit, sg))
    {
        if (MAX_TRANSPARENT_BOUNCES == 0) return float3(0.f);
        ++transparentBounces;
        const ShadingData sd = loadShadingData(hit, primaryRayOrigin, primaryRayDir);
        const float3 normal = dot(sd.faceN, primaryRayDir) >= 0.f ? sd.faceN : -sd.faceN;
        const float3 afterHit = computeRayOrigin(sd.posW, normal);
        const Ray ray = Ray(primaryRayOrigin, primaryRayDir, afterAlphaBlendHit(dot(afterHit - primaryRayOrigin, primaryRayDir)), kRayTMax);
        SceneRayQuery<1> query;
        float hitT;
        if (!query.traceAlphaScatter(ray, MAX_TRANSPARENT_BOUNCES, transparentBounces, sg, hit, hitT)) return float3(0.f);
    }
#endif
    if (hit.isValid())
    {
        // Pixel represents a valid primary hit. Compute its contribution.

        const bool isCurveHit = hit.getType() == HitType::Curve;

        // Load shading data.
        ShadingData sd = loadShadingData(hit, primaryRayOrigin, primaryRayDir);

        // Create material instance at shading point.
        let lod = ExplicitLodTextureSampler(0.f);
        let mi = gScene.materials.getMaterialInstance(sd, lod);

        // Compute ray origin for new rays spawned from the G-buffer.
        float3 rayOrigin;
        if (isCurveHit)
        {
            // For curves, we set the new origin at the sphere center.
            rayOrigin = sd.posW - sd.curveRadius * sd.frame.N;
        }
        else
        {
            rayOrigin = sd.computeRayOrigin();
        }

        if (kComputeDirect)
        {
            // Always output directly emitted light, independent of whether emissive materials are treated as light sources or not.
            outColor += mi.getProperties(sd).emission;

            // Add contribution of direct light from analytic lights.
            // Light probe and mesh lights are handled by the scatter ray hit/miss shaders.
            outColor += kUseAnalyticLights ? evalDirectAnalytic(sd, mi, sg, transparentBounces) : float3(0.f);
        }

        // Prepare ray payload.
        ScatterRayData rayData = ScatterRayData(sg);

        // Generate scatter ray.
        if (!generateScatterRay(sd, mi, isCurveHit, rayOrigin, true, rayData))
            rayData.terminated = true;

        // Follow path into the scene and compute its total contribution: at most the primary segment plus one per
        // budgeted scatter (upstream traces kMaxBounces + 1 segments; each transmission adds one).
        for (uint depth = 0; depth <= (kMaxBounces + kMaxTransmissionBounces) && !rayData.terminated; depth++)
        {
            // Trace scatter ray. If it hits geometry, the closest hit shader samples
            // direct illumination and generates the next scatter ray.
            traceScatterRay(rayData, transparentBounces);
        }

        // Store contribution from scatter ray.
        outColor += rayData.radiance;
    }
    else
    {
        // Background pixel.
        outColor = kUseEnvBackground ? gScene.envMap.eval(primaryRayDir) : kDefaultBackgroundColor;
    }

    return outColor;
}

//
// Shader entry points for miss shaders.
//



//
// Shader entry points for TriangleMesh hit groups.
//




//
// Shader entry points for DisplacedTriangleMesh hit groups.
//



//
// Shader entry points for Curve hit groups.
//



//
// Shader entry points for SDFGrid hit groups.
//



//
// Shader entry point for ray generation shader.
//



// WebFalcor: compute megakernel entry replacing the raygeneration shader.
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;

    float3 color = tracePath(pixel, gFrameDim);

    gOutputColor.Store(pixel, float4(color, 1.f));
}
