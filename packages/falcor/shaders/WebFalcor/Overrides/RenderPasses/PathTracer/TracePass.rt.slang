/**
 * WebFalcor override of RenderPasses/PathTracer/TracePass.rt.slang (docs §5
 * megakernel lowering). Diffs vs upstream:
 * - RT pipeline (raygen/closesthit/anyhit/miss/intersection + TraceRay) ->
 *   compute megakernel over SceneRayQuery; Scheduler.nextHit performs the
 *   query and dispatches handleHit/handleMiss inline, keeping the PathPayload
 *   pack/unpack roundtrip for quantization parity.
 * - ReorderingScheduler (SER/HitObject API) omitted: WGSL has no SER; USE_SER
 *   must be 0. Curve/displaced/SDF hit groups fold into the query's HitInfo.
 * - '= {}' zero-inits replaced (newer Slang).
 * - Frame dim from gPathTracer.params (no DispatchRaysDimensions in compute).
 * - Grid volumes (web addition, compiled only with USE_GRID_VOLUMES): each path
 *   segment is tracked through the scene's first GridVolume (delta tracking,
 *   PathTracedGridVolume.slang); a real collision becomes a volume scatter
 *   vertex (NEE + Henyey-Greenstein sampling) and NEE shadow rays from surfaces
 *   also pass the medium. Without the define the kernel is unchanged. See
 *   docs/path-traced-grid-volumes-design.md.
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

#include "Scene/SceneDefines.slangh"
import Scene.RaytracingInline;
import Scene.Intersection;
import Utils.Geometry.GeometryHelpers;
import LoadShadingData;
import Rendering.Utils.PixelStats;
import RenderPasses.Shared.Denoising.NRDConstants;
import Utils.Math.PackedFormats;
import Utils.Math.FormatConversion;
import PathTracer;
import PathTracerNRD;

#if USE_SER
#error WebFalcor: USE_SER is unsupported (no shader execution reordering in WGSL)
#endif

// Grid volumes act on the main trace only; the NRD delta reflection/transmission variants stay as upstream.
#if ((defined(USE_GRID_VOLUMES) && USE_GRID_VOLUMES) || (defined(USE_HEIGHT_FOG) && USE_HEIGHT_FOG)) && !defined(DELTA_REFLECTION_PASS) && !defined(DELTA_TRANSMISSION_PASS)
#define TRACE_GRID_VOLUMES 1
#else
#define TRACE_GRID_VOLUMES 0
#endif

#if TRACE_GRID_VOLUMES
import PathTracedGridVolume;
import Rendering.Volumes.PhaseFunction;
import Utils.Math.HashUtils;
import Utils.Sampling.TinyUniformSampleGenerator;
#endif

ParameterBlock<PathTracer> gPathTracer;
static Scheduler gScheduler;

struct PathPayload
{
    uint4 packed[5];

    PackedHitInfo hit;
    GuideData guideData;
    InteriorList interiorList;  ///< Interior list. Keeping track of a stack of materials with medium properties. The size depends on the config (4B/item).
    SampleGenerator sg;         ///< Sample generator state. Typically 4-16B.

    static PathPayload pack(const PathState path)
    {
        PathPayload p; // WebFalcor: '= {}' rejected by newer Slang

        p.packed[0].xyz = asuint(path.origin);
        p.packed[0].w = path.id;

        p.packed[1].xyz = asuint(path.dir);
        p.packed[1].w = path.flagsAndVertexIndex;

        p.packed[2].xyz = asuint(path.normal);
        p.packed[2].w = uint(path.rejectedHits) | ((f32tof16(path.sceneLength) & 0xffff) << 16);

        p.packed[3].xyz = asuint(path.thp);
        p.packed[3].w = path.bounceCounters;

        p.packed[4].xyz = asuint(path.L);
        p.packed[4].w = asuint(path.pdf);

        p.hit = path.hit.pack();
        p.guideData = path.guideData;
        p.interiorList = path.interiorList;
        p.sg = path.sg;

        return p;
    }

    static PathState unpack(const PathPayload p)
    {
        PathState path; // WebFalcor: '= {}' rejected by newer Slang

        path.origin = asfloat(p.packed[0].xyz);
        path.id = p.packed[0].w;

        path.dir = asfloat(p.packed[1].xyz);
        path.flagsAndVertexIndex = p.packed[1].w;

        path.normal = asfloat(p.packed[2].xyz);
        path.rejectedHits = uint16_t(p.packed[2].w & 0xffff);
        path.sceneLength = float16_t(f16tof32(p.packed[2].w >> 16));

        path.thp = asfloat(p.packed[3].xyz);
        path.bounceCounters = p.packed[3].w;

        path.L = asfloat(p.packed[4].xyz);
        path.pdf = asfloat(p.packed[4].w);

        path.hit = unpackHitInfo(p.hit);
        path.guideData = p.guideData;
        path.interiorList = p.interiorList;
        path.sg = p.sg;

        return path;
    }
};

/** Visibility through surfaces and, when enabled, the grid volume. */
struct VisibilityQuery : IVisibilityQuery
{
    uint transparentBudget;
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
    float rayTime;
#endif
#if TRACE_GRID_VOLUMES
    TinyUniformSampleGenerator volumeSampler;
#endif

    [mutating]
    float evalVisibilityTransmittance(const Ray ray, const uint2 endpoint)
    {
        SceneRayQuery<kUseAlphaTest> sceneRayQuery;
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
        const float surfaceT = sceneRayQuery.traceAlphaTransmittanceAtTime(ray, rayTime, transparentBudget, endpoint);
#else
        const float surfaceT = sceneRayQuery.traceAlphaTransmittance(ray, transparentBudget, endpoint);
#endif
#if TRACE_GRID_VOLUMES
        if (surfaceT == 0.f) return 0.f;
        PathHeightFogData fog = {};
#if USE_HEIGHT_FOG
        fog = gPathTracer.heightFog;
#endif
        return PathTracedGridVolume::sampleVisibility(ray.origin, ray.dir, ray.tMin, ray.tMax, volumeSampler, fog) ? surfaceT : 0.f;
#else
        return surfaceT;
#endif
    }
};

VisibilityQuery createVisibilityQuery(inout PathState path, const float rayTime)
{
    VisibilityQuery vq;
    vq.transparentBudget = MAX_TRANSPARENT_BOUNCES - path.getBounces(kTransparentBounceType);
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
    vq.rayTime = rayTime;
#endif
#if TRACE_GRID_VOLUMES
    vq.volumeSampler = TinyUniformSampleGenerator(jenkinsHash(path.sg.next()));
#endif
    return vq;
}

struct Scheduler
{
    /** Handle a miss.
        \param[in,out] payload Payload data.
    */
    void handleMiss(inout PathPayload payload)
    {
        PathState path = PathPayload::unpack(payload);
        path.clearHit();
        path.sceneLength = float16_t(kNRDInvalidPathLength);

        gPathTracer.setupPathLogging(path);
        gPathTracer.handleMiss(path);

        payload = PathPayload::pack(path);
    }

    /** Handle a hit.
        \param[in,out] payload Payload data.
        \param[in] hit Hit info.
        \param[in] hitT Hit distance.
    */
    void handleHit(inout PathPayload payload, const HitInfo hit, const float hitT, inout float3 lightSamplePos, const float rayTime)
    {
        PathState path = PathPayload::unpack(payload);
        path.setHit(hit);
#if PT_CAMERA_SHUTTER
        if (path.getVertexIndex() > 1)
#endif
            path.sceneLength += float16_t(hitT);

        gPathTracer.setupPathLogging(path);

#if defined(DELTA_REFLECTION_PASS)
        gPathTracer.handleDeltaReflectionHit(path);
#elif defined(DELTA_TRANSMISSION_PASS)
        gPathTracer.handleDeltaTransmissionHit(path);
#else
        VisibilityQuery vq = createVisibilityQuery(path, rayTime);
        gPathTracer.handleHit(path, vq, lightSamplePos, rayTime);
#endif

        payload = PathPayload::pack(path);
    }

#if TRACE_GRID_VOLUMES
    /** Tracks the path's current segment [tMin, tMax] through the grid volume.
        Emission met on the way is added to the path; a real collision turns into a volume scatter vertex.
        \param[in,out] path Path state; origin and dir describe the segment.
        \return True if the segment ended in the medium (the surface hit or miss must then be skipped).
    */
    PathHeightFogData currentHeightFog()
    {
#if USE_HEIGHT_FOG
        return gPathTracer.heightFog;
#else
        return {};
#endif
    }

    bool traceGridVolumeSegment(inout PathState path, const float tMin, const float tMax, const float rayTime,
                                const float3 lightSamplePos = float3(0.f), const bool hasPreviousScatter = false)
    {
        const GridVolumeSegment segment = PathTracedGridVolume::trackSegment(path.origin, path.dir, tMin, tMax, path.sg, currentHeightFog());
        gPathTracer.addToPathContribution(path, segment.emission, path.getVertexIndex() <= 2);
#if !defined(DELTA_REFLECTION_PASS) && !defined(DELTA_TRANSMISSION_PASS)
        // Evaluate lamps up to the actual collision before it changes the previous vertex state.
        if (hasPreviousScatter)
        {
            const float lampMaxT = segment.scattered ? segment.distance : tMax;
            gPathTracer.accumulateAnalyticAreaLights(path, lightSamplePos, path.origin, path.dir, tMin, lampMaxT);
        }
#endif
        if (!segment.scattered) return false;

        path.clearHit();
        handleVolumeScatter(path, path.origin + segment.distance * path.dir, segment.albedo, segment.anisotropy, rayTime);
        return true;
    }

    /** Handles a real collision in the participating medium, mirroring the steps of PathTracer::handleHit for a surface:
        bounce limit, NEE with MIS against the phase function, then phase-function sampling of the next segment.
        \param[in,out] path Path state at the collision.
        \param[in] position World-space collision position.
        \param[in] albedo Throughput weight of the collision.
        \param[in] anisotropy Henyey-Greenstein g of the colliding medium.
        \param[in] rayTime Explicit shutter ray time in [0, 1] (A6 / A7 / B1).
    */
    void handleVolumeScatter(inout PathState path, const float3 position, const float3 albedo, const float anisotropy, const float rayTime)
    {
        gPathTracer.updatePathThroughput(path, albedo);

        // As in handleHit: a vertex past the bounce limit only contributes what was gathered on the way in.
        if (gPathTracer.hasFinishedSurfaceBounces(path) || all(path.thp == 0.f))
        {
            path.terminate();
            return;
        }

        // Phase-function convention: both directions point away from the vertex.
        const float3 wi = -path.dir;
        const HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(anisotropy);

        path.setLightSampled(false, false);
        if (kUseNEE)
        {
            // A medium vertex has no surface: zero face normal, so both hemispheres are sampled and no offset is applied.
            const PathTracer::PathVertex vertex = PathTracer::PathVertex(path.getVertexIndex(), position);
            PathTracer::LightSample ls;
            if (gPathTracer.generateLightSample(vertex, true, true, path.sg, ls, rayTime))
            {
                if (kUseMIS && ls.lightType != (uint)PathTracer::LightType::Analytic)
                {
                    ls.Li *= gPathTracer.evalMIS(1, ls.pdf, 1, phase.evalPdf(wi, ls.dir));
                }
                const float3 Lr = phase.eval(wi, ls.dir) * ls.Li;
                if (any(Lr > 0.f))
                {
                    const Ray ray = ls.getVisibilityRay();
                    logTraceRay(PixelStatsRayType::Visibility);
                    SceneRayQuery<kUseAlphaTest> sceneRayQuery;
                    const uint remaining = MAX_TRANSPARENT_BOUNCES - path.getBounces(kTransparentBounceType);
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
                    const float surfaceT = sceneRayQuery.traceAlphaTransmittanceAtTime(ray, rayTime, remaining, ls.emissiveEndpoint);
#else
                    const float surfaceT = sceneRayQuery.traceAlphaTransmittance(ray, remaining, ls.emissiveEndpoint);
#endif
                    if (surfaceT > 0.f)
                    {
                        const float transmittance = PathTracedGridVolume::evalTransmittance(ray.origin, ray.dir, ray.tMin, ray.tMax, path.sg, currentHeightFog());
                        gPathTracer.addToPathContribution(path, Lr * (surfaceT * transmittance), path.getVertexIndex() <= 1);
                    }
                }
            }
            path.setLightSampled(true, true);
        }

        if (gPathTracer.usesRouletteAtVertex(path) &&
            gPathTracer.terminatePathByRussianRoulette(path, sampleNext1D(path.sg))) return;

        // Henyey-Greenstein sampling is exact, so its weight is 1 and the throughput stays.
        float3 wo;
        float pdf;
        float3 weight;
        phase.sample(wi, wo, pdf, weight, path.sg);

        path.origin = position;
        path.dir = wo;
        path.pdf = pdf;
        // The zero normal matches the NEE vertex above, so emissive-hit MIS evaluates the same light pdf.
        path.normal = float3(0.f);
        path.clearEventFlags();
        path.setDeltaOnlyPath(false);
        // Volume vertices share the diffuse bounce budget (maxDiffuseBounces / maxSurfaceBounces).
        path.incrementBounces(BounceType::Diffuse);
    }

    /** Traces the camera segment of a path whose camera ray meets the grid volume.
        GeneratePaths left such pixels to this pass even without a surface hit.
        \param[in,out] path Path state from generatePath.
    */
    void traceCameraSegmentThroughVolume(inout PathState path, inout float3 lightSamplePos, const float rayTime)
    {
        if (path.isHit())
        {
            const float hitDistance = length(loadShadingData(path.hit, path.origin, path.dir).posW - path.origin);
            if (traceGridVolumeSegment(path, 0.f, hitDistance, rayTime)) return;
            VisibilityQuery vq = createVisibilityQuery(path, rayTime);
            gPathTracer.handleHit(path, vq, lightSamplePos, rayTime);
        }
        else
        {
            // The camera segment is the first traced segment: its end (scatter vertex or miss) is vertex 1.
            path.incrementVertexIndex();
            if (traceGridVolumeSegment(path, 0.f, kRayTMax, rayTime)) return;
            path.sceneLength = float16_t(kNRDInvalidPathLength);
            gPathTracer.handleMiss(path);
        }
    }
#endif

    /** Trace the next path segment through transparent surfaces and the medium.
        \param[in,out] path Path state.
        \param[in,out] lightSamplePos Preserved un-offset receiver position (sd.posW) for reverse area-light MIS.
    */
    void nextHit(inout PathState path, inout float3 lightSamplePos, const float rayTime,
                 float tMin = 0.f, bool advanceVertex = true, float tMax = kRayTMax)
    {
        if (advanceVertex) path.incrementVertexIndex();

        // Keep payload quantization consistent with the native RT pipeline.
        logTraceRay(PixelStatsRayType::ClosestHit);
        Ray ray = path.getScatterRay();
        ray.tMin = max(ray.tMin, tMin);
        ray.tMax = tMax;
#if PT_CAMERA_SHUTTER
        const bool hasPreviousScatter = advanceVertex && path.getVertexIndex() > 1;
#else
        const bool hasPreviousScatter = advanceVertex;
#endif
        SceneRayQuery<kUseAlphaTest> sceneRayQuery;
        HitInfo hit;
        float hitT;
        // The camera ray keeps Cycles' "Is Camera Ray" through transparent (null-event) continuations, so a
        // KHR_materials_unlit surface behind an alpha-blended one stays visible to it (A387).
        const bool cameraSegment = !advanceVertex || path.getVertexIndex() <= 1;
#if TRACE_GRID_VOLUMES && defined(SCENE_HAS_ALPHA_BLEND)
        // Each medium segment ends before spending a null event at its surface.
        float segmentStart = advanceVertex ? ray.tMin : 0.f;
        const uint limit = MAX_TRANSPARENT_BOUNCES;
        while (true)
        {
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
            hit = sceneRayQuery.traceRayAtTime(ray, rayTime, hitT);
#else
            hit = sceneRayQuery.traceRay(ray, hitT);
#endif
            if (traceGridVolumeSegment(path, segmentStart, hit.isValid() ? hitT : ray.tMax, rayTime,
                                       lightSamplePos, hasPreviousScatter)) return;
            if (!hit.isValid() || !sampleAlphaBlendPassThrough(hit, path.sg, cameraSegment)) break;
            if (path.getBounces(kTransparentBounceType) >= limit)
            {
                path.terminate();
                return;
            }
            path.incrementBounces(kTransparentBounceType);
            segmentStart = hitT;
            ray.tMin = afterAlphaBlendHit(hitT);
        }
#else
        uint transparentBounces = path.getBounces(kTransparentBounceType);
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
        const bool reachedHit = sceneRayQuery.traceAlphaScatterAtTime(ray, rayTime, MAX_TRANSPARENT_BOUNCES, transparentBounces, path.sg, hit, hitT, cameraSegment);
#else
        const bool reachedHit = sceneRayQuery.traceAlphaScatter(ray, MAX_TRANSPARENT_BOUNCES, transparentBounces, path.sg, hit, hitT, cameraSegment);
#endif
        const float segmentMaxT = hit.isValid() ? hitT : ray.tMax;
#if TRACE_GRID_VOLUMES
        const float segmentMinT = advanceVertex ? ray.tMin : 0.f;
        if (traceGridVolumeSegment(path, segmentMinT, segmentMaxT, rayTime, lightSamplePos, hasPreviousScatter)) return;
#elif !defined(DELTA_REFLECTION_PASS) && !defined(DELTA_TRANSMISSION_PASS)
        if (hasPreviousScatter) gPathTracer.accumulateAnalyticAreaLights(path, lightSamplePos, ray.origin, ray.dir, ray.tMin, segmentMaxT);
#endif
        if (!reachedHit)
        {
            path.terminate();
            return;
        }
        path.setBounces(kTransparentBounceType, transparentBounces);
#endif
        PathPayload payload = PathPayload::pack(path);
        if (hit.isValid()) handleHit(payload, hit, hitT, lightSamplePos, rayTime);
        else handleMiss(payload);

        path = PathPayload::unpack(payload);
    }

    /** Traces a path and write result to output.
        \param[in] pathID Path ID.
    */
    void tracePath(uint pathID, uint pixelSpp)
    {
        PathState path; // WebFalcor: '= {}' rejected by newer Slang
        float3 lightSamplePos = float3(0.f);

        gPathTracer.generatePath(pathID, path);
        gPathTracer.setupPathLogging(path);

        float rayTime = defaultFrameMotionTime();
#if PT_CAMERA_SHUTTER
        const Ray primaryRay = gPathTracer.sampleShutterRay(path, pixelSpp, rayTime);
        path.origin = primaryRay.origin;
        path.dir = primaryRay.dir;
        // The primary segment uses the sampled camera's near/far clipping.
        nextHit(path, lightSamplePos, rayTime, primaryRay.tMin, true, primaryRay.tMax);
#else
#if TRACE_GRID_VOLUMES && defined(SCENE_HAS_ALPHA_BLEND)
        if (PathTracedGridVolume::meetsVolume(path.origin, path.dir, 0.f, kRayTMax))
        {
            const float farT = gScene.camera.getRayClipInterval(path.dir).y;
            nextHit(path, lightSamplePos, rayTime, 0.f, !path.isHit(), farT);
            while (path.isActive()) nextHit(path, lightSamplePos, rayTime);
            gPathTracer.writeOutput(path);
            return;
        }
#endif
#ifdef SCENE_HAS_ALPHA_BLEND
        if (path.isHit() && sampleAlphaBlendPassThrough(path.hit, path.sg, true))
        {
            if (MAX_TRANSPARENT_BOUNCES > 0u)
            {
                path.incrementBounces(kTransparentBounceType);
                const ShadingData sd = loadShadingData(path.hit, path.origin, path.dir);
                const float3 normal = dot(sd.faceN, path.dir) >= 0.f ? sd.faceN : -sd.faceN;
                const float3 afterHit = computeRayOrigin(sd.posW, normal);
                // A null event advances the ray without starting a new camera segment.
                const float farT = gScene.camera.getRayClipInterval(path.dir).y;
                nextHit(path, lightSamplePos, rayTime, afterAlphaBlendHit(dot(afterHit - path.origin, path.dir)), false, farT);
                while (path.isActive()) nextHit(path, lightSamplePos, rayTime);
            }
#if !defined(DELTA_REFLECTION_PASS) && !defined(DELTA_TRANSMISSION_PASS)
            gPathTracer.writeOutput(path);
#endif
            return;
        }
#endif

#if TRACE_GRID_VOLUMES
        // Camera rays through the medium (with or without a surface behind it) take the volume-aware camera segment.
        if (PathTracedGridVolume::meetsVolume(path.origin, path.dir, 0.f, kRayTMax))
        {
            traceCameraSegmentThroughVolume(path, lightSamplePos, rayTime);
            while (path.isActive())
            {
                nextHit(path, lightSamplePos, rayTime);
            }
            gPathTracer.writeOutput(path);
            return;
        }
#endif

        // Handle primary hit/miss.
        if (path.isHit())
        {
#if defined(DELTA_REFLECTION_PASS)
            gPathTracer.handleDeltaReflectionHit(path);
#elif defined(DELTA_TRANSMISSION_PASS)
            gPathTracer.handleDeltaTransmissionHit(path);
#else
            VisibilityQuery vq = createVisibilityQuery(path, rayTime);
            gPathTracer.handleHit(path, vq, lightSamplePos, rayTime);
#endif
        }
        else
        {
            // Note the primary miss has already been handled by the separate path generation pass
            // the path tracer runs first. Abort execution here to avoid double work.
            return;
        }
#endif

        // Trace path.
        while (path.isActive())
        {
            nextHit(path, lightSamplePos, rayTime, 0.f, true, kRayTMax);
        }

#if !defined(DELTA_REFLECTION_PASS) && !defined(DELTA_TRANSMISSION_PASS)
        gPathTracer.writeOutput(path);
#endif
    }

    /** Runs the path tracer for a single pixel.
        \param[in] pixel Pixel index.
    */
    void run(uint2 pixel)
    {
        // Determine number of samples to take.
        uint samplesRemaining = kSamplesPerPixel;
        if (kSamplesPerPixel == 0)
        {
            samplesRemaining = gPathTracer.sampleCount[pixel];
        }

#if PT_CAMERA_SHUTTER
        samplesRemaining = min(samplesRemaining, kMaxSamplesPerPixel);
#endif
        const uint pixelSpp = samplesRemaining;

        // Loop over samples.
        while (samplesRemaining > 0)
        {
            samplesRemaining -= 1;
            uint pathID = pixel.x | (pixel.y << 12) | (samplesRemaining << 24);
            tracePath(pathID, pixelSpp);
        }
    }
}

//
// Compute entry point replacing the ray generation shader.
//

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    uint2 pixel = dispatchThreadId.xy;
    uint2 frameDim = gPathTracer.params.frameDim;
    if (any(pixel >= frameDim)) return;

    gScheduler.run(pixel);
}
