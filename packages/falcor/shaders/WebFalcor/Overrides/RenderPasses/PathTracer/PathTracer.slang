/**
 * WebFalcor override of RenderPasses/PathTracer/PathTracer.slang.
 * Diff vs upstream: '= {}' zero-initializers replaced (newer Slang rejects
 * them for structs with explicit initializers): PathState/LightSample resets
 * use fresh locals, scalar '{}' become typed zeros. No behavioral change.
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
import Rendering.Lights.EnvMapSampler;
import Rendering.Lights.EmissiveLightSampler;
import Rendering.Lights.EmissiveLightSamplerHelpers;
import Rendering.Lights.LightHelpers;
import WebFalcor.Scene.BoundedRayOrigin;
import WebFalcor.Scene.ShadowTerminator;
import Rendering.Materials.IsotropicGGX;
import Rendering.Materials.InteriorListHelpers;
import Rendering.Volumes.HomogeneousVolumeSampler;
import Rendering.Utils.PixelStats;
import RenderPasses.Shared.Denoising.NRDConstants;
import RenderPasses.Shared.Denoising.NRDBuffers;
import RenderPasses.Shared.Denoising.NRDData;
import RenderPasses.Shared.Denoising.NRDHelpers;
import Utils.Color.ColorHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Debug.PixelDebug;
import WebFalcor.PathSampleGenerator;
import LoadShadingData;
import ColorType;
import NRDHelpers;
__exported import PathState;
__exported import Params;
import Rendering.RTXDI.RTXDI;

#ifndef PATH_SHADOW_TERMINATOR_GEOMETRY_OFFSET
#define PATH_SHADOW_TERMINATOR_GEOMETRY_OFFSET 0.1
#endif

#if USE_PATH_LIGHT_DISTRIBUTION
import WebFalcor.PathLightDistribution;
#endif
#if USE_HEIGHT_FOG
import PathTracedGridVolume;
#endif
#if RNG_MODE_WORLD_SPACE
#include "RenderPasses/RasterLighting/WorldRngSeed.slangh"
struct WorldRngData
{
    float3 origin;
    float pixelConeScale;
    float quantizeScale;
};
#endif
#if USE_SURFACE_WETNESS
import Rendering.Materials.StandardMaterialInstance;
#include "RenderPasses/Weather/SurfaceWetness.slangh"
#endif

/** WebFalcor: sample-clamp and Russian-roulette controls. A member of PathTracer and PathGenerator, not a global
    cbuffer: a global cbuffer is its own bind group, and TracePass with RTXDI needs the group (WebGPU allows 4). */
struct PathSamplingControlsData
{
    uint rrStartBounce;
    float rrMaxSurvival;
    float sampleClampDirect;
    float sampleClampIndirect;
};

#if PT_CAMERA_SHUTTER
struct CameraShutterData
{
    float2 interval; // Fractions of the previous-to-current frame span.
    float3 previousOffset;
    float4 previousRotation; // Rotate a current world ray into the previous pose.
    uint isMoving;
};

float4 interpolateShutterRotation(float4 previousRotation, float time)
{
    // Shortest-arc slerp from previous orientation to the current (identity).
    float4 previous = previousRotation.w < 0.f ? -previousRotation : previousRotation;
    const float4 current = float4(0.f, 0.f, 0.f, 1.f);
    if (previous.w > 0.9995f) return normalize(lerp(previous, current, time));
    const float angle = acos(previous.w);
    return (sin((1.f - time) * angle) * previous + sin(time * angle) * current) / sin(angle);
}

float3 rotateShutterVector(float4 rotation, float3 direction)
{
    const float3 crossTerm = 2.f * cross(rotation.xyz, direction);
    return direction + rotation.w * crossTerm + cross(rotation.xyz, crossTerm);
}
#endif

// Limits the mean absolute RGB contribution, preserving chromaticity.
float3 clampPathContribution(float3 contribution, float limit)
{
    if (!all(isfinite(contribution))) return float3(0.f);
    if (limit == 0.f) return contribution;
    const float peak = max(abs(contribution.x), max(abs(contribution.y), abs(contribution.z)));
    if (peak <= limit) return contribution;
    const float relativeMean = dot(abs(contribution) / peak, float3(1.f / 3.f));
    return contribution * min(1.f, (limit / peak) / relativeMean);
}

// The fourth byte of PathState.bounceCounters is available for null-transmission events.
static const BounceType kTransparentBounceType = (BounceType)3;

/** Interface for querying visibility in the scene.
    This is used in `handleHit`.
*/
interface IVisibilityQuery
{
    /** Trace a visibility ray against the scene.
        \param[in] ray Ray.
        \return Transmittance between the ray endpoints.
    */
    [mutating] float evalVisibilityTransmittance(const Ray ray, const uint2 endpoint);
};

/** Path tracer.

    This implements the high-level path tracing logic and is shared among
    different scheduling implementations.
*/
struct PathTracer
{
    PathTracerParams params;                        ///< Runtime parameters.
    PathSamplingControlsData samplingControls;      ///< WebFalcor: sample clamps and Russian roulette controls.
#if RNG_MODE_WORLD_SPACE
    WorldRngData worldRng;                          ///< WebFalcor (A404): world-space RNG rig midpoint & quantization.
#endif
#if USE_HEIGHT_FOG
    PathHeightFogData heightFog;                    ///< WebFalcor: analytical height-fog parameters (A355).
#endif
#if PT_CAMERA_SHUTTER
    CameraShutterData cameraShutter;
#endif

    // Samplers
    EnvMapSampler envMapSampler;                    ///< Environment map sampler. Only valid when kUseEnvLight == true.
    EmissiveLightSampler emissiveSampler;           ///< Emissive light sampler. Only valid when kUseEmissiveLights == true.

    // Inputs
#if !PT_CAMERA_SHUTTER
    Texture2D<PackedHitInfo> vbuffer;               ///< Fullscreen V-buffer for the primary hits.
    Texture2D<float3> viewDir;                      ///< Optional view direction. Only valid when kUseViewDir == true.
#endif
#if USE_SURFACE_WETNESS
    Texture2D<float4> wetnessMap;                   ///< Optional SurfaceWetness.wetnessMap (pre-lighting wetness/puddle/darkening/gloss).
    Texture2D<float4> wetNormal;                    ///< Optional SurfaceWetness.wetNormal (pre-lighting wet normal + puddleRoughness).
#endif
    Texture2D<uint> sampleCount;                    ///< Optional input sample count buffer. Only valid when kSamplesPerPixel == 0.
    Texture2D<uint> sampleOffset;                   ///< Output offset into per-sample buffers. Only valid when kSamplesPerPixel == 0.

    // Outputs
    RWStructuredBuffer<ColorType> sampleColor;      ///< Output per-sample color if kSamplesPerPixel != 1.
    RWStructuredBuffer<GuideData> sampleGuideData;  ///< Output per-sample guide data.
    NRDBuffers outputNRD;                           ///< Output NRD data.

    WTexture2D<float4> outputColor;                 ///< Output color buffer if kSamplesPerPixel == 1. WebFalcor: write-only (WGSL read_write is r32*-only).

    /*******************************************************************
                                Static members
    *******************************************************************/

    // Render settings that depend on the scene.
    // TODO: Move into scene defines.
    static const bool kUseEnvLight = USE_ENV_LIGHT;
    static const bool kUseEmissiveLights = USE_EMISSIVE_LIGHTS;
    static const bool kUseAnalyticLights = USE_ANALYTIC_LIGHTS;
    static const bool kUseCurves = USE_CURVES;
    static const bool kUseHairMaterial = USE_HAIR_MATERIAL;

    // Additional specialization.
    static const bool kOutputGuideData = OUTPUT_GUIDE_DATA;

    /** Types of samplable lights.
    */
    enum class LightType
    {
        EnvMap,
        Emissive,
        Analytic
    };

    /** Describes a light sample.
    */
    struct LightSample
    {
        float3  Li;         ///< Incident radiance at the shading point (unshadowed). This is already divided by the pdf.
        float   pdf;        ///< Pdf with respect to solid angle at the shading point.
        float3  origin;     ///< Ray origin for visibility evaluation (offseted to avoid self-intersection).
        float   distance;   ///< Ray distance for visibility evaluation (shortened to avoid self-intersection).
        float3  dir;        ///< Ray direction for visibility evaluation (normalized).
        uint    lightType;  ///< Light type this sample comes from (LightType casted to uint).

        bool shadowDisabled = false;
        bool isMisEligible = false;
        uint2 emissiveEndpoint = uint2(0xffffffffu); ///< Scene instance and local primitive, for emissive NEE only.

        Ray getVisibilityRay() { return Ray(origin, dir, 0.f, distance); }
    };

    /** Describes a path vertex.
    */
    struct PathVertex
    {
        uint index;         ///< Vertex index (0 = camera, 1 = primary hit, 2 = secondary hit, etc.).
        float3 pos;         ///< Vertex position.
        float3 faceNormal;  ///< Geometry normal at the vertex (zero if not on a surface).
        float3 positionError; ///< Conservative world-space hit error.
        bool frontFacing;   ///< True if path vertex is on the front-facing side (if on a surface).

        /** Initializes a path vertex.
            \param[in] index Vertex index.
            \param[in] pos Vertex position.
            \param[in] faceNormal Geometry normal.
            \param[in] frontFacing Front-facing flag.
        */
        __init(uint index, float3 pos, float3 faceNormal = float3(0.f), bool frontFacing = true, float3 positionError = float3(0.f))
        {
            this.index = index;
            this.pos = pos;
            this.faceNormal = faceNormal;
            this.frontFacing = frontFacing;
            this.positionError = positionError;
        }

        /** Get position with offset applied in direction of the geometry normal to avoid self-intersection
            for visibility rays.
            \param[in] rayDir Direction of the visibility ray (does not need to be normalized).
            \return Returns the offseted position.
        */
        float3 getRayOrigin(float3 rayDir)
        {
            return offsetBoundedRayOrigin(pos, faceNormal, rayDir, positionError);
        }

        /** Returns the oriented face normal.
            \return Face normal flipped to the same side as the view vector.
        */
        float3 getOrientedFaceNormal()
        {
            return frontFacing ? faceNormal : -faceNormal;
        }
    };

    /** Set guiding data when background is hit.
    */
    static void setBackgroundGuideData(inout GuideData guideData, const float3 dir, const float3 Le)
    {
        if (kOutputGuideData)
        {
            guideData.setGuideNormal(-dir);
            // Compress dynamic range similar to UE4.
            const float3 compressedColor = pow(Le / (Le + 1.f), 0.454545f);
            guideData.setAlbedo(compressedColor);
            guideData.setSpecularAlbedo(float3(0.f));
            guideData.setIndirectAlbedo(float3(0.f));
            guideData.setReflectionPos(float3(0.f));
        }
    }

    /** Set guiding data when primary surface is hit.
    */
    static void setPrimarySurfaceGuideData(inout GuideData guideData, const ShadingData sd, const BSDFProperties bsdfProperties)
    {
        if (kOutputGuideData)
        {
            guideData.setGuideNormal(bsdfProperties.guideNormal);
            // Use sum of reflection/transmission albedo as they are denoised together.
            guideData.setAlbedo(bsdfProperties.diffuseReflectionAlbedo + bsdfProperties.diffuseTransmissionAlbedo);
            guideData.setReflectionPos(sd.posW);

            const float NdotV = saturate(dot(bsdfProperties.guideNormal, sd.V));
            const float ggxAlpha = bsdfProperties.roughness * bsdfProperties.roughness;

            // We use an approximate shading model with a single specular lobe.
            // TODO: Generalize this to arbitrary materials.
            if (sd.mtl.getMaterialType() == MaterialType::Hair)
            {
                // Use a simple heuristic for hair material.
                const float3 preintegratedSpecular = approxSpecularIntegralGGX(float3(0.04f), ggxAlpha, NdotV);
                guideData.setSpecularAlbedo(preintegratedSpecular);
            }
            else
            {
                // Use pre-integrated FG term for specular
                const float3 preintegratedSpecular = approxSpecularIntegralGGX(bsdfProperties.specularReflectance, ggxAlpha, NdotV);
                guideData.setSpecularAlbedo(preintegratedSpecular);
            }
        }
    }

    /** Set guiding data when indirect surface is hit.
    */
    static void setIndirectSurfaceGuideData(inout GuideData guideData, const ShadingData sd, const BSDFProperties bsdfProperties)
    {
        if (any(bsdfProperties.emission > 0.f))
        {
            float3 indirectBaseColor = pow(bsdfProperties.emission / (bsdfProperties.emission + 1.0f), 0.454545f);
            guideData.setIndirectAlbedo(indirectBaseColor);
        }
        else
        {
            // Use sum of reflection/transmission albedo as they are denoised together.
            guideData.setIndirectAlbedo(bsdfProperties.diffuseReflectionAlbedo + bsdfProperties.diffuseTransmissionAlbedo);
        }
        guideData.setReflectionPos(sd.posW);
    }

    /*******************************************************************
                              Member functions
    *******************************************************************/

    /** Check if the path has finished all surface bounces and needs to be terminated.
        Note: This is expected to be called after generateScatterRay(), which increments the bounce counters.
        \param[in] path Path state.
        \return Returns true if path has processed all bounces.
    */
    bool hasFinishedSurfaceBounces(const PathState path)
    {
        return getPathBounceCount(path) > kMaxSurfaceBounces
            || path.getBounces(BounceType::Diffuse) > kMaxDiffuseBounces
            || path.getBounces(BounceType::Specular) > kMaxSpecularBounces
            || path.getBounces(BounceType::Transmission) > kMaxTransmissionBounces;
    }

    uint getPathBounceCount(const PathState path)
    {
        return path.getBounces(BounceType::Diffuse) + path.getBounces(BounceType::Specular)
            + path.getBounces(BounceType::Transmission);
    }

    /** Count only bounces whose outgoing ray was allowed to continue. */
    uint getTerminatedPathLength(const PathState path)
    {
        const uint diffuse = min(kMaxDiffuseBounces, path.getBounces(BounceType::Diffuse));
        const uint specular = min(kMaxSpecularBounces, path.getBounces(BounceType::Specular));
        const uint transmission = min(kMaxTransmissionBounces, path.getBounces(BounceType::Transmission));
        return min(kMaxSurfaceBounces, diffuse + specular + transmission);
    }

    /** Generate the path state for a primary hit in screen space.
        This is treated equivalent to subsequent path vertices to reduce code divergence.
        \param[in] pathID Path ID which encodes pixel and sample index.
        \param[out] path Path state for the primary hit.
    */
    void generatePath(const uint pathID, out PathState path)
    {
        PathState emptyPath; // WebFalcor: '= {}' rejected by newer Slang
        path = emptyPath;
        path.setActive();
        path.id = pathID;
        path.thp = float3(1.f);

        const uint2 pixel = path.getPixel();

        // Create primary ray.
#if !PT_CAMERA_SHUTTER
        Ray cameraRay = gScene.camera.computeRayPinhole(pixel, params.frameDim);
        if (kUseViewDir) cameraRay.dir = -viewDir[pixel];
        path.origin = cameraRay.origin;
        path.dir = cameraRay.dir;
#endif

#if !PT_CAMERA_SHUTTER
        // Load the primary hit info from the V-buffer.
        const HitInfo hit = unpackHitInfo(vbuffer[pixel]);

        // If invalid, the path is still active and treated as a miss.
        if (hit.isValid())
        {
            path.setHit(hit);
            path.setVertexIndex(1);
        }
#endif

        // Create sample generator.
        const uint maxSpp = kSamplesPerPixel > 0 ? kSamplesPerPixel : kMaxSamplesPerPixel;
        uint2 sgCoord = pixel;
#if RNG_MODE_WORLD_SPACE && !PT_CAMERA_SHUTTER
        if (hit.isValid() && hit.getType() == HitType::Triangle)
        {
            const TriangleHit th = hit.getTriangleHit();
            const float3 posW = gScene.getVertexData(th).posW;
            const uint ws = worldRngHashSeed(posW, th.instanceID.index, th.primitiveIndex,
                                             worldRng.origin, worldRng.pixelConeScale, worldRng.quantizeScale);
            sgCoord = uint2(ws & 0xffffu, ws >> 16u);
        }
#endif
        path.sg = makePathSampleGenerator(sgCoord, params.seed, path.getSampleIdx(), maxSpp, kSamplesPerPixel == 0);
    }

#if PT_CAMERA_SHUTTER
    /** Draw one shutter time for the complete path, before its first visibility query. */
    Ray sampleShutterRay(inout PathState path, uint pixelSpp, out float rayTime)
    {
        const uint2 pixel = path.getPixel();
        float time = 1.f;
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
        const bool sampleTime = true;
#else
        const bool sampleTime = cameraShutter.isMoving != 0u;
#endif
        if (sampleTime)
        {
            const float uTime = (float(path.getSampleIdx()) + sampleNext1D(path.sg)) / float(pixelSpp);
            time = lerp(cameraShutter.interval.x, cameraShutter.interval.y, uTime);
        }
        rayTime = time;

        Ray ray = gScene.camera.computeRayPinhole(pixel, params.frameDim);
        if (!gScene.camera.isOrthographic() && gScene.camera.data.apertureRadius > 0.f)
        {
            ray = gScene.camera.computeRayThinlens(pixel, params.frameDim, sampleNext2D(path.sg));
        }

        if (cameraShutter.isMoving != 0u)
        {
            const float4 rotation = interpolateShutterRotation(cameraShutter.previousRotation, time);
            const float3 cameraPosition = gScene.camera.getPosition();
            const float3 lensOffset = ray.origin - cameraPosition;
            ray.origin = cameraPosition + (1.f - time) * cameraShutter.previousOffset + rotateShutterVector(rotation, lensOffset);
            ray.dir = rotateShutterVector(rotation, ray.dir);
        }

        return ray;
    }
#endif

    /** Set up path for logging and debugging.
        \param[in] path Path state.
    */
    void setupPathLogging(const PathState path)
    {
        printSetPixel(path.getPixel());
        logSetPixel(path.getPixel());
    }

    /** Compute a set of coherence hints for a given path state.
        These hints predict the code path taken in the next call to handleHit() with the given path state.
        They are used by reordering schedulers to extract coherence.
        \param[in] path Path state.
        \param[in] isDeltaSpecular Hit material is pure delta specular.
        \param[in] isEmissive Hit material is emissive.
        \return Returns a bit mask of coherence hints. MSB is highest priority hint. Currently 4 bits are used.
    */
    uint getCoherenceHints(const PathState path, const bool isDeltaSpecular, const bool isEmissive)
    {
        bool terminatedByRussianRoulette = false; ///< handleHit() will be terminated early due to russian roulette.
        bool terminated = false;               ///< handleHit() will be terminated early.
        bool samplesLight = false;             ///< handleHit() will sample a light.
        bool computesEmissive = false;         ///< handleHit() will compute emission.

        // Determines if handleHit() will return early due to russian roulette.
        if (usesRouletteAtVertex(path))
        {
            // This is under the assumption that the first random number drawn from the sample generator is used for russian roulette.
            // Keep in sync with handleHit().
            PathState tmpPath = path;
            terminatedByRussianRoulette = terminatePathByRussianRoulette(tmpPath, sampleNext1D(tmpPath.sg));
        }

        // Determines if handleHit() will return early.
        terminated = hasFinishedSurfaceBounces(path);
        if (kDisableCaustics && path.getBounces(BounceType::Diffuse) > 0 && isDeltaSpecular)
            terminated = true;

        // Determines if handleHit() will sample a light.
        samplesLight = true;
        if (isDeltaSpecular)
            samplesLight = false;
        if (!kUseLightsInDielectricVolumes && path.isInsideDielectricVolume())
            samplesLight = false;

        // Determines if handleHit() will compute emission.
        computesEmissive = isEmissive && path.isLightSamplable();
        if (kUseRTXDI && path.getVertexIndex() == 2 && !isDeltaSpecular && any(path.normal != 0.f))
            computesEmissive = false;

        // MSB = highest priority hint.
        return
            select(computesEmissive, 0x1, 0x0) |
            select(samplesLight, 0x2, 0x0) |
            select(terminated, 0x4, 0x0) |
            select(terminatedByRussianRoulette, 0x8, 0x0);
    }

    /** Update the path throughouput.
        \param[in,out] path Path state.
        \param[in] weight Vertex throughput.
    */
    void updatePathThroughput(inout PathState path, const float3 weight)
    {
        path.thp *= weight;
    }

    /** Add radiance to the path contribution.
        \param[in,out] path Path state.
        \param[in] radiance Vertex radiance.
    */
    float3 addToPathContribution(inout PathState path, const float3 radiance, const bool direct)
    {
        const float3 contribution = clampPathContribution(path.thp * radiance, direct ? samplingControls.sampleClampDirect : samplingControls.sampleClampIndirect);
        path.L += contribution;
        return contribution;
    }

    /** Generates a new scatter ray using BSDF importance sampling.
        \param[in] sd Shading data.
        \param[in] mi Material instance at the shading point.
        \param[in,out] path The path state.
        \return True if a ray was generated, false otherwise.
    */
    bool generateScatterRay(const ShadingData sd, const IMaterialInstance mi, inout PathState path)
    {
        BSDFSample result;
        bool valid = mi.sample(sd, path.sg, result, kUseBSDFSampling);
        if (valid) valid = generateScatterRay(result, sd, mi, path);

        // Ignore valid on purpose for now.
        if (kOutputNRDData)
        {
            const uint lobeTypes = mi.getLobeTypes(sd);
            const bool hasDeltaTransmissionLobe = (lobeTypes & (uint)LobeType::DeltaTransmission) != 0;
            const bool hasNonDeltaLobes = (lobeTypes & (uint)LobeType::NonDelta) != 0;

            if (path.getVertexIndex() == 1)
            {
                path.setDiffusePrimaryHit(result.isLobe(LobeType::Diffuse));
                path.setSpecularPrimaryHit(result.isLobe(LobeType::Specular));

                if (kOutputNRDAdditionalData)
                {
                    // Mark path as delta-only if it followed delta lobe on the primary hit, even though there might have been non-delta lobes.
                    path.setDeltaOnlyPath(result.isLobe(LobeType::DeltaReflection) || result.isLobe(LobeType::DeltaTransmission));

                    path.setDeltaReflectionPrimaryHit(result.isLobe(LobeType::DeltaReflection));
                    path.setDeltaTransmissionPath(result.isLobe(LobeType::DeltaTransmission));
                }
            }

            if (path.getVertexIndex() > 1)
            {
                if (hasNonDeltaLobes) path.setDeltaOnlyPath(false);

                if (kOutputNRDAdditionalData && path.isDeltaTransmissionPath() && path.isDeltaOnlyPath() && hasDeltaTransmissionLobe)
                {
                    if (result.isLobe(LobeType::DeltaReflection) && !isDeltaReflectionAllowedAlongDeltaTransmissionPath(sd))
                    {
                        path.setDeltaTransmissionPath(false);
                    }
                }
            }
        }

        return valid;
    }

    /** Generates a new scatter ray given a valid BSDF sample.
        \param[in] bs BSDF sample (assumed to be valid).
        \param[in] sd Shading data.
        \param[in] mi Material instance at the shading point.
        \param[in,out] path The path state.
        \return True if a ray was generated, false otherwise.
    */
    bool generateScatterRay(const BSDFSample bs, const ShadingData sd, const IMaterialInstance mi, inout PathState path)
    {
        const bool isTriangleHit = path.hit.getType() == HitType::Triangle;
        const bool isCurveHit = kUseCurves && (path.hit.getType() == HitType::Curve);
        const bool isHairMaterial = kUseHairMaterial && (sd.mtl.getMaterialType() == MaterialType::Hair);
        // TODO: Decouple geometry from the material.
        const bool isCurvePolyTubeHit = isTriangleHit && isHairMaterial;

        path.dir = bs.wo;
        updatePathThroughput(path, bs.weight);
        path.pdf = bs.pdf;

        path.clearEventFlags();

        // Handle reflection events.
        if (bs.isLobe(LobeType::Reflection))
        {
            // We classify specular events as diffuse if the roughness is above some threshold.
            float roughness = mi.getProperties(sd).roughness;
            bool isDiffuse = bs.isLobe(LobeType::DiffuseReflection) || roughness > params.specularRoughnessThreshold;

            if (isDiffuse)
            {
                path.incrementBounces(BounceType::Diffuse);
            }
            else
            {
                path.incrementBounces(BounceType::Specular);
                path.setSpecular();
            }
        }

        // Handle delta events.
        if (bs.isLobe(LobeType::Delta))
        {
            path.setDelta();
        }

        // Handle transmission events.
        if (bs.isLobe(LobeType::Transmission))
        {
            path.incrementBounces(BounceType::Transmission);
            path.setTransmission();

            if (isCurveHit)
            {
                // No need to offset the origin in this case.
            }
            else if (isCurvePolyTubeHit)
            {
                // For curves tessellated into poly-tubes, we make sure that the origin is on the same side as a scatter ray direction
                // so there is no self-intersection.
                path.origin = sd.posW - sd.frame.N * sd.curveRadius * 2.1f;
            }
            else
            {
                // Compute ray origin for next ray segment.
                path.origin = offsetBoundedScatterOrigin(sd, false, trianglePositionError(path.hit));

                // Update interior list and inside volume flag.
                if (!sd.mtl.isThinSurface())
                {
                    uint nestedPriority = sd.mtl.getNestedPriority();
                    path.interiorList.handleIntersection(sd.materialID, nestedPriority, sd.frontFacing);
                    path.setInsideDielectricVolume(!path.interiorList.isEmpty());
                }
            }
        }

        // Save the normal used for NEE. This is needed for MIS.
        path.normal = sd.getOrientedFaceNormal();

        // Mark the path as valid only if it has a non-zero throughput.
        bool valid = any(path.thp > 0.f);

        return valid;
    }

    /** Evaluates the currently configured heuristic for multiple importance sampling (MIS).
        \param[in] n0 Number of samples taken from the first sampling strategy.
        \param[in] p0 Pdf for the first sampling strategy.
        \param[in] n1 Number of samples taken from the second sampling strategy.
        \param[in] p1 Pdf for the second sampling strategy.
        \return Weight for the contribution from the first strategy (p0).
    */
    float evalMIS(float n0, float p0, float n1, float p1)
    {
        switch (MISHeuristic(kMISHeuristic))
        {
        case MISHeuristic::Balance:
        {
            // Balance heuristic
            float q0 = n0 * p0;
            float q1 = n1 * p1;
            return q0 / (q0 + q1);
        }
        case MISHeuristic::PowerTwo:
        {
            // Power two heuristic
            float q0 = (n0 * p0) * (n0 * p0);
            float q1 = (n1 * p1) * (n1 * p1);
            return q0 / (q0 + q1);
        }
        case MISHeuristic::PowerExp:
        {
            // Power exp heuristic
            float q0 = pow(n0 * p0, kMISPowerExponent);
            float q1 = pow(n1 * p1, kMISPowerExponent);
            return q0 / (q0 + q1);
        }
        default:
            return 0.f;
        }
    }

    /** Generates a light sample on the environment map.
        \param[in] vertex Path vertex.
        \param[in,out] sg Sample generator.
        \param[out] ls Struct describing valid samples.
        \return True if the sample is valid and has nonzero contribution, false otherwise.
    */
    bool generateEnvMapSample(const PathVertex vertex, inout SampleGenerator sg, out LightSample ls)
    {
        LightSample _emptyLs; ls = _emptyLs; // Default initialization to avoid divergence at returns.

        if (!kUseEnvLight) return false;

        // Sample environment map.
        EnvMapSample lightSample;
        if (!envMapSampler.sample(sampleNext2D(sg), lightSample)) return false;

        // Setup returned sample.
        ls.Li = lightSample.pdf > 0.f ? lightSample.Le / lightSample.pdf : float3(0);
        ls.pdf = lightSample.pdf;
        ls.origin = vertex.getRayOrigin(lightSample.dir);
        ls.distance = kRayTMax;
        ls.dir = lightSample.dir;

        return any(ls.Li > 0.f);
    }

    /** Generates a light sample on the emissive geometry.
        \param[in] vertex Path vertex.
        \param[in] upperHemisphere True if only upper hemisphere should be considered.
        \param[in,out] sg Sample generator.
        \param[out] ls Struct describing valid samples.
        \return True if the sample is valid and has nonzero contribution, false otherwise.
    */
    bool generateEmissiveSample(const PathVertex vertex, const bool upperHemisphere, inout SampleGenerator sg, out LightSample ls, const float rayTime)
    {
        LightSample _emptyLs; ls = _emptyLs; // Default initialization to avoid divergence at returns.
        if (!kUseEmissiveLights) return false;

        TriangleLightSample tls;
        if (!emissiveSampler.sampleLight(vertex.pos, vertex.getOrientedFaceNormal(), upperHemisphere, sg, tls)) return false;

#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
        if (!retargetEmissiveSampleAtTime(vertex.pos, rayTime, tls)) return false;
        ls.Li = tls.pdf > 0.f ? tls.Le / tls.pdf : float3(0);
        ls.pdf = tls.pdf;
        const float3 lightPos = getOffsetEmissiveSamplePositionAtTime(tls, vertex.pos, rayTime, ls.emissiveEndpoint);
#else
        // Setup returned sample.
        ls.Li = tls.pdf > 0.f ? tls.Le / tls.pdf : float3(0);
        ls.pdf = tls.pdf;
        // Offset shading and light position to avoid self-intersection.
        const float3 lightPos = getOffsetEmissiveSamplePosition(tls, vertex.pos, ls.emissiveEndpoint);
#endif
        ls.origin = vertex.getRayOrigin(lightPos - vertex.pos);
        float3 toLight = lightPos - ls.origin;
        ls.distance = length(toLight);
        ls.dir = normalize(toLight);

        return any(ls.Li > 0.f);
    }

    /** Generates a light sample on the analytic lights.
        \param[in] vertex Path vertex.
        \param[in,out] sg Sample generator.
        \param[out] ls Struct describing valid samples.
        \return True if the sample is valid and has nonzero contribution, false otherwise.
    */
    bool generateAnalyticLightSample(const PathVertex vertex, bool upper, bool lower, inout SampleGenerator sg, out LightSample ls)
    {
        LightSample _emptyLs; ls = _emptyLs; // Default initialization to avoid divergence at returns.

        uint lightCount = gScene.getLightCount();
        if (!kUseAnalyticLights || lightCount == 0) return false;

        const float u = sampleNext1D(sg);
#if USE_PATH_LIGHT_DISTRIBUTION
        uint lightIndex;
        float selectionPdf;
        const PathLightReceiver receiver = PathLightReceiver(vertex.pos, vertex.getOrientedFaceNormal(), upper, lower);
        if (!samplePathAnalyticLight(receiver, u, lightIndex, selectionPdf) || lightIndex >= lightCount) return false;
#else
        const uint lightIndex = min(uint(u * lightCount), lightCount - 1);
#endif

        // Sample local light source.
        // PathTracer uses the exact ellipsoid Jacobian for Sphere lights, keeping shared sampleSphereAreaLight unchanged for other passes.
        AnalyticLightSample lightSample;
        const LightData light = gScene.getLight(lightIndex);
        if (!sampleLightForPathTracer(vertex.pos, light, sg, lightSample)) return false;
        ls.shadowDisabled = light.shadowDisabled != 0u;
        // A302 step 2: finite analytic area lights (Rect, Disc, Sphere) with shadows enabled participate in NEE/BSDF MIS.
        ls.isMisEligible = isAnalyticAreaLight(light) && !ls.shadowDisabled;

        // Setup returned sample.
#if USE_PATH_LIGHT_DISTRIBUTION
        ls.pdf = lightSample.pdf * selectionPdf;
        ls.Li = lightSample.Li / selectionPdf;
#else
        ls.pdf = lightSample.pdf / lightCount;
        ls.Li = lightSample.Li * lightCount;
#endif
        const Ray shadowRay = boundedAnalyticShadowRay(vertex.pos, vertex.faceNormal, lightSample.dir,
                                                      lightSample.distance, vertex.positionError);
        ls.origin = shadowRay.origin;
        ls.distance = shadowRay.tMax;
        ls.dir = shadowRay.dir;

        return any(ls.Li > 0.f);
    }

    /** Return the probabilities for selecting different light types.
        \param[out] p Probabilities.
    */
    void getLightTypeSelectionProbabilities(out float p[3])
    {
#if USE_PATH_LIGHT_DISTRIBUTION
        const float3 category = pathLightCategoryProbabilities();
        p[0] = kUseEnvLight ? category.x : 0.f;
        p[1] = kUseEmissiveLights ? category.y : 0.f;
        p[2] = kUseAnalyticLights ? category.z : 0.f;
#else
        p[0] = kUseEnvLight ? 1.f : 0.f;
        p[1] = kUseEmissiveLights ? 1.f : 0.f;
        p[2] = kUseAnalyticLights ? 1.f : 0.f;
#endif

        // Normalize probabilities. Early out if zero.
        float sum = p[0] + p[1] + p[2];
        if (sum == 0.f) return;

        float invSum = 1.f / sum;
        p[0] *= invSum;
        p[1] *= invSum;
        p[2] *= invSum;
    }

    float getEnvMapSelectionProbability()   { float p[3]; getLightTypeSelectionProbabilities(p); return p[0]; }
    float getEmissiveSelectionProbability() { float p[3]; getLightTypeSelectionProbabilities(p); return p[1]; }
    float getAnalyicSelectionProbability()  { float p[3]; getLightTypeSelectionProbabilities(p); return p[2]; }

    /** Select a light type for sampling.
        \param[out] lightType Selected light type.
        \param[out] pdf Probability for selected type.
        \param[in,out] sg Sample generator.
        \return Return true if selection is valid.
    */
    bool selectLightType(out uint lightType, out float pdf, inout SampleGenerator sg)
    {
        float p[3];
        getLightTypeSelectionProbabilities(p);

        float u = sampleNext1D(sg);

        [unroll]
        for (lightType = 0; lightType < 3; ++lightType)
        {
            if (u < p[lightType])
            {
                pdf = p[lightType];
                return true;
            }
            u -= p[lightType];
        }

        lightType = 0;
        pdf = 0.f;

        return false;
    }

    /** Samples a light source in the scene.
        This function first stochastically selects a type of light source to sample,
        and then calls that the sampling function for the chosen light type.
        \param[in] vertex Path vertex.
        \param[in] sampleUpperHemisphere True if the upper hemisphere should be sampled.
        \param[in] sampleLowerHemisphere True if the lower hemisphere should be sampled.
        \param[in,out] sg Sample generator.
        \param[out] ls Struct describing valid samples.
        \return True if the sample is valid and has nonzero contribution, false otherwise.
    */
    bool generateLightSample(const PathVertex vertex, const bool sampleUpperHemisphere, const bool sampleLowerHemisphere, inout SampleGenerator sg, out LightSample ls, const float rayTime)
    {
        LightSample _emptyLs; ls = _emptyLs;

        uint lightType;
        float selectionPdf;
        if (!selectLightType(lightType, selectionPdf, sg)) return false;

        bool valid = false;
        if (kUseEnvLight && lightType == (uint)LightType::EnvMap) valid = generateEnvMapSample(vertex, sg, ls);
        if (kUseEmissiveLights && lightType == (uint)LightType::Emissive)
        {
            // Emissive light samplers have an option to exclusively sample the upper hemisphere.
            bool upperHemisphere = sampleUpperHemisphere && !sampleLowerHemisphere;
            valid = generateEmissiveSample(vertex, upperHemisphere, sg, ls, rayTime);
        }
        if (kUseAnalyticLights && lightType == (uint)LightType::Analytic)
        {
            valid = generateAnalyticLightSample(vertex, sampleUpperHemisphere, sampleLowerHemisphere, sg, ls);
        }
        if (!valid) return false;

        // Reject samples in non-requested hemispheres.
        float NdotL = dot(vertex.getOrientedFaceNormal(), ls.dir);
        if ((!sampleUpperHemisphere && NdotL >= -kMinCosTheta) || (!sampleLowerHemisphere && NdotL <= kMinCosTheta))
            return false;

        // Account for light type selection.
        ls.lightType = lightType;
        ls.pdf *= selectionPdf;
        ls.Li /= selectionPdf;

        return true;
    }

    /** Handle hits on dielectrics.
        \return True if this is an valid intersection, false if it is rejected.
    */
    bool handleNestedDielectrics(inout ShadingData sd, inout PathState path)
    {
        // Check for false intersections.
        uint nestedPriority = sd.mtl.getNestedPriority();
        if (!path.interiorList.isTrueIntersection(nestedPriority))
        {
            // If it is a false intersection, we reject the hit and continue the path
            // on the other side of the interface.
            // If the offset position is not quite large enough, due to self-intersections
            // it is possible we repeatedly hit the same surface and try to reject it.
            // This has happened in a few occasions with large transmissive triangles.
            // As a workaround, count number of rejected hits and terminate the path if too many.
            if (path.rejectedHits < kMaxRejectedHits)
            {
                path.rejectedHits++;
                path.interiorList.handleIntersection(sd.materialID, nestedPriority, sd.frontFacing);
                path.origin = offsetBoundedScatterOrigin(sd, false, trianglePositionError(path.hit));
                path.decrementVertexIndex();
            }
            else
            {
                path.terminate();
            }
            return false;
        }

        // Compute index of refraction for medium on the outside.
        sd.IoR = computeOutsideIoR(path.interiorList, sd.materialID, sd.frontFacing);

        return true;
    }

#ifndef ROULETTE_MODE
#define ROULETTE_MODE 0
#endif

    bool usesRouletteAtVertex(const PathState path)
    {
        // Vertex 1 is the first scattering event after the camera.
        return kUseRussianRoulette && (ROULETTE_MODE == 1 || path.getVertexIndex() >= samplingControls.rrStartBounce);
    }

    /** Apply russian roulette to terminate paths early.
        \param[in,out] path Path.
        \param[in] u Uniform random number in [0,1).
        \return Returns true if path was terminated.
    */
    bool terminatePathByRussianRoulette(inout PathState path, float u)
    {
#if ROULETTE_MODE == 1
        // Falcor native rule: survive with probability min(1, luminance(thp)).
        const float rrVal = luminance(path.thp);
        const float prob = max(0.f, 1.f - rrVal);
        if (u < prob)
        {
            path.terminate();
            return true;
        }
        path.thp /= 1.f - prob;
        return false;
#endif
        const float3 magnitude = abs(path.thp);
        // Refractive transport changes radiance by a squared index ratio. The
        // factors telescope along the nested medium stack, so use the current
        // index only for the survival decision and leave the estimator untouched.
        const float mediumIoR = path.interiorList.isEmpty() ? 1.f : gScene.materials.evalIoR(path.interiorList.getTopMaterialID());
        const float continuation = min(samplingControls.rrMaxSurvival, mediumIoR * sqrt(max(magnitude.x, max(magnitude.y, magnitude.z))));
        if (!(u < continuation))
        {
            path.terminate();
            return true;
        }
        path.thp /= continuation;
        return false;
    }

    /** Helper to create a texture sampler instance.
        The method for computing texture level-of-detail depends on the configuration.
        \param[in] path Path state.
        \param[in] isPrimaryTriangleHit True if primary hit on a triangle.
        \return Texture sampler instance.
    */
    ITextureSampler createTextureSampler(const PathState path, bool isPrimaryHit)
    {
        // WebFalcor diff vs upstream: returning ExplicitGradient OR ExplicitLod
        // selected by a RUNTIME condition crashes the Slang 2026.12.2 WGSL
        // backend (E99997 'Unhandled info type in analyzeExtractExistentialType'
        // — a dynamic existential). Under RayDiffs the single concrete gradient
        // sampler covers both cases: zero gradients sample LOD 0, which equals
        // upstream's ExplicitLod(lodBias) at the web's fixed lodBias = 0.
        if (kPrimaryLodMode == TexLODMode::RayDiffs)
        {
            const bool isTriangleHit = (path.hit.getType() == HitType::Triangle);
            float2 ddx = float2(0.f);
            float2 ddy = float2(0.f);
            if (isPrimaryHit && isTriangleHit)
            {
                // Filtered lookups at primary hit on triangle.
                computeDerivativesAtPrimaryTriangleHit(path.hit.getTriangleHit(), path.getPixel(), params.frameDim, ddx, ddy);
            }
            return ExplicitGradientTextureSampler(ddx, ddy);
        }
        else
        {
            float lod = isPrimaryHit ? 0.f : params.lodBias;
            return ExplicitLodTextureSampler(lod);
        }
    }

    /** Accumulates emission from finite analytic area lights (Rect, Disc, Sphere) intersected along a
        post-scatter ray segment (tMin, tMax), weighted by MIS against the exact same selection + solid-angle
        density used by generateAnalyticLightSample (A302 / A219 part 2 step 2).
    */
    void accumulateAnalyticAreaLights(
        inout PathState path,
        const float3 receiverPos,
        const float3 rayOrigin,
        const float3 rayDir,
        const float tMin,
        const float tMax)
    {
        if (!kUseAnalyticLights) return;
        const uint lightCount = gScene.getLightCount();
        if (lightCount == 0) return;

        // Volume vertices (path.normal == 0) and RTXDI-owned primary hits remain NEE-only to avoid double counting.
        if (all(path.normal == 0.f)) return;
        if (kUseRTXDI && path.getVertexIndex() == 2 && !path.isTransmission() && !path.isDelta()) return;

        const bool isLightSamplable = path.isLightSamplable();
        const float NdotL = dot(path.normal, rayDir);
        const bool inSampledHemisphere =
            (path.isLightSampledUpper() && NdotL > kMinCosTheta) ||
            (path.isLightSampledLower() && NdotL < -kMinCosTheta);
        const bool neeHadSupport = kUseNEE && path.isLightSampled() && isLightSamplable && inSampledHemisphere;

        // Without MIS, NEE-eligible non-delta arrivals are counted by NEE only.
        if (neeHadSupport && !kUseMIS) return;

        const float categoryPdf = getAnalyicSelectionProbability();
        for (uint i = 0; i < lightCount; ++i)
        {
            const LightData light = gScene.getLight(i);
            if (!isAnalyticAreaLight(light) || light.shadowDisabled != 0u) continue;
            if (!any(light.intensity > 0.f)) continue;

            float hitDist;
            float dirPdf;
            if (!intersectAnalyticAreaLight(receiverPos, rayOrigin, rayDir, tMin, tMax, light, hitDist, dirPdf)) continue;

            float3 emission = light.intensity * sphereSpotFalloff(light, receiverPos);
            if (!path.interiorList.isEmpty())
            {
                const uint materialID = path.interiorList.getTopMaterialID();
                let material = gScene.materials.getMaterial(materialID);
                let vp = material.getHomogeneousVolumeProperties(gScene.materials, materialID);
                emission *= HomogeneousVolumeSampler::evalTransmittance(vp, hitDist);
            }

            float misWeight = 1.f;
            if (neeHadSupport && kUseMIS)
            {
#if USE_PATH_LIGHT_DISTRIBUTION
                const PathLightReceiver receiver = PathLightReceiver(receiverPos, path.normal, path.isLightSampledUpper(), path.isLightSampledLower());
                const float selectionPdf = pathAnalyticLightPMF(receiver, i);
#else
                const float selectionPdf = 1.f / float(lightCount);
#endif
                const float lightPdf = categoryPdf * selectionPdf * dirPdf;
                if (lightPdf > 0.f) misWeight = evalMIS(1, path.pdf, 1, lightPdf);
            }

            addToPathContribution(path, misWeight * emission, path.getVertexIndex() <= 2);
        }
    }

    /** Handle the case when a scatter ray hits a surface.
        After handling the hit, a new scatter ray is generated or the path is terminated.
        \param[in,out] path The path state.
        \param[in,out] vq Visibility query.
        \param[in,out] lightSamplePos Preserved un-offset receiver position (sd.posW) for reverse area-light MIS.
    */
    void handleHit<VisibilityQuery : IVisibilityQuery>(inout PathState path, inout VisibilityQuery vq, inout float3 lightSamplePos, const float rayTime)
    {
        // Upon hit:
        // - Load vertex/material data
        // - Compute MIS weight if path.getVertexIndex() > 1 and emissive hit
        // - Add emitted radiance
        // - Sample light(s) using shadow rays
        // - Sample scatter ray or terminate

        const bool isPrimaryHit = path.getVertexIndex() == 1;
        const HitType hitType = path.hit.getType();
        const bool isTriangleHit = hitType == HitType::Triangle;
        const bool isCurveHit = kUseCurves && (hitType == HitType::Curve);

        // Load shading data. This is a long latency operation.
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
        ShadingData sd;
        if (isTriangleHit)
        {
            const TriangleHit triHit = path.hit.getTriangleHit();
            StaticVertexData verts[3];
            const VertexData v = gScene.getMotionVertexData(triHit, rayTime, verts);
            const uint materialID = gScene.getMaterialID(triHit.instanceID);
            sd = gScene.materials.prepareShadingData(v, materialID, -path.dir);
        }
        else
        {
            sd = loadShadingData(path.hit, path.origin, path.dir);
        }
#else
        ShadingData sd = loadShadingData(path.hit, path.origin, path.dir);
#endif

        const bool isHairMaterial = kUseHairMaterial && (sd.mtl.getMaterialType() == MaterialType::Hair);
        // TODO: Decouple geometry from the material.
        const bool isCurvePolyTubeHit = isTriangleHit && isHairMaterial;

        // Account for volume absorption.
        if (!path.interiorList.isEmpty())
        {
            const uint materialID = path.interiorList.getTopMaterialID();
            let material = gScene.materials.getMaterial(materialID);
            let vp = material.getHomogeneousVolumeProperties(gScene.materials, materialID);
            updatePathThroughput(path, HomogeneousVolumeSampler::evalTransmittance(vp, length(sd.posW - path.origin)));
        }

        // Reject false hits in nested dielectrics.
        if (!handleNestedDielectrics(sd, path)) return;

        logPathVertex();

        // Create texture sampler.
        let lod = createTextureSampler(path, isPrimaryHit);

        // Create BSDF instance and query its properties.
        let hints = getMaterialInstanceHints(path.hit, isPrimaryHit);
        IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
#if USE_SURFACE_WETNESS
        if (isPrimaryHit)
        {
            const uint2 pixel = path.getPixel();
            const WetnessSample wet = decodeSurfaceWetness(wetnessMap[pixel], wetNormal[pixel]);
            StandardMaterialInstance smi;
            if (wet.isActive() && gScene.materials.getStandardMaterialInstance(sd, lod, hints, smi))
            {
                float lobeMetallic = 0.f;
                float3 lobeBase = float3(0.f), lobeDielectricF0 = smi.energy.specularDielectricF0;
                if (!gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0))
                {
                    lobeMetallic = smi.energy.specularMetallic;
                    lobeBase = smi.data.specular;
                }
                const float wetRough = applyWetnessRoughness(smi.data.roughness, wet);
                const float3 wetF0 = applyWetnessF0(lobeDielectricF0, wet);
                const float3 wetN = applyWetnessNormal(smi.sf.N, wet);
                smi.data.diffuse *= wet.diffuseScale;
                smi.data.roughness = wetRough;
                smi.data.specular = lerp(wetF0, lobeBase, lobeMetallic);
                smi.energy.specularDielectricF0 = wetF0;
                smi.sf = rebuildWetShadingFrame(smi.sf, wetN);
                const float3 wetSpecN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, smi.sf.N);
                const PrincipledEnergy wetSpecE = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, wetF0, wetRough, dot(wetSpecN, sd.V));
                const PrincipledEnergy wetDiffE = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, wetF0, wetRough, dot(smi.sf.N, sd.V));
                smi.energy.specularMultiscatter = wetSpecE.multiscatter;
                smi.energy.specularAlbedo = wetSpecE.specularAlbedo;
                smi.energy.diffuseLayerWeight = wetDiffE.diffuseWeight;
                mi = smi;
            }
        }
#endif
        BSDFProperties bsdfProperties = mi.getProperties(sd);

        // Disable specular lobes if caustics are disabled and path already contains a diffuse vertex.
        bool isSpecular = bsdfProperties.roughness <= params.specularRoughnessThreshold;
        if (kDisableCaustics && path.getBounces(BounceType::Diffuse) > 0 && isSpecular)
        {
            sd.mtl.setActiveLobes((uint)LobeType::Diffuse);
        }

        // Optionally disable emission inside volumes.
        if (!kUseLightsInDielectricVolumes && path.isInsideDielectricVolume())
        {
            bsdfProperties.emission = float3(0.f);
        }

        // Check if the scatter event is samplable by the light sampling technique.
        const bool isLightSamplable = path.isLightSamplable();

        // Add emitted radiance.
        // The primary hit is always included, secondary hits only if emissive lights are enabled and the full light contribution hasn't been sampled elsewhere.
        bool computeEmissive = isPrimaryHit || kUseEmissiveLights && (!kUseNEE || kUseMIS || !path.isLightSampled() || !isLightSamplable);

        // With RTXDI enabled, we sample the full direct illumination contribution on the primary hit.
        // Skip any additional contribution on the secondary hit unless it comes from a scatter event
        // that RTXDI cannot handle, such as transmission, delta, or volume scattering events (path.normal == 0).
        if (kUseRTXDI && path.getVertexIndex() == 2 && !path.isTransmission() && !path.isDelta() && any(path.normal != 0.f)) computeEmissive = false;

        float3 attenuatedEmission = 0.f;

        if (computeEmissive && any(bsdfProperties.emission > 0.f))
        {
            float misWeight = 1.f;
            if (kUseEmissiveLights && kUseNEE && kUseMIS && isTriangleHit && !isPrimaryHit && path.isLightSampled() && isLightSamplable)
            {
                // If NEE and MIS are enabled, and we've already sampled emissive lights,
                // then we need to evaluate the MIS weight here to account for the remaining contribution.
                // Note that MIS is only applied for hits on emissive triangles (other emissive geometry is not supported).

                // Prepare hit point struct with data needed for emissive light PDF evaluation.
                TriangleLightHit hit;
                TriangleHit triangleHit = path.hit.getTriangleHit();
                hit.triangleIndex = gScene.lightCollection.getTriangleIndex(triangleHit.instanceID, triangleHit.primitiveIndex);
                hit.posW = sd.posW;
                hit.normalW = sd.getOrientedFaceNormal();

                // Evaluate PDF at the hit, had it been generated with light sampling.
                // Emissive light samplers have an option to exclusively sample the upper hemisphere.
                bool upperHemisphere = path.isLightSampledUpper() && !path.isLightSampledLower();
                float lightPdf = getEmissiveSelectionProbability() * emissiveSampler.evalPdf(path.origin, path.normal, upperHemisphere, hit);
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
                {
                    const EmissiveTriangle triStatic = gScene.lightCollection.getTriangle(hit.triangleIndex);
                    const EmissiveTriangle triMotion = gScene.getEmissiveTriangleAtTime(hit.triangleIndex, rayTime);
                    if (triMotion.area > 1e-12f) lightPdf *= (triStatic.area / triMotion.area);
                }
#endif

                // Compute MIS weight by combining this with BSDF sampling.
                // Note we can assume path.pdf > 0.f since we shouldn't have got here otherwise.
                misWeight = evalMIS(1, path.pdf, 1, lightPdf);
            }

            // Accumulate emitted radiance weighted by path throughput and MIS weight.
            attenuatedEmission = addToPathContribution(path, misWeight * bsdfProperties.emission, path.getVertexIndex() <= 2);
        }

        // Terminate after scatter ray on last vertex has been processed.
        if (hasFinishedSurfaceBounces(path))
        {
            path.terminate();
            return;
        }

        // Preserve exact un-offset shading position (= vertex.pos) for reverse area-light MIS on the next segment.
        lightSamplePos = sd.posW;

        const float3 posError = isTriangleHit ? trianglePositionError(path.hit) : float3(0.f);

        // Compute origin for rays traced from this path vertex.
        if (isCurveHit)
        {
            // For curves, we set the new origin at the sphere center.
            path.origin = sd.posW - sd.frame.N * sd.curveRadius;
        }
        else if (isCurvePolyTubeHit)
        {
            // For curves tessellated into poly-tubes, we offset the new origin away from the curve center.
            path.origin = sd.posW + sd.frame.N * sd.curveRadius * 0.1f;
        }
        else
        {
            path.origin = offsetBoundedScatterOrigin(sd, true, posError);
        }

        // Determine if BSDF has non-delta lobes.
        const uint lobeTypes = mi.getLobeTypes(sd);
        const bool hasNonDeltaLobes = (lobeTypes & (uint)LobeType::NonDelta) != 0;

        // Check if we should apply NEE.
        const bool applyNEE = kUseNEE && hasNonDeltaLobes;

        // Check if sample from RTXDI should be applied instead of NEE.
        const bool applyRTXDI = kUseRTXDI && isPrimaryHit && hasNonDeltaLobes;

        // TODO: Support multiple shadow rays.
        path.setLightSampled(false, false);
        if (applyNEE || applyRTXDI)
        {
            LightSample ls;
            bool validSample = false;

            if (applyRTXDI)
            {
                // Query final sample from RTXDI.
                validSample = gRTXDI.getFinalSample(path.getPixel(), ls.dir, ls.distance, ls.Li, ls.emissiveEndpoint);
                ls.origin = path.origin;
            }
            else
            {
                // Setup path vertex.
                PathVertex vertex = PathVertex(path.getVertexIndex(), sd.posW, sd.faceN, sd.frontFacing, posError);

                const bool canNeeSampleSphere = isCurveHit || isCurvePolyTubeHit;
                // Determine if upper/lower hemispheres need to be sampled.
                bool sampleUpperHemisphere = canNeeSampleSphere || ((lobeTypes & (uint)LobeType::NonDeltaReflection) != 0);
                bool sampleLowerHemisphere = canNeeSampleSphere || ((lobeTypes & (uint)LobeType::NonDeltaTransmission) != 0);
                if (!kUseLightsInDielectricVolumes && path.isInsideDielectricVolume()) sampleUpperHemisphere = false;

                // Sample a light.
                validSample = generateLightSample(vertex, sampleUpperHemisphere, sampleLowerHemisphere, path.sg, ls, rayTime);
                path.setLightSampled(sampleUpperHemisphere, sampleLowerHemisphere);
            }

            if (validSample)
            {
                // Apply MIS weight (emissive, envmap, and MIS-eligible finite analytic area lights).
                if (kUseMIS && !applyRTXDI && (ls.lightType != (uint)LightType::Analytic || ls.isMisEligible))
                {
                    float scatterPdf = mi.evalPdf(sd, ls.dir, kUseBSDFSampling);
                    ls.Li *= evalMIS(1, ls.pdf, 1, scatterPdf);
                }

                float3 weight = mi.eval(sd, ls.dir, path.sg);
                float3 Lr = weight * ls.Li;
                if (any(Lr > 0.f))
                {
                    Ray ray = ls.getVisibilityRay();


                    if (isCurvePolyTubeHit)
                    {
                        // For curves tessellated into poly-tubes, we make sure that the origin is on the same side as light
                        // so there is no self-shadowing (transmission lobe of hair BSDF takes care of that).
                        if (dot(sd.frame.N, ray.dir) < 0.f)
                        {
                            ray.origin = ray.origin - sd.frame.N * sd.curveRadius * 2.1f;
                        }
                    }

                    float transmittance = 1.f;
                    if (!ls.shadowDisabled)
                    {
                        if (!applyRTXDI && !isCurveHit && !isCurvePolyTubeHit)
                            ray = applyShadowTerminatorGeometry(ray, path.hit, sd, PATH_SHADOW_TERMINATOR_GEOMETRY_OFFSET,
                                                               ls.lightType == (uint)LightType::EnvMap);
                        logTraceRay(PixelStatsRayType::Visibility);
                        transmittance = vq.evalVisibilityTransmittance(ray, ls.emissiveEndpoint);
                    }
                    if (transmittance > 0.f) addToPathContribution(path, Lr * transmittance, isPrimaryHit);
                }
            }
        }

        // Russian roulette to terminate paths early.
        if (usesRouletteAtVertex(path))
        {
            if (terminatePathByRussianRoulette(path, sampleNext1D(path.sg))) return;
        }

        const bool wasDeltaOnlyPathBeforeScattering = path.isDeltaOnlyPath();

        // Generate the next path segment or terminate.
        bool valid = generateScatterRay(sd, mi, path);

        // Output guide data.
        if (path.getVertexIndex() == 1)
        {
            setPrimarySurfaceGuideData(path.guideData, sd, bsdfProperties);
        }
        if (path.getVertexIndex() == 2 && (path.getBounces(BounceType::Specular) == 1 || path.getBounces(BounceType::Transmission) == 1))
        {
            setIndirectSurfaceGuideData(path.guideData, sd, bsdfProperties);
        }

        if (kOutputNRDData)
        {
            const uint2 pixel = path.getPixel();
            const uint outSampleIdx = params.getSampleOffset(pixel, sampleOffset) + path.getSampleIdx();

            setNRDPrimaryHitEmission(outputNRD, kUseNRDDemodulation, path, pixel, isPrimaryHit, attenuatedEmission);
            setNRDPrimaryHitReflectance(outputNRD, kUseNRDDemodulation, path, pixel, isPrimaryHit, sd, bsdfProperties);

            setNRDSampleHitDist(outputNRD, path, outSampleIdx);
            setNRDSampleEmission(outputNRD, kUseNRDDemodulation, path, outSampleIdx, isPrimaryHit, attenuatedEmission, wasDeltaOnlyPathBeforeScattering);
            setNRDSampleReflectance(outputNRD, kUseNRDDemodulation, path, outSampleIdx, isPrimaryHit, sd, bsdfProperties, lobeTypes, wasDeltaOnlyPathBeforeScattering);
            setNRDPrimaryHitSeparatedRadiance(outputNRD, kUseNRDDemodulation, path, isPrimaryHit, outSampleIdx);
        }

        // At the cap a continuous BSDF sample can still query an emitter or the sky.
        // handleHit() collects emission and ends the path before shading the next surface.
        // Delta samples have no direct-light estimator and remain subject to the transport cap.
        if (hasFinishedSurfaceBounces(path))
        {
            const bool lightAlreadySampled = kUseNEE && !kUseMIS && path.isLightSampled() && path.isLightSamplable();
            if (path.isDelta() || lightAlreadySampled) valid = false;
        }

        // Terminate caustics paths.
        if (kDisableCaustics && path.getBounces(BounceType::Diffuse) > 0 && path.isSpecular()) valid = false;

        if (!valid)
        {
            path.terminate();
        }
    }

    /** Handle the case when a scatter ray misses the scene.
        \param[in,out] path The path state.
    */
    void handleMiss(inout PathState path)
    {
        // Upon miss:
        // - Compute MIS weight if previous path vertex sampled a light
        // - Evaluate environment map
        // - Write guiding data
        // - Terminate the path

        // Check if the scatter event is samplable by the light sampling technique.
        const bool isLightSamplable = path.isLightSamplable();

        // Add env radiance.
        bool computeEnv = kUseEnvLight && (!kUseNEE || kUseMIS || !path.isLightSampled() || !isLightSamplable);

        // With RTXDI enabled, we sample the full direct illumination contribution on the primary hit.
        // Skip any additional contribution on the secondary hit unless it comes from a scatter event
        // that RTXDI cannot handle, such as transmission, delta or volume scattering events (path.normal == 0).
        if (kUseRTXDI && path.getVertexIndex() == 2 && !path.isTransmission() && !path.isDelta() && any(path.normal != 0.f)) computeEnv = false;

        float3 emitterContribution = 0.f;

        if (computeEnv)
        {
            logPathVertex();

            float misWeight = 1.f;
            if (kUseNEE && kUseMIS && path.isLightSampled() && isLightSamplable)
            {
                // If NEE and MIS are enabled, and we've already sampled the env map,
                // then we need to evaluate the MIS weight here to account for the remaining contribution.

                // Evaluate PDF, had it been generated with light sampling.
                float lightPdf = getEnvMapSelectionProbability() * envMapSampler.evalPdf(path.dir);

                // Compute MIS weight by combining this with BSDF sampling.
                // Note we can assume path.pdf > 0.f since we shouldn't have got here otherwise.
                misWeight = evalMIS(1, path.pdf, 1, lightPdf);
            }

            float3 Le = envMapSampler.eval(path.dir);
            emitterContribution = addToPathContribution(path, misWeight * Le, path.getVertexIndex() <= 2);

            if (kOutputGuideData && path.getVertexIndex() == 2
                && (path.getBounces(BounceType::Specular) == 1
                || path.getBounces(BounceType::Transmission) == 1))
            {
                // Compress dynamic range similar to UE4.
                float3 compressedColor = pow(Le / (Le + 1.0f), 0.454545f);
                path.guideData.setIndirectAlbedo(compressedColor);
                path.guideData.setReflectionPos(path.dir * kEnvMapDepth);
            }
        }

        if (kOutputGuideData && path.getVertexIndex() == 1)
        {
#if PT_CAMERA_SHUTTER
            setBackgroundGuideData(path.guideData, path.dir, emitterContribution);
#else
            path.guideData.setGuideNormal(-path.dir);
#endif
        }

        if (kOutputNRDData)
        {
            const uint outSampleIdx = params.getSampleOffset(path.getPixel(), sampleOffset) + path.getSampleIdx();
            setNRDSampleHitDist(outputNRD, path, outSampleIdx);
        }

#if defined(DELTA_REFLECTION_PASS)
        if (path.isDeltaReflectionPrimaryHit())
        {
            writeNRDDeltaReflectionGuideBuffers(outputNRD, kUseNRDDemodulation, path.getPixel(), 0.f, emitterContribution, -path.dir, 0.f, kNRDInvalidPathLength, kNRDInvalidPathLength);
        }
        else
        {
            writeNRDDeltaReflectionGuideBuffers(outputNRD, kUseNRDDemodulation, path.getPixel(), 0.f, 0.f, -path.dir, 0.f, kNRDInvalidPathLength, kNRDInvalidPathLength);
        }
#elif defined(DELTA_TRANSMISSION_PASS)
        if (path.isDeltaTransmissionPath())
        {
            writeNRDDeltaTransmissionGuideBuffers(outputNRD, kUseNRDDemodulation, path.getPixel(), 0.f, emitterContribution, -path.dir, 0.f, kNRDInvalidPathLength, path.origin + path.dir * kNRDInvalidPathLength);
        }
        else
        {
            writeNRDDeltaTransmissionGuideBuffers(outputNRD, kUseNRDDemodulation, path.getPixel(), 0.f, 0.f, -path.dir, 0.f, kNRDInvalidPathLength, 0.f);
        }
#endif

        path.terminate();
    }

    /** Write path contribution to output buffer.
    */
    void writeOutput(const PathState path)
    {
        assert(!any(isnan(path.L)));

        // Log path length.
        logPathLength(getTerminatedPathLength(path));

        const uint2 pixel = path.getPixel();
        const uint outIdx = params.getSampleOffset(pixel, sampleOffset) + path.getSampleIdx();

        if (kSamplesPerPixel == 1)
        {
            // Write color directly to frame buffer.
            outputColor.Store(pixel, float4(path.L, 1.f));
        }
        else
        {
            // Write color to per-sample buffer.
            sampleColor[outIdx].set(path.L);
        }

        if (kOutputGuideData)
        {
            sampleGuideData[outIdx] = path.guideData;
        }

        if (kOutputNRDData)
        {
            // TODO: Optimize this for 1 SPP. It doesn't have to go through resolve pass like the color above.
            NRDRadiance data = {};

            if (path.isDiffusePrimaryHit()) data.setPathType(NRDPathType::Diffuse);
            else if (path.isSpecularPrimaryHit()) data.setPathType(NRDPathType::Specular);
            else if (path.isDeltaReflectionPrimaryHit()) data.setPathType(NRDPathType::DeltaReflection);
            else if (path.isDeltaTransmissionPath()) data.setPathType(NRDPathType::DeltaTransmission);
            else data.setPathType(NRDPathType::Residual);

            data.setRadiance(path.L);

            outputNRD.sampleRadiance[outIdx] = data;
        }
    }
};
