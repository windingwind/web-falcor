/**
 * LitDustMotes kernels: dust motes that scatter the visibility light of the scene (cone, falloff and shadows included)
 * with a Henyey-Greenstein phase and tumbling-flake glints, as a colour + depth layer (see LitDustMotes.ts;
 * LitDustMotesModel.ts has the formulas and the CPU reference moteRadiance).
 *
 * Entry points, in frame order:
 *   clearAccumulators (per pixel): from ParticleSplatTarget.slangh.
 *   lightMotes        (per slot, only with LIT_DUST_LIGHTING, the scene defines and VIS_MODE): the mote's scattered
 *                     radiance; light data and visibility as in FroxelFogScatter.cs.slang (evalLightApproximate of the
 *                     visibility light, the shared visibility service).
 *   splat             (per slot) : soft disc sprite of the mote with its radiance, soft depth test, integer atomics.
 *   resolve           (per pixel): from ParticleSplatTarget.slangh.
 * The lighting lives in its own kernel so the splat is the same program for every visibility mode.
 */
#ifndef LIT_DUST_LIGHTING
#define LIT_DUST_LIGHTING 0
#endif

import RenderPasses.Particles.ParticleEmitter;
import RenderPasses.Particles.ParticleView;

#if LIT_DUST_LIGHTING
#include "Scene/SceneDefines.slangh"
import Scene.Shading;
import Rendering.Lights.LightHelpers;
#include "RenderPasses/RasterLighting/Visibility.slangh"
#endif

/** Smallest sprite radius in pixels; mirrors kMinimumParticleSpriteRadius. */
static const float kMinimumSpriteRadius = 0.75f;
/** Identity streams of the per-mote randoms; mirror kStream* in LitDustMotesModel.ts. */
static const uint kStreamMoteSize = kFirstRenderStream;
static const uint kStreamTumblePolar = kFirstRenderStream + 1u;
static const uint kStreamTumbleAzimuth = kFirstRenderStream + 2u;
static const uint kStreamTumblePolarRate = kFirstRenderStream + 3u;
static const uint kStreamTumbleAzimuthRate = kFirstRenderStream + 4u;
static const float kTumbleRateMinimumFactor = 0.5f;
static const float kPi = 3.14159265358979323846f;
/** 1 / (4 pi), the Henyey-Greenstein normalisation. */
static const float kInverseFourPi = 0.0795774715459476679f;
/** Visibility channel value of a mote that receives no light sample (no light, or outside a spot cone). */
static const float kNoLightSample = -1.f;

cbuffer CB
{
    ParticleViewParams gView;
    uint gSlotCount;
    uint gLightIndex;              ///< Visibility light index; 0xffffffff = none.
    float gAnisotropy;
    float3 gLightScale;            ///< lightColor x lightIntensity.
    float3 gAmbient;
    float3 gAlbedo;                ///< albedo x brightness.
    float gGlint;
    float gGlintSharpness;
    float gTumbleRate;             ///< Cycles per second.
    float gSize;                   ///< World diameter.
    float gSizeVariation;          ///< Octaves.
    float gOpacity;
    float gSoftDepthFade;          ///< World units; 0 = hard depth test.
    float gMaxSpriteRadius;        ///< Pixels.
    float gNear;
};

StructuredBuffer<uint4> gRecords;
Texture2D<float4> gPosW;

#include "RenderPasses/Particles/ParticleSplatTarget.slangh"

#if LIT_DUST_LIGHTING
RWStructuredBuffer<float4> gMoteRadianceOut;   ///< Per slot: radiance (rgb), visibility or kNoLightSample (a).

/** Henyey-Greenstein phase; mirrors henyeyGreenstein (and FroxelFog's hgPhase). */
float henyeyGreenstein(float cosTheta, float g)
{
    const float denominator = 1.f + g * g - 2.f * g * cosTheta;
    return kInverseFourPi * (1.f - g * g) / (denominator * sqrt(denominator));
}

/** Tumbling flake normal at age `age`; mirrors tumbleNormal. */
float3 tumbleNormal(ParticleRecord record, float age)
{
    const float polar = kPi * particleUniform(record, kStreamTumblePolar)
        + kTwoPi * gTumbleRate * (kTumbleRateMinimumFactor + particleUniform(record, kStreamTumblePolarRate)) * age;
    const float azimuth = kTwoPi * particleUniform(record, kStreamTumbleAzimuth)
        + kTwoPi * gTumbleRate * (kTumbleRateMinimumFactor + particleUniform(record, kStreamTumbleAzimuthRate)) * age;
    return float3(sin(polar) * cos(azimuth), sin(polar) * sin(azimuth), cos(polar));
}

/** Glint lobe |dot(h, n)|^sharpness; mirrors glintLobe. */
float glintLobe(float3 view, float3 toLight, float3 normal)
{
    const float3 halfVector = toLight - view;
    const float halfLength = length(halfVector);
    if (halfLength == 0.f) return 0.f;
    return pow(abs(dot(halfVector / halfLength, normal)), gGlintSharpness);
}

[numthreads(64, 1, 1)]
void lightMotes(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint slot = dispatchThread.x;
    if (slot >= gSlotCount) return;
    const ParticleRecord record = loadParticleRecord(gRecords, slot);
    if (!record.alive())
    {
        gMoteRadianceOut[slot] = float4(0.f);
        return;
    }
    const float3 view = normalize(record.position - gView.cameraPosition);
    float3 incoming = gAmbient;
    float lightVisibility = kNoLightSample;
    AnalyticLightSample lightSample;
    if (gLightIndex < gScene.getLightCount() && evalLightApproximate(record.position, gScene.getLight(gLightIndex), lightSample))
    {
        // A mote is a point in the medium: no surface normal to offset the ray origin with.
        lightVisibility = visibility(record.position, float3(0.f), lightSample.dir, lightSample.distance);
        const float phase = henyeyGreenstein(dot(view, lightSample.dir), gAnisotropy);
        const float glint = gGlint * glintLobe(view, lightSample.dir, tumbleNormal(record, record.age));
        incoming += lightVisibility * lightSample.Li * gLightScale * (phase + glint);
    }
    gMoteRadianceOut[slot] = float4(gAlbedo * incoming, lightVisibility);
}
#else
StructuredBuffer<float4> gMoteRadiance;

[numthreads(64, 1, 1)]
void splat(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint slot = dispatchThread.x;
    if (slot >= gSlotCount) return;
    const ParticleRecord record = loadParticleRecord(gRecords, slot);
    if (!record.alive()) return;
    const float depth = gView.viewDepth(record.position);
    if (depth < gNear) return;
    const float3 radiance = gMoteRadiance[slot].rgb;

    const float diameter = gSize * exp2(gSizeVariation * (2.f * particleUniform(record, kStreamMoteSize) - 1.f));
    const float projectedRadius = 0.5f * diameter * gView.focalPixels / depth;
    const float radius = clamp(projectedRadius, kMinimumSpriteRadius, gMaxSpriteRadius);
    const float2 center = gView.toPixel(record.position);
    const float margin = radius + 1.f;
    if (any(center < -margin) || any(center > float2(gView.frameDim) + margin)) return;
    // A mote narrower than the minimum radius keeps its coverage instead of growing brighter.
    const float peak = gOpacity * min(1.f, projectedRadius * projectedRadius / (radius * radius));
    const int2 lower = max(int2(floor(center - radius)), int2(0));
    const int2 upper = min(int2(floor(center + radius)), int2(gView.frameDim) - 1);
    for (int y = lower.y; y <= upper.y; y++)
    {
        for (int x = lower.x; x <= upper.x; x++)
        {
            const float normalisedDistance = distance(float2(x, y) + 0.5f, center) / radius;
            if (normalisedDistance >= 1.f) continue;
            const float falloff = 1.f - normalisedDistance * normalisedDistance;
            const uint2 pixel = uint2(x, y);
            const float weight = peak * falloff * falloff * softDepthVisibility(depth, gView.sceneDepth(gPosW, pixel), gSoftDepthFade);
            if (weight > 0.f) accumulateSplat(pixel, radiance, weight, depth);
        }
    }
}
#endif
