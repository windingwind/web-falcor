/**
 * FallingSnow kernels: falling snowflakes as a colour + depth layer for DepthComposite (see FallingSnow.ts).
 * FallingSnowModel.ts documents the flake model; flakeState and flakeSprite there are the CPU reference of the per-flake
 * part of this file.
 *
 * Entry points, in frame order:
 *   clearAccumulators (per pixel): zero the accumulators, nearest depth = none.
 *   skyVisibility     (per flake, only with FALLING_SNOW_SKY_OCCLUSION, VIS_MODE 2 and the scene defines): one
 *                     visibility ray from the flake along +up through the scene BVH (Visibility.slangh); 1 = open sky.
 *   splat             (per flake): position at the explicit time, sprite swept from the tail to the head, soft depth
 *                     test against the scene per pixel; integer atomics in 16.16 fixed point, so the sum does not depend
 *                     on thread order.
 *   resolve           (per pixel): accumulators -> premultiplied layer colour and nearest flake view depth.
 * The splat kernel is the same program with and without sky occlusion (the rays live in their own kernel), so open-sky
 * flakes are drawn by identical code in both modes. Structure after RainLayer.cs.slang.
 */
#ifndef FALLING_SNOW_SKY_OCCLUSION
#define FALLING_SNOW_SKY_OCCLUSION 0
#endif

import WebFalcor.SeededNoise;

#if FALLING_SNOW_SKY_OCCLUSION
#include "Scene/SceneDefines.slangh"
#include "RenderPasses/RasterLighting/Visibility.slangh"

cbuffer SkyCB
{
    float gSkyDistance;            ///< Length of the upward occlusion ray (world units).
};
RWStructuredBuffer<uint> gFlakeVisibleOut;   ///< Per flake: 1 = open sky above, 0 = geometry above.
#endif

/** Largest float32: the layer depth where no flake is drawn; mirrors kNoFlakeDepth. */
static const float kNoFlakeDepth = 3.402823466e+38f;
/** 16.16 fixed point of the accumulators; mirrors kFixedPointScale. */
static const float kFixedPointScale = 65536.f;
/** All bits set: the "no depth yet" value of the depth accumulator (above every positive float's bits). */
static const uint kNoDepthBits = 0xffffffffu;
/** Mirrors kMinimumSpriteRadius, kVolumeFadeSharpness and the profile areas in FallingSnowModel.ts. */
static const float kMinimumSpriteRadius = 0.75f;
static const float kVolumeFadeSharpness = 4.f;
static const float kProfileDiscArea = 1.04719755119659774615f;   // pi / 3
static const float kProfileStripWidth = 16.f / 15.f;
static const float kTwoPi = 6.28318530717958647692f;
/** H09 streams of the per-flake random numbers; mirror kStream* in FallingSnowModel.ts. */
static const uint kStreamStartX = 0u;
static const uint kStreamStartY = 1u;
static const uint kStreamStartZ = 2u;
static const uint kStreamFallSpeed = 3u;
static const uint kStreamSize = 4u;
static const uint kStreamFlutterPhase = 5u;
static const uint kStreamFlutterFrequency = 6u;
static const uint kStreamFlutterAmplitude = 7u;
static const float kFlutterFrequencyMinimumFactor = 0.5f;
static const float kFlutterAmplitudeMinimumFactor = 0.5f;
/** Channels per pixel in gAccumulators: r, g, b, coverage. */
static const uint kAccumulatorChannels = 4u;

cbuffer CB
{
    uint2 gFrameDim;
    uint gFlakeCount;
    uint gSeed;
    float gTime;                   ///< Evaluation time (seconds).
    float gShutter;                ///< Shutter interval (seconds): the tail is the position at gTime - gShutter.
    float gVolumeSize;             ///< Edge of the camera-centred cube (world units).
    float gFallSpeed;
    float gFallSpeedVariation;
    float3 gWind;
    float3 gGust;                  ///< Peak gust velocity; gust velocity = gGust * sin(2 pi gGustFrequency t).
    float gGustFrequency;
    float gFlutterAmplitude;
    float gFlutterFrequency;
    float gFlakeSize;
    float gSizeVariation;          ///< Octaves of the log-uniform size spread.
    float3 gUp;                    ///< Unit up axis.
    float3 gTangent;               ///< Horizontal flutter basis (t1, t2).
    float3 gBitangent;
    float3 gColour;                ///< colour x brightness.
    float gOpacity;
    float gDefocusBlur;            ///< Circle-of-confusion radius at infinity (pixels).
    float gFocusDistance;
    float gMaxStreakLength;        ///< Pixels.
    float gMaxSpriteRadius;        ///< Pixels.
    float gSurfaceFade;            ///< World units; 0 = hard depth test.
    float gNear;
    float gFocalPixels;            ///< 0.5 * height / tan(0.5 * fovY).
    float3 gCameraPosition;
    float3 gCameraForward;         ///< Unit view direction.
    float4 gViewProjection0;       ///< Rows of the world-to-clip matrix.
    float4 gViewProjection1;
    float4 gViewProjection2;
    float4 gViewProjection3;
    uint gHasPosW;                 ///< 0: no scene depth, every flake is in front.
    uint gSkyOcclusion;            ///< 1: skip flakes whose gFlakeVisible entry is 0.
};

RWStructuredBuffer<Atomic<uint>> gAccumulators;   ///< kAccumulatorChannels per pixel, fixed point.
RWStructuredBuffer<Atomic<uint>> gDepthBits;      ///< Per pixel: asuint of the nearest flake view depth.
StructuredBuffer<uint> gFlakeVisible;             ///< Per flake (gSkyOcclusion only): 0 = under a roof.
Texture2D<float4> gPosW;
RWTexture2D<float4> gColor;
RWTexture2D<float4> gDepth;

/** The time-independent traits of one flake; see FlakeTraits in FallingSnowModel.ts. */
struct FlakeTraits
{
    float3 start;
    float fallSpeed;
    float diameter;
    float flutterAmplitude;
    float flutterAngularFrequency;
    float flutterPhase;
};

FlakeTraits flakeTraits(uint index)
{
    FlakeTraits traits;
    traits.start = float3(
        seededUniform(gSeed, index, kStreamStartX),
        seededUniform(gSeed, index, kStreamStartY),
        seededUniform(gSeed, index, kStreamStartZ)) * gVolumeSize;
    traits.fallSpeed = gFallSpeed * (1.f + gFallSpeedVariation * (2.f * seededUniform(gSeed, index, kStreamFallSpeed) - 1.f));
    traits.diameter = gFlakeSize * exp2(gSizeVariation * (2.f * seededUniform(gSeed, index, kStreamSize) - 1.f));
    const float amplitudeFactor = kFlutterAmplitudeMinimumFactor
        + (1.f - kFlutterAmplitudeMinimumFactor) * seededUniform(gSeed, index, kStreamFlutterAmplitude);
    traits.flutterAmplitude = gFlutterAmplitude * amplitudeFactor;
    const float frequencyFactor = kFlutterFrequencyMinimumFactor + seededUniform(gSeed, index, kStreamFlutterFrequency);
    traits.flutterAngularFrequency = kTwoPi * gFlutterFrequency * frequencyFactor;
    traits.flutterPhase = kTwoPi * seededUniform(gSeed, index, kStreamFlutterPhase);
    return traits;
}

/** D_i(t): closed-form displacement from the start point (fall + wind, integrated gust, helical flutter). */
float3 flakeDisplacement(FlakeTraits traits, float time)
{
    const float gustAngularFrequency = kTwoPi * gGustFrequency;
    const float gustTravel = (1.f - cos(gustAngularFrequency * time)) / gustAngularFrequency;
    const float flutterAngle = traits.flutterAngularFrequency * time + traits.flutterPhase;
    const float3 flutter = traits.flutterAmplitude * (cos(flutterAngle) * gTangent + sin(flutterAngle) * gBitangent);
    return (gWind - gUp * traits.fallSpeed) * time + gGust * gustTravel + flutter;
}

/** Head (at gTime, wrapped into the camera-centred cube) and tail (gShutter earlier, same wrap) of flake `index`. */
void flakeState(uint index, out float3 head, out float3 tail, out FlakeTraits traits)
{
    traits = flakeTraits(index);
    const float3 now = flakeDisplacement(traits, gTime);
    const float3 earlier = flakeDisplacement(traits, gTime - gShutter);
    const float3 corner = gCameraPosition - 0.5f * gVolumeSize;
    const float3 offset = traits.start + now - corner;
    head = corner + (offset - gVolumeSize * floor(offset / gVolumeSize));
    tail = head - (now - earlier);
}

float viewDepth(float3 position)
{
    return dot(position - gCameraPosition, gCameraForward);
}

float2 toPixel(float3 position)
{
    const float4 homogeneous = float4(position, 1.f);
    const float4 clip = float4(
        dot(gViewProjection0, homogeneous), dot(gViewProjection1, homogeneous),
        dot(gViewProjection2, homogeneous), dot(gViewProjection3, homogeneous));
    return (clip.xy / clip.w * float2(0.5f, -0.5f) + 0.5f) * float2(gFrameDim);
}

float sceneDepthAt(uint2 pixel)
{
    if (gHasPosW == 0u) return kNoFlakeDepth;
    const float4 position = gPosW[pixel];
    return position.w != 0.f ? viewDepth(position.xyz) : kNoFlakeDepth;
}

/** 1 inside the cube, falling to 0 on its faces, so flakes wrapping around never pop. */
float volumeFade(float3 position)
{
    const float3 relative = abs(position - gCameraPosition) / (0.5f * gVolumeSize);
    return saturate((1.f - max(relative.x, max(relative.y, relative.z))) * kVolumeFadeSharpness);
}

/** Soft depth test: the flake fades out over gSurfaceFade in front of the scene surface (hard test when 0). */
float surfaceVisibility(float flakeDepth, float sceneDepth)
{
    if (gSurfaceFade <= 0.f) return flakeDepth < sceneDepth ? 1.f : 0.f;
    return saturate((sceneDepth - flakeDepth) / gSurfaceFade);
}

[numthreads(16, 16, 1)]
void clearAccumulators(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThread.xy;
    if (any(pixel >= gFrameDim)) return;
    const uint pixelIndex = pixel.y * gFrameDim.x + pixel.x;
    for (uint channel = 0u; channel < kAccumulatorChannels; channel++) gAccumulators[kAccumulatorChannels * pixelIndex + channel].store(0u);
    gDepthBits[pixelIndex].store(kNoDepthBits);
}

/** Adds weight `weight` of a flake at view depth `depth` to a pixel. */
void accumulate(uint2 pixel, float weight, float depth)
{
    const uint pixelIndex = pixel.y * gFrameDim.x + pixel.x;
    const uint coverage = uint(weight * kFixedPointScale + 0.5f);
    // A contribution that rounds to zero must not claim the pixel's depth either.
    if (coverage == 0u) return;
    const float3 radiance = gColour * weight;
    const uint base = kAccumulatorChannels * pixelIndex;
    gAccumulators[base + 0u].add(uint(radiance.r * kFixedPointScale + 0.5f));
    gAccumulators[base + 1u].add(uint(radiance.g * kFixedPointScale + 0.5f));
    gAccumulators[base + 2u].add(uint(radiance.b * kFixedPointScale + 0.5f));
    gAccumulators[base + 3u].add(coverage);
    // View depths are positive, so their bit patterns order like the floats.
    gDepthBits[pixelIndex].min(asuint(depth));
}

[numthreads(64, 1, 1)]
void splat(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint index = dispatchThread.x;
    if (index >= gFlakeCount) return;
    float3 headPosition, tailPosition;
    FlakeTraits traits;
    flakeState(index, headPosition, tailPosition, traits);
    const float headDepth = viewDepth(headPosition);
    float tailDepth = viewDepth(tailPosition);
    if (headDepth < gNear || tailDepth < gNear) return;
    const float fade = volumeFade(headPosition);
    if (fade <= 0.f) return;
    if (gSkyOcclusion != 0u && gFlakeVisible[index] == 0u) return;

    const float2 head = toPixel(headPosition);
    float2 tail = toPixel(tailPosition);
    float streakLength = distance(head, tail);
    if (streakLength > gMaxStreakLength)
    {
        const float keep = gMaxStreakLength / streakLength;
        tail = head + (tail - head) * keep;
        tailDepth = lerp(headDepth, tailDepth, keep);
        streakLength = gMaxStreakLength;
    }
    const float projectedRadius = 0.5f * traits.diameter * gFocalPixels / headDepth;
    const float confusion = gDefocusBlur * abs(1.f - gFocusDistance / headDepth);
    const float radius = clamp(sqrt(projectedRadius * projectedRadius + confusion * confusion), kMinimumSpriteRadius, gMaxSpriteRadius);
    const float margin = radius + 1.f;
    if (any(max(head, tail) < -margin) || any(min(head, tail) > float2(gFrameDim) + margin)) return;

    // Keep the flake's coverage when defocus or the minimum radius widens the sprite, and when the shutter sweeps it.
    const float sizeRatio = min(1.f, (projectedRadius * projectedRadius) / (radius * radius));
    const float discArea = kProfileDiscArea * radius * radius;
    const float streakArea = kProfileStripWidth * radius * streakLength;
    const float peak = gOpacity * fade * sizeRatio * (discArea / (discArea + streakArea));

    const float2 segment = tail - head;
    const float segmentLengthSquared = dot(segment, segment);
    const int2 lower = max(int2(floor(min(head, tail) - radius)), int2(0));
    const int2 upper = min(int2(floor(max(head, tail) + radius)), int2(gFrameDim) - 1);
    for (int y = lower.y; y <= upper.y; y++)
    {
        for (int x = lower.x; x <= upper.x; x++)
        {
            const float2 centre = float2(x, y) + 0.5f;
            // Closest point on the head-tail segment; a still flake (zero length) is a disc around the head.
            const float along = segmentLengthSquared > 0.f ? saturate(dot(centre - head, segment) / segmentLengthSquared) : 0.f;
            const float normalisedDistance = distance(centre, head + segment * along) / radius;
            if (normalisedDistance >= 1.f) continue;
            const float falloff = 1.f - normalisedDistance * normalisedDistance;
            const float depth = lerp(headDepth, tailDepth, along);
            const float weight = peak * falloff * falloff * surfaceVisibility(depth, sceneDepthAt(uint2(x, y)));
            if (weight > 0.f) accumulate(uint2(x, y), weight, depth);
        }
    }
}

#if FALLING_SNOW_SKY_OCCLUSION
[numthreads(64, 1, 1)]
void skyVisibility(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint index = dispatchThread.x;
    if (index >= gFlakeCount) return;
    float3 headPosition, tailPosition;
    FlakeTraits traits;
    flakeState(index, headPosition, tailPosition, traits);
    gFlakeVisibleOut[index] = visibility(headPosition, float3(0.f), gUp, gSkyDistance) == 0.f ? 0u : 1u;
}
#endif

[numthreads(16, 16, 1)]
void resolve(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThread.xy;
    if (any(pixel >= gFrameDim)) return;
    const uint pixelIndex = pixel.y * gFrameDim.x + pixel.x;
    const uint base = kAccumulatorChannels * pixelIndex;
    const float4 total = float4(
        float(gAccumulators[base + 0u].load()), float(gAccumulators[base + 1u].load()),
        float(gAccumulators[base + 2u].load()), float(gAccumulators[base + 3u].load())) / kFixedPointScale;
    gColor[pixel] = float4(total.rgb, min(total.a, 1.f));
    const uint depthBits = gDepthBits[pixelIndex].load();
    gDepth[pixel] = float4(depthBits == kNoDepthBits ? kNoFlakeDepth : asfloat(depthBits), 0.f, 0.f, 1.f);
}
