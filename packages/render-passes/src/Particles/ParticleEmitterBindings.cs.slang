/**
 * ParticleEmitterBindings kernels: the particles of one bound emitter as a colour + depth layer for DepthComposite (see
 * ParticleEmitterBindings.ts; particleSprite there is the CPU reference of the splat).
 *
 * Entry points, in frame order:
 *   clearAccumulators (per pixel): from ParticleSplatTarget.slangh.
 *   splat             (per slot) : soft disc sprite of the slot's particle (records from ParticleEmitterEvaluate), soft
 *                                  depth test against the scene per pixel, integer atomics.
 *   resolve           (per pixel): from ParticleSplatTarget.slangh.
 */
import RenderPasses.Particles.ParticleEmitter;
import RenderPasses.Particles.ParticleView;

/** Mirrors kMinimumSpriteRadius in ParticleEmitterBindings.ts. */
static const float kMinimumSpriteRadius = 0.75f;
/** Identity stream of the per-particle size factor; mirrors kStreamSize (= kFirstRenderStream). */
static const uint kStreamSize = kFirstRenderStream;

cbuffer CB
{
    ParticleViewParams gView;
    uint gSlotCount;
    float gSize;                   ///< World diameter at birth.
    float gSizeEnd;                ///< World diameter at the end of the life.
    float gSizeVariation;          ///< Octaves of the log-uniform size spread.
    float3 gColour;                ///< colour x brightness at birth.
    float3 gColourEnd;             ///< colourEnd x brightness.
    float gOpacity;
    float gFadeIn;                 ///< Share of the life of the fade-in.
    float gFadeOut;                ///< Share of the life of the fade-out.
    float gSoftDepthFade;          ///< World units; 0 = hard depth test.
    float gMaxSpriteRadius;        ///< Pixels.
    float gNear;
};

StructuredBuffer<uint4> gRecords;
Texture2D<float4> gPosW;

#include "RenderPasses/Particles/ParticleSplatTarget.slangh"

/** Opacity factor of the fade-in and fade-out; mirrors lifeFade. */
float lifeFade(float life)
{
    const float fadeIn = gFadeIn > 0.f ? min(life / gFadeIn, 1.f) : 1.f;
    const float fadeOut = gFadeOut > 0.f ? min((1.f - life) / gFadeOut, 1.f) : 1.f;
    return max(fadeIn * fadeOut, 0.f);
}

[numthreads(64, 1, 1)]
void splat(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint slot = dispatchThread.x;
    if (slot >= gSlotCount) return;
    const ParticleRecord record = loadParticleRecord(gRecords, slot);
    if (!record.alive()) return;
    const float depth = gView.viewDepth(record.position);
    if (depth < gNear) return;

    const float life = saturate(record.age / record.lifetime);
    const float sizeFactor = exp2(gSizeVariation * (2.f * particleUniform(record, kStreamSize) - 1.f));
    const float diameter = lerp(gSize, gSizeEnd, life) * sizeFactor;
    const float projectedRadius = 0.5f * diameter * gView.focalPixels / depth;
    const float radius = clamp(projectedRadius, kMinimumSpriteRadius, gMaxSpriteRadius);
    const float2 center = gView.toPixel(record.position);
    const float margin = radius + 1.f;
    if (any(center < -margin) || any(center > float2(gView.frameDim) + margin)) return;

    // A particle narrower than the minimum radius keeps its coverage instead of growing brighter.
    const float sizeRatio = min(1.f, projectedRadius * projectedRadius / (radius * radius));
    const float peak = gOpacity * lifeFade(life) * sizeRatio;
    const float3 radiance = lerp(gColour, gColourEnd, life);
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
