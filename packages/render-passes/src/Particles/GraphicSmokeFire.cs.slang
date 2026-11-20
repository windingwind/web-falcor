/**
 * GraphicSmokeFire kernels: hard-edged, scalloped smoke and fire puffs in 3D depth as an opaque colour + depth layer
 * (see GraphicSmokeFire.ts; GraphicSmokeFireModel.ts documents the shape and holds the CPU reference: puffShape,
 * scallopBoundary, puffCoverage, puffFill, puffDepth).
 *
 * The nearest puff wins each pixel, which needs an order-independent "argmin" in three steps:
 *   clearTargets (per pixel): depth key and winner = none.
 *   splat, step depth  (per slot): atomic min of the puff's surface depth bits over its silhouette, where it is in front
 *                                  of the scene.
 *   splat, step winner (per slot): atomic min of the slot index where the puff's depth bits equal the minimum (ties go
 *                                  to the lower slot, so the winner never depends on thread order).
 *   resolve      (per pixel): the winning puff's fill and coverage at the pixel, recomputed from its record.
 */
import RenderPasses.Particles.ParticleEmitter;
import RenderPasses.Particles.ParticleView;

/** Lobe count bounds; mirror kMinimumLobes / kMaximumLobes. */
static const uint kMinimumLobes = 3u;
static const uint kMaximumLobes = 16u;
/** Smallest puff radius in pixels (a smaller puff is drawn at this radius). */
static const float kMinimumPuffRadius = 0.75f;
/** Identity streams of the per-puff randoms; mirror kStream* in GraphicSmokeFireModel.ts. */
static const uint kStreamPuffSize = kFirstRenderStream;
static const uint kStreamLobes = kFirstRenderStream + 1u;
static const uint kStreamLobePhase = kFirstRenderStream + 2u;
static const uint kStreamSpin = kFirstRenderStream + 3u;
/** Fills; mirror PuffFill. */
static const uint kFillOutline = 0u;
static const uint kFillCore = 1u;
static const uint kFillBody = 2u;
static const uint kFillSmoke = 3u;
/** All bits set: no depth / no winner yet. */
static const uint kNone = 0xffffffffu;
/** Steps of the splat kernel (gSplatStep); mirror SplatStep in GraphicSmokeFire.ts. */
static const uint kStepDepth = 0u;
static const uint kStepWinner = 1u;

cbuffer CB
{
    ParticleViewParams gView;
    uint gSlotCount;
    uint gSplatStep;               ///< kStepDepth or kStepWinner.
    float gSizeStart;              ///< World diameter at birth.
    float gSizeEnd;
    float gSizeVariation;          ///< Octaves.
    uint gLobesMin;
    uint gLobesMax;
    float gScallop;
    float gSpin;                   ///< Radians per second.
    float3 gCoreColour;
    float3 gBodyColour;
    float3 gSmokeColour;
    float3 gOutlineColour;
    float gCoreSize;
    float gSmokeStart;
    float gOutlineWidth;           ///< Pixels.
    float gOpacity;
    float gMaxRadius;              ///< Pixels.
    float gNear;
};

StructuredBuffer<uint4> gRecords;
Texture2D<float4> gPosW;
RWStructuredBuffer<Atomic<uint>> gDepthKey;   ///< Per pixel: asuint of the nearest puff surface depth.
RWStructuredBuffer<Atomic<uint>> gWinner;     ///< Per pixel: slot of the nearest puff (lowest on ties).
RWTexture2D<float4> gColor;
RWTexture2D<float4> gDepth;

/** A puff projected for this frame; see puffShape in GraphicSmokeFireModel.ts. */
struct ProjectedPuff
{
    float2 center;             ///< Pixels.
    float centerDepth;
    float radius;              ///< Silhouette radius R (pixels).
    float worldRadius;
    uint lobes;
    float phase;
    float life;
};

/** A puff with every field zero (the value of an empty slot). */
ProjectedPuff emptyPuff()
{
    ProjectedPuff puff;
    puff.center = float2(0.f);
    puff.centerDepth = 0.f;
    puff.radius = 0.f;
    puff.worldRadius = 0.f;
    puff.lobes = kMinimumLobes;
    puff.phase = 0.f;
    puff.life = 0.f;
    return puff;
}

/** The puff of a live record, false when it is culled (near plane, off screen). */
bool projectPuff(ParticleRecord record, out ProjectedPuff puff)
{
    puff.centerDepth = gView.viewDepth(record.position);
    puff.life = saturate(record.age / record.lifetime);
    const float sizeFactor = exp2(gSizeVariation * (2.f * particleUniform(record, kStreamPuffSize) - 1.f));
    const float diameter = lerp(gSizeStart, gSizeEnd, sqrt(puff.life)) * sizeFactor;
    puff.worldRadius = 0.5f * diameter;
    const uint lobeChoices = gLobesMax - gLobesMin + 1u;
    puff.lobes = gLobesMin + min(uint(particleUniform(record, kStreamLobes) * float(lobeChoices)), lobeChoices - 1u);
    puff.phase = kTwoPi * particleUniform(record, kStreamLobePhase) + gSpin * (2.f * particleUniform(record, kStreamSpin) - 1.f) * record.age;
    puff.center = float2(0.f);
    puff.radius = 0.f;
    // The whole sphere must be in front of the near plane (its bulge reaches worldRadius closer).
    if (puff.centerDepth - puff.worldRadius < gNear) return false;
    puff.center = gView.toPixel(record.position);
    puff.radius = clamp(puff.worldRadius * gView.focalPixels / puff.centerDepth, kMinimumPuffRadius, gMaxRadius);
    const float margin = puff.radius + 1.f;
    return all(puff.center >= -margin) && all(puff.center <= float2(gView.frameDim) + margin);
}

/** Boundary radius B(theta) towards the pixel offset `offset`; mirrors scallopBoundary. */
float scallopBoundary(ProjectedPuff puff, float2 offset)
{
    const float theta = atan2(offset.y, offset.x);
    return puff.radius * (1.f - gScallop * (1.f - abs(cos(float(puff.lobes) * (theta - puff.phase) / 2.f))));
}

/** Surface depth of the puff at a pixel inside its silhouette (sphere impostor bulge); mirrors puffDepth. */
float puffDepth(ProjectedPuff puff, float distanceToCenter, float boundary)
{
    const float normalised = distanceToCenter / boundary;
    return puff.centerDepth - puff.worldRadius * sqrt(max(1.f - normalised * normalised, 0.f));
}

/** True when the pixel is covered by the puff and the puff is in front of the scene there; returns its depth. */
bool puffSample(ProjectedPuff puff, uint2 pixel, out float depth, out float coverage, out float boundary, out float distanceToCenter)
{
    const float2 offset = float2(pixel) + 0.5f - puff.center;
    distanceToCenter = length(offset);
    boundary = scallopBoundary(puff, offset);
    coverage = saturate(boundary - distanceToCenter + 0.5f);
    depth = puffDepth(puff, distanceToCenter, boundary);
    return coverage > 0.f && depth < gView.sceneDepth(gPosW, pixel);
}

uint pixelIndex(uint2 pixel)
{
    return pixel.y * gView.frameDim.x + pixel.x;
}

[numthreads(16, 16, 1)]
void clearTargets(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThread.xy;
    if (any(pixel >= gView.frameDim)) return;
    gDepthKey[pixelIndex(pixel)].store(kNone);
    gWinner[pixelIndex(pixel)].store(kNone);
}

/** The slot's puff and the pixel rectangle its silhouette can cover; false for an empty slot or a culled puff. */
bool puffPixelRange(uint slot, out ProjectedPuff puff, out int2 lower, out int2 upper)
{
    puff = emptyPuff();
    lower = int2(0);
    upper = int2(-1);
    if (slot >= gSlotCount) return false;
    const ParticleRecord record = loadParticleRecord(gRecords, slot);
    if (!record.alive() || !projectPuff(record, puff)) return false;
    // The coverage ramp reaches half a pixel beyond the largest boundary radius R.
    const float reach = puff.radius + 0.5f;
    lower = max(int2(floor(puff.center - reach)), int2(0));
    upper = min(int2(floor(puff.center + reach)), int2(gView.frameDim) - 1);
    return true;
}

/**
 * Both splat steps in one program, so the depth bits compared in the winner step are computed by the very same code as
 * in the depth step (separate entry points could be compiled with different floating-point contraction).
 */
[numthreads(64, 1, 1)]
void splat(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint slot = dispatchThread.x;
    ProjectedPuff puff;
    int2 lower, upper;
    if (!puffPixelRange(slot, puff, lower, upper)) return;
    for (int y = lower.y; y <= upper.y; y++)
    {
        for (int x = lower.x; x <= upper.x; x++)
        {
            const uint2 pixel = uint2(x, y);
            float depth, coverage, boundary, distanceToCenter;
            if (!puffSample(puff, pixel, depth, coverage, boundary, distanceToCenter)) continue;
            // View depths are positive, so their bit patterns order like the floats.
            if (gSplatStep == kStepDepth) gDepthKey[pixelIndex(pixel)].min(asuint(depth));
            else if (gDepthKey[pixelIndex(pixel)].load() == asuint(depth)) gWinner[pixelIndex(pixel)].min(slot);
        }
    }
}

/** Fill colour of a pixel of the puff; mirrors puffFill and puffFillColour. */
float3 fillColour(ProjectedPuff puff, float boundary, float distanceToCenter)
{
    if (boundary - distanceToCenter < gOutlineWidth) return gOutlineColour;
    if (puff.life >= gSmokeStart) return gSmokeColour;
    const float coreRadius = gCoreSize * (1.f - puff.life / gSmokeStart);
    return distanceToCenter < coreRadius * boundary ? gCoreColour : gBodyColour;
}

[numthreads(16, 16, 1)]
void resolve(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThread.xy;
    if (any(pixel >= gView.frameDim)) return;
    const uint winner = gWinner[pixelIndex(pixel)].load();
    if (winner == kNone)
    {
        gColor[pixel] = float4(0.f);
        gDepth[pixel] = float4(kNoParticleDepth, 0.f, 0.f, 1.f);
        return;
    }
    const ParticleRecord record = loadParticleRecord(gRecords, winner);
    ProjectedPuff puff;
    projectPuff(record, puff);
    float depth, coverage, boundary, distanceToCenter;
    puffSample(puff, pixel, depth, coverage, boundary, distanceToCenter);
    const float alpha = coverage * gOpacity;
    gColor[pixel] = float4(fillColour(puff, boundary, distanceToCenter) * alpha, alpha);
    gDepth[pixel] = float4(asfloat(gDepthKey[pixelIndex(pixel)].load()), 0.f, 0.f, 1.f);
}
