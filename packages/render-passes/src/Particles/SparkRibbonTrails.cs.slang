/**
 * SparkRibbonTrails kernels: exposure-integrated ribbon trails of the sparks' analytic trajectories, screen-space depth
 * collision and embers, as a colour + depth layer (see SparkRibbonTrails.ts; SparkRibbonTrailsModel.ts documents the
 * model and holds the CPU reference: trailInterval, trailSampleAges, findCollisionAge, emberFade, trailNormalisation).
 *
 * Entry points, in frame order:
 *   clearAccumulators (per pixel): from ParticleSplatTarget.slangh.
 *   splat             (per slot) : collision march, trail polyline over the exposed interval, ember.
 *   resolve           (per pixel): from ParticleSplatTarget.slangh.
 */
import RenderPasses.Particles.ParticleEmitter;
import RenderPasses.Particles.ParticleView;

/** Mirrors kMaximumTrailSamples, kMinimumTrailRadius, kStillTrailPixels and kRefineIterations in SparkRibbonTrailsModel.ts. */
static const uint kMaximumTrailSamples = 64u;
static const float kMinimumTrailRadius = 0.75f;
static const float kStillTrailPixels = 0.5f;
static const uint kRefineIterations = 10u;
/** Profile (1 - s^2)^2 areas: unit disc pi / 3, unit-width strip 16 / 15; mirror kTrailProfile*. */
static const float kProfileDiscArea = 1.04719755119659774615f;
static const float kProfileStripWidth = 16.f / 15.f;
/** Shortest segment length (pixels) in the coverage-per-length division; shorter segments are below a pixel anyway. */
static const float kMinimumSegmentPixels = 1e-3f;
/** "No collision" marker of the march. */
static const float kNoCollision = -1.f;

cbuffer CB
{
    ParticleViewParams gView;
    ParticleMotionParams gMotion;
    uint gSlotCount;
    float gShutter;                ///< Exposure interval (seconds).
    uint gTrailSamples;
    float gWidth;                  ///< World width of the ribbon.
    float gMaxRadius;              ///< Pixels.
    float3 gHotColour;             ///< hotColour x intensity.
    float3 gCoolColour;            ///< coolColour x intensity.
    float gOpacity;
    float gSoftDepthFade;          ///< World units; 0 = hard depth test.
    uint gCollide;                 ///< 1: collide with the scene depth (needs posW).
    uint gCollisionSteps;
    float gCollisionThickness;     ///< World units.
    float gEmberLifetime;          ///< Seconds.
    float gEmberSize;              ///< World diameter.
    float3 gEmberColour;           ///< emberColour x emberIntensity.
    float gEmberLift;              ///< World units towards the camera.
    float gNear;
};

StructuredBuffer<uint4> gRecords;
Texture2D<float4> gPosW;

#include "RenderPasses/Particles/ParticleSplatTarget.slangh"

float3 positionAt(ParticleRecord record, float age)
{
    return particlePosition(gMotion, record.birthPosition, record.birthVelocity, record.identity, age);
}

/**
 * Depth of the trajectory point at `age` behind the visible surface at its pixel: negative in front, and -kNoParticleDepth
 * (far in front) off screen, behind the near plane or over the sky, where there is no surface to hit.
 */
float depthBehindSurface(ParticleRecord record, float age)
{
    const float3 position = positionAt(record, age);
    const float depth = gView.viewDepth(position);
    if (depth < gNear) return -kNoParticleDepth;
    const float2 pixel = gView.toPixel(position);
    if (any(pixel < 0.f) || any(pixel >= float2(gView.frameDim))) return -kNoParticleDepth;
    const float surface = gView.sceneDepth(gPosW, uint2(pixel));
    if (surface >= kNoParticleDepth) return -kNoParticleDepth;
    return depth - surface;
}

/** The collision age (march and bisection; mirrors findCollisionAge), or kNoCollision. */
float collisionAge(ParticleRecord record)
{
    float previous = 0.f;
    for (uint step = 1u; step <= gCollisionSteps; step++)
    {
        const float sampleAge = record.age * float(step) / float(gCollisionSteps);
        const float behind = depthBehindSurface(record, sampleAge);
        if (behind > 0.f && behind < gCollisionThickness)
        {
            float low = previous;
            float high = sampleAge;
            for (uint iteration = 0u; iteration < kRefineIterations; iteration++)
            {
                const float middle = 0.5f * (low + high);
                if (depthBehindSurface(record, middle) > 0.f) high = middle;
                else low = middle;
            }
            return high;
        }
        previous = sampleAge;
    }
    return kNoCollision;
}

/** Ribbon radius R (pixels) and the peak factor min(1, r^2 / R^2) that keeps a thin spark's coverage. */
void ribbonRadius(float diameter, float depth, out float radius, out float sizeRatio)
{
    const float projected = 0.5f * diameter * gView.focalPixels / depth;
    radius = clamp(projected, kMinimumTrailRadius, gMaxRadius);
    sizeRatio = min(1.f, projected * projected / (radius * radius));
}

/** Soft disc of radius `radius` around `center` with peak `peak`, depth-tested at `depth`. */
void splatDisc(float2 center, float depth, float radius, float peak, float3 radiance)
{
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

/**
 * Segment `segment` of a ribbon from `head` to `tail` (pixels, view depths), with the coverage per unit length
 * `density`. It owns the pixels whose closest point lies in [0, 1) of it; the first and last segments also own the caps.
 */
void splatSegment(float2 start, float2 end, float startDepth, float endDepth, float radius, float density, float3 radiance, bool first, bool last)
{
    const float2 segment = end - start;
    const float lengthSquared = dot(segment, segment);
    const int2 lower = max(int2(floor(min(start, end) - radius)), int2(0));
    const int2 upper = min(int2(floor(max(start, end) + radius)), int2(gView.frameDim) - 1);
    for (int y = lower.y; y <= upper.y; y++)
    {
        for (int x = lower.x; x <= upper.x; x++)
        {
            const float2 centre = float2(x, y) + 0.5f;
            const float along = lengthSquared > 0.f ? dot(centre - start, segment) / lengthSquared : 0.f;
            // Half-open ownership: a joint pixel belongs to the segment it starts, so it is counted once.
            if ((along < 0.f && !first) || (along >= 1.f && !last)) continue;
            const float clamped = saturate(along);
            const float normalisedDistance = distance(centre, start + segment * clamped) / radius;
            if (normalisedDistance >= 1.f) continue;
            const float falloff = 1.f - normalisedDistance * normalisedDistance;
            const float depth = lerp(startDepth, endDepth, clamped);
            const uint2 pixel = uint2(x, y);
            const float weight = density * falloff * falloff * softDepthVisibility(depth, gView.sceneDepth(gPosW, pixel), gSoftDepthFade);
            if (weight > 0.f) accumulateSplat(pixel, radiance, weight, depth);
        }
    }
}

/** Spark colour at `age` (cooling over the life). */
float3 sparkRadiance(ParticleRecord record, float age)
{
    return lerp(gHotColour, gCoolColour, saturate(age / record.lifetime));
}

/** The trail over the exposed ages [start, end]; mirrors the trail part of SparkRibbonTrailsModel.ts. */
void splatTrail(ParticleRecord record, float start, float end)
{
    float2 pixels[kMaximumTrailSamples];
    float depths[kMaximumTrailSamples];
    float ages[kMaximumTrailSamples];
    float totalLength = 0.f;
    for (uint sample = 0u; sample < gTrailSamples; sample++)
    {
        ages[sample] = start + (end - start) * float(sample) / float(gTrailSamples - 1u);
        const float3 position = positionAt(record, ages[sample]);
        depths[sample] = gView.viewDepth(position);
        // A trail reaching behind the near plane is not drawn (its projection would fold over).
        if (depths[sample] < gNear) return;
        pixels[sample] = gView.toPixel(position);
        if (sample > 0u) totalLength += distance(pixels[sample], pixels[sample - 1u]);
    }
    const uint head = gTrailSamples - 1u;
    float radius, sizeRatio;
    ribbonRadius(gWidth, depths[head], radius, sizeRatio);
    const float peak = gOpacity * sizeRatio;
    // Share of the exposure the spark was visible for (1 for a still spark with shutter 0).
    const float exposedShare = gShutter > 0.f ? (end - start) / gShutter : 1.f;
    if (totalLength < kStillTrailPixels)
    {
        splatDisc(pixels[head], depths[head], radius, peak * exposedShare, sparkRadiance(record, end));
        return;
    }
    const float disc = kProfileDiscArea * radius * radius;
    const float normalisation = disc / (disc + kProfileStripWidth * radius * totalLength);
    for (uint segment = 0u; segment < head; segment++)
    {
        const float segmentLength = max(distance(pixels[segment], pixels[segment + 1u]), kMinimumSegmentPixels);
        const float timeShare = gShutter > 0.f ? (ages[segment + 1u] - ages[segment]) / gShutter : 0.f;
        const float density = peak * timeShare / segmentLength * totalLength * normalisation;
        const float3 radiance = sparkRadiance(record, 0.5f * (ages[segment] + ages[segment + 1u]));
        splatSegment(
            pixels[segment], pixels[segment + 1u], depths[segment], depths[segment + 1u], radius, density, radiance, segment == 0u,
            segment + 1u == head);
    }
}

/** The ember left at the collision point, `emberAge` seconds after the impact. */
void splatEmber(ParticleRecord record, float impactAge, float emberAge)
{
    if (emberAge >= gEmberLifetime) return;
    const float3 impact = positionAt(record, impactAge);
    // Lift towards the camera, so the ember is not lost in the depth of the surface it sits on.
    const float3 lifted = impact + normalize(gView.cameraPosition - impact) * gEmberLift;
    const float depth = gView.viewDepth(lifted);
    if (depth < gNear) return;
    const float remaining = 1.f - emberAge / gEmberLifetime;
    float radius, sizeRatio;
    ribbonRadius(gEmberSize, depth, radius, sizeRatio);
    splatDisc(gView.toPixel(lifted), depth, radius, gOpacity * sizeRatio, gEmberColour * (remaining * remaining));
}

[numthreads(64, 1, 1)]
void splat(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint slot = dispatchThread.x;
    if (slot >= gSlotCount) return;
    const ParticleRecord record = loadParticleRecord(gRecords, slot);
    if (!record.alive()) return;
    const float impactAge = gCollide != 0u ? collisionAge(record) : kNoCollision;
    const bool collided = impactAge != kNoCollision;
    const float start = max(record.age - gShutter, 0.f);
    const float end = collided ? min(record.age, impactAge) : record.age;
    if (end > start || (gShutter <= 0.f && !collided)) splatTrail(record, start, end);
    if (collided) splatEmber(record, impactAge, record.age - impactAge);
}
