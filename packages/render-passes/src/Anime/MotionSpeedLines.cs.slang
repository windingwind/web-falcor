/** Original analytic comic lines; finite pixel footprints avoid subpixel spikes. */
import WebFalcor.SeededNoise;
cbuffer CB
{
    uint2 gDimensions;
    uint gMode;
    uint gSeed;
    uint gLineCount;
    float gWidthPixels;
    float gInnerRadius;
    float gIntensity;
    float2 gDirection;
    float2 gCenter;
    float3 gColor;
    float gPhase;
    uint gHasMotion;
};
Texture2D<float4> gSource;
Texture2D<float4> gMotion;
RWTexture2D<float4> gDestination;
static const float kTwoPi = 6.28318530718f;
static const float kMinimumRadiusPixels = 1.f;
static const float kAntialiasPixels = 0.75f;
static const uint kRadial = 0;
// Authored comic-shape proportions, measured relative to the shorter image side.
static const float2 kRadialWidthRange = float2(0.6f, 1.4f);
static const float2 kDirectionalWidthRange = float2(0.5f, 1.5f);
static const float kStartJitterFraction = 0.15f;
static const float kRadialFadeFraction = 0.12f;
static const float kMinimumFlicker = 0.65f;
static const float kMinimumSpacingPixels = 2.f;
static const float kStreakLengthFraction = 0.5f;
static const float kStreakFadeIn = 0.15f;
static const float kStreakFadeOut = 0.65f;
// Avoid normalizing motion smaller than one hundredth of a pixel.
static const float kMinimumMotionSquared = 1e-4f;
// This positive bias covers signed stripe cells at supported device dimensions.
static const int kDirectionalCellBias = 65536;

float radialCoverage(float2 offset, float shortSide)
{
    const float radius = length(offset);
    if (radius < kMinimumRadiusPixels) return 0.f;
    const float coordinate = (atan2(offset.y, offset.x) / kTwoPi + 0.5f) * float(gLineCount);
    const uint sector = uint(floor(coordinate)) % gLineCount;
    const float width = gWidthPixels * lerp(kRadialWidthRange.x, kRadialWidthRange.y, seededUniform(gSeed, sector, 0));
    const float distance = abs(frac(coordinate) - 0.5f) * kTwoPi * max(radius, kMinimumRadiusPixels) / float(gLineCount);
    const float line = 1.f - smoothstep(width, width + kAntialiasPixels, distance);
    const float start = (gInnerRadius + kStartJitterFraction * seededUniform(gSeed, sector, 1)) * shortSide;
    const float fade = smoothstep(start, start + kRadialFadeFraction * shortSide, radius);
    const float flicker = lerp(kMinimumFlicker, 1.f, seededValueNoise1D(gPhase, gSeed, sector + 2));
    return line * fade * flicker;
}

float directionalCoverage(float2 offset, float2 direction, float shortSide)
{
    const float spacing = max(shortSide / float(gLineCount), kMinimumSpacingPixels);
    const float coordinate = dot(offset, float2(-direction.y, direction.x)) / spacing;
    // Bias the signed cell into uint space without relying on negative conversion.
    const uint cell = uint(int(floor(coordinate)) + kDirectionalCellBias);
    const float width = gWidthPixels * lerp(kDirectionalWidthRange.x, kDirectionalWidthRange.y, seededUniform(gSeed, cell, 3));
    const float across = abs(frac(coordinate) - 0.5f) * spacing;
    const float line = 1.f - smoothstep(width, width + kAntialiasPixels, across);
    const float along = frac(dot(offset, direction) / (shortSide * kStreakLengthFraction) - gPhase + seededUniform(gSeed, cell, 4));
    const float streak = smoothstep(0.f, kStreakFadeIn, along) * (1.f - smoothstep(kStreakFadeOut, 1.f, along));
    const float centerFade = smoothstep(gInnerRadius * shortSide, (gInnerRadius + kStartJitterFraction) * shortSide, length(offset));
    return line * streak * centerFade;
}

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 source = gSource[pixel];
    if (gIntensity == 0.f) { gDestination[pixel] = source; return; }
    const float2 offset = float2(pixel) + 0.5f - gCenter * float2(gDimensions);
    const float shortSide = float(min(gDimensions.x, gDimensions.y));
    float2 direction = gDirection;
    if (gHasMotion != 0 && gMode != kRadial)
    {
        const float2 motionPixels = gMotion[pixel].xy * float2(gDimensions);
        if (dot(motionPixels, motionPixels) > kMinimumMotionSquared) direction = normalize(motionPixels);
    }
    const float coverage = gMode == kRadial ? radialCoverage(offset, shortSide) : directionalCoverage(offset, direction, shortSide);
    gDestination[pixel] = float4(lerp(source.rgb, gColor, saturate(coverage * gIntensity)), source.a);
}
