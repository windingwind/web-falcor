/**
 * EventCamera kernel: one frame of a dynamic vision sensor, per pixel. EventCameraModel.ts documents the model;
 * stepEventPixel and eventThresholds there are the CPU reference of this kernel.
 *
 * State contract (HistoryTextureRing attachments, R32Float each):
 *     reference     = L_ref, the log intensity at the pixel's last event (or at initialisation);
 *     polarity      = +1 / -1 of the most recent event, 0 when there was none since the last reset;
 *     lastEventTime = frame time of the most recent event, kNoEventTime when there was none.
 */
import WebFalcor.SeededNoise;

/** Rec. 709 luminance weights on linear RGB; mirrors kEventLuminanceWeights. */
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);
/** Largest luminance before the log (largest half-float); mirrors kMaximumLuminance. */
static const float kMaximumLuminance = 65504.f;
/** Floor of the per-pixel threshold factor, so no pixel gets a zero threshold; mirrors kMinimumThresholdFactor. */
static const float kMinimumThresholdFactor = 0.1f;
/** lastEventTime of a pixel without an event since the last reset; mirrors kNoEventTime. */
static const float kNoEventTime = -1.f;
/** H09 streams of the Box-Muller pair and the row stride of the pixel index; mirror EventCameraModel.ts. */
static const uint kMismatchRadiusStream = 0u;
static const uint kMismatchAngleStream = 1u;
static const uint kMismatchRowStride = 65536u;
static const float kTwoPi = 6.28318530717958647692f;

/** Visualisation backgrounds; mirror the EventVisualBackground enum. */
static const uint kBackgroundBlack = 0u;
static const uint kBackgroundGrey = 1u;
static const float3 kGreyBackground = float3(0.5f);
/** Blue ON and red OFF, the convention of the rpg_dvs_ros event renderer; both read on black and on grey. */
static const float3 kOnColour = float3(0.1f, 0.35f, 1.f);
static const float3 kOffColour = float3(1.f, 0.15f, 0.1f);

cbuffer CB
{
    uint2 gFrameDim;
    uint gHistoryValid;         ///< 0 on the first frame after a reset: initialise L_ref, emit nothing.
    float gTime;                ///< Frame time in seconds (the `time` property).
    float gContrastOn;
    float gContrastOff;
    float gThresholdMismatch;   ///< Relative standard deviation sigma of the per-pixel thresholds.
    float gRefractoryPeriod;    ///< Seconds.
    float gLogEpsilon;
    uint gSeed;
    uint gVisualBackground;     ///< kBackground*.
};

Texture2D<float4> gSource;
Texture2D<float> gPreviousReference;
Texture2D<float> gPreviousPolarity;
Texture2D<float> gPreviousEventTime;
RWTexture2D<float> gReferenceTarget;
RWTexture2D<float> gPolarityTarget;
RWTexture2D<float> gEventTimeTarget;
RWTexture2D<float2> gEvents;
RWTexture2D<float> gPolarity;
RWTexture2D<float> gLastEventTime;
// Write-only with an explicit format: WGSL allows read_write storage only for r32 formats.
[format("rgba8")]
WTexture2D<float4> gVisual;

/** L = ln(eps + Y); the negated comparison maps NaN to black like the CPU reference. */
float logIntensity(float3 color)
{
    const float luminance = dot(color, kLuminanceWeights);
    const float clamped = !(luminance > 0.f) ? 0.f : min(luminance, kMaximumLuminance);
    return log(gLogEpsilon + clamped);
}

/** (C_on, C_off) of a pixel: fixed per pixel and seed, never per frame. */
float2 pixelThresholds(uint2 pixel)
{
    const float2 nominal = float2(gContrastOn, gContrastOff);
    // Exactly the nominal thresholds without mismatch (no rounding through the Box-Muller transform).
    if (gThresholdMismatch == 0.f) return nominal;
    const uint index = pixel.x + pixel.y * kMismatchRowStride;
    // 1 - u lies in (0, 1], so the logarithm stays finite.
    const float radius = sqrt(-2.f * log(1.f - seededUniform(gSeed, index, kMismatchRadiusStream)));
    const float angle = kTwoPi * seededUniform(gSeed, index, kMismatchAngleStream);
    const float2 normals = radius * float2(cos(angle), sin(angle));
    return nominal * max(1.f + gThresholdMismatch * normals, kMinimumThresholdFactor);
}

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gFrameDim)) return;
    const float level = logIntensity(gSource[pixel].rgb);

    float reference = level;
    float polarity = 0.f;
    float eventTime = kNoEventTime;
    float onCount = 0.f;
    float offCount = 0.f;
    if (gHistoryValid != 0)
    {
        reference = gPreviousReference[pixel];
        polarity = gPreviousPolarity[pixel];
        eventTime = gPreviousEventTime[pixel];
        // A refractory pixel keeps L_ref, so a change during the period fires once the period is over.
        const bool refractory = polarity != 0.f && gTime - eventTime < gRefractoryPeriod;
        if (!refractory)
        {
            const float2 thresholds = pixelThresholds(pixel);
            const float change = level - reference;
            // max(.., 1): the comparison already guarantees one crossing, whatever the rounding of the division.
            if (change >= thresholds.x)
            {
                onCount = max(floor(change / thresholds.x), 1.f);
                reference += onCount * thresholds.x;
                polarity = 1.f;
                eventTime = gTime;
            }
            else if (change <= -thresholds.y)
            {
                offCount = max(floor(-change / thresholds.y), 1.f);
                reference -= offCount * thresholds.y;
                polarity = -1.f;
                eventTime = gTime;
            }
        }
    }

    gReferenceTarget[pixel] = reference;
    gPolarityTarget[pixel] = polarity;
    gEventTimeTarget[pixel] = eventTime;
    gEvents[pixel] = float2(onCount, offCount);
    gPolarity[pixel] = polarity;
    gLastEventTime[pixel] = eventTime;

    float3 visual = gVisualBackground == kBackgroundGrey ? kGreyBackground : float3(0.f);
    if (onCount > 0.f) visual = kOnColour;
    else if (offCount > 0.f) visual = kOffColour;
    gVisual.Store(pixel, float4(visual, 1.f));
}
