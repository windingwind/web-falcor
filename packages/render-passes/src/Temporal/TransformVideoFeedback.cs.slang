/**
 * TransformVideoFeedback: the previous output, moved by an authored affine transform and recolored, composited with
 * the live linear-HDR frame, as when a camera films its own monitor. Keyed foreground keeps the live frame on top.
 * See TransformVideoFeedback.ts for the contract; the shared math lives in FeedbackTransform.slang and FrameSampling.slang.
 */
import RenderPasses.Temporal.FrameSampling;
import RenderPasses.Temporal.FeedbackTransform;

/** Key sources; mirror the FeedbackKey enum in TransformVideoFeedback.ts. */
static const uint kKeyNone = 0;
static const uint kKeyMask = 1;
static const uint kKeySubsetMask = 2;
static const uint kKeyLuminance = 3;

/** A coverage matte marks foreground where red exceeds one half, which accepts binary and anti-aliased mattes. */
static const float kMaskForegroundThreshold = 0.5f;
/** SubsetRaster subsetMask code for "subset surface visible"; codes 0 (no subset) and 2 (hidden) are background. */
static const float kSubsetVisibleCode = 1.f;
/** The mask is stored as float: anything within half a step of the code is that code. */
static const float kSubsetCodeTolerance = 0.5f;

cbuffer CB
{
    uint2 gDimensions;
    uint gHistoryValid;   ///< 0 on the first frame after a reset: there is no previous output to feed back.
    float gAmount;        ///< Feedback weight in [0, 1]; 0 copies the live frame.
    uint gComposite;      ///< kFeedbackComposite*.
    uint gEdgeMode;       ///< kFrameEdge*.
    uint gKeyMode;        ///< kKey*.
    float gKeyThreshold;  ///< Luminance at or above which the Luminance key marks foreground.
    FeedbackTransform gTransform;
    FeedbackColor gColor;
};

Texture2D<float4> gSource;
Texture2D<float4> gMask;
Texture2D<float4> gHistory;
RWTexture2D<float4> gDestination;
RWTexture2D<float4> gHistoryTarget;

/** True where the key keeps the live frame on top of the feedback. */
bool isKeyedForeground(uint2 pixel, float3 liveColor)
{
    if (gKeyMode == kKeyMask) return gMask[pixel].r > kMaskForegroundThreshold;
    if (gKeyMode == kKeySubsetMask) return abs(gMask[pixel].r - kSubsetVisibleCode) < kSubsetCodeTolerance;
    if (gKeyMode == kKeyLuminance) return rec709Luminance(liveColor) >= gKeyThreshold;
    return false;
}

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 live = gSource[pixel];
    float4 result = live;
    // Without history, at zero amount and under the key the live texel is copied untouched (bitwise exact).
    if (gHistoryValid != 0 && gAmount > 0.f && !isKeyedForeground(pixel, live.rgb))
    {
        const float2 position = float2(pixel) + 0.5f;
        const float2 previousPosition = feedbackSourcePosition(gTransform, position);
        const float3 previous = sampleFrameBilinear(gHistory, gDimensions, previousPosition, gEdgeMode).rgb;
        const float3 feedback = applyFeedbackColor(gColor, previous);
        // Alpha stays the live alpha: feedback is a color effect and must not change coverage for later compositing.
        result.rgb = compositeFeedback(gComposite, live.rgb, feedback, gAmount);
    }
    gDestination[pixel] = result;
    gHistoryTarget[pixel] = result;
}
