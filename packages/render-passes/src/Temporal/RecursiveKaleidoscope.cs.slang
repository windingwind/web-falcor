/**
 * RecursiveKaleidoscope: the live frame folded into N-fold mirror symmetry, optionally composited with the transformed,
 * recolored previous output so the symmetric space evolves. See RecursiveKaleidoscope.ts for the contract; the shared
 * math lives in KaleidoscopeFold.slang, FeedbackTransform.slang and FrameSampling.slang.
 */
import RenderPasses.Temporal.FrameSampling;
import RenderPasses.Temporal.FeedbackTransform;
import RenderPasses.Temporal.KaleidoscopeFold;

cbuffer CB
{
    uint2 gDimensions;
    uint gFoldEnabled;       ///< 0 copies src unchanged.
    uint gHistoryValid;      ///< 1 when gHistory holds the previous output (feedback on, not the first frame after a reset).
    uint gWriteHistory;      ///< 1 when gHistoryTarget is the ring's write slot; stateless frames bind a placeholder.
    float gFeedbackAmount;   ///< Feedback weight in [0, 1].
    uint gFeedbackComposite; ///< kFeedbackComposite*.
    uint gEdgeMode;          ///< kFrameEdge*, for both the live and the previous frame.
    KaleidoscopeFold gFold;
    FeedbackTransform gFeedbackTransform;
    FeedbackColor gFeedbackColor;
};

Texture2D<float4> gSource;
Texture2D<float4> gHistory;
RWTexture2D<float4> gDestination;
RWTexture2D<float4> gHistoryTarget;

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    float4 result = gSource[pixel];
    if (gFoldEnabled != 0)
    {
        // Everything is evaluated at the folded position and nothing after it depends on the pixel, so the output is
        // exactly symmetric even while the feedback rotates or drifts. Alpha travels with the folded color.
        const float2 foldedPosition = foldIntoWedge(gFold, float2(pixel) + 0.5f);
        result = sampleFrameBilinear(gSource, gDimensions, foldedPosition, gEdgeMode);
        if (gHistoryValid != 0 && gFeedbackAmount > 0.f)
        {
            const float2 previousPosition = feedbackSourcePosition(gFeedbackTransform, foldedPosition);
            const float3 previous = sampleFrameBilinear(gHistory, gDimensions, previousPosition, gEdgeMode).rgb;
            const float3 feedback = applyFeedbackColor(gFeedbackColor, previous);
            result.rgb = compositeFeedback(gFeedbackComposite, result.rgb, feedback, gFeedbackAmount);
        }
    }
    gDestination[pixel] = result;
    if (gWriteHistory != 0) gHistoryTarget[pixel] = result;
}
