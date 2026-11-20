/**
 * CharcoalErasure kernel: one redraw (or hold) of the charcoal canvas and the output colour, per pixel.
 * See CharcoalErasureModel.ts for the model; CharcoalCanvasReference there is the CPU reference of this kernel.
 *
 * Canvas contract (HistoryTextureRing attachments, R32Float each):
 *     drawing = density of the current drawing (the last redraw's deposit),
 *     ghost   = density of the imperfectly erased charcoal under it.
 */
import RenderPasses.Stylize.CharcoalPaper;

/** Pressure curves; mirror the PressureCurve enum in CharcoalErasureModel.ts. */
static const uint kCurveLinear = 0;
static const uint kCurveGamma = 1;
static const uint kCurveSigmoid = 2;

/** Rec. 709 luminance weights, as GradientMap. */
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);
/** sRGB transfer function constants (IEC 61966-2-1). */
static const float kSrgbLinearLimit = 0.0031308f;
static const float kSrgbLinearSlope = 12.92f;
static const float kSrgbScale = 1.055f;
static const float kSrgbOffset = 0.055f;
static const float kSrgbExponent = 1.f / 2.4f;
/** 3 x 3 binomial weights [1 2 1]^T [1 2 1] / 16 by distance class: the smallest separable blur. */
static const float kSmudgeCenterWeight = 4.f / 16.f;
static const float kSmudgeEdgeWeight = 2.f / 16.f;
static const float kSmudgeCornerWeight = 1.f / 16.f;

cbuffer CB
{
    uint2 gFrameDim;
    uint gHistoryValid;     ///< 0 on the first frame after a reset: the previous canvas is a clean sheet.
    uint gRedraw;           ///< 1 erases and redraws; 0 holds the previous canvas (redrawInterval > 1).
    float gStrength;        ///< Blend of the charcoal image over the source; 0 copies the source.
    float gPressure;
    uint gPressureCurve;    ///< kCurve*.
    float gContrast;
    float gGrainScale;      ///< Tooth cell size in pixels.
    float gGrainStrength;
    uint gSeed;
    float gErasureEfficiency;
    float gGhostDecay;
    float gSmudge;
    float3 gPaperColour;
    float3 gCharcoalColour;
};

Texture2D<float4> gSource;
Texture2D<float> gPreviousDrawing;
Texture2D<float> gPreviousGhost;
RWTexture2D<float4> gDestination;
RWTexture2D<float> gDrawingTarget;
RWTexture2D<float> gGhostTarget;

/** Perceptual tone: sRGB encoding of the clamped luminance, so mid grey draws as mid-pressure charcoal. */
float charcoalTone(float3 color)
{
    const float luminance = saturate(dot(color, kLuminanceWeights));
    if (luminance <= kSrgbLinearLimit) return kSrgbLinearSlope * luminance;
    return kSrgbScale * pow(luminance, kSrgbExponent) - kSrgbOffset;
}

/** The named pressure curve on darkness; every curve maps 0 to 0 and 1 to 1. */
float pressureCurve(float darkness)
{
    // Exact endpoints without pow(0, c), which shader languages leave loosely specified.
    if (darkness <= 0.f) return 0.f;
    if (darkness >= 1.f) return 1.f;
    if (gPressureCurve == kCurveGamma) return pow(darkness, gContrast);
    if (gPressureCurve == kCurveSigmoid)
    {
        const float dark = pow(darkness, gContrast);
        const float light = pow(1.f - darkness, gContrast);
        return dark / (dark + light);
    }
    return darkness;
}

/** Coverage of two stacked layers of partial charcoal; this form gives exactly 1 under a solid top layer. */
float overDensity(float top, float bottom)
{
    return top + bottom * (1.f - top);
}

float previousGhost(int2 pixel)
{
    const int2 clamped = clamp(pixel, int2(0), int2(gFrameDim) - 1);
    return gPreviousGhost[uint2(clamped)];
}

/** The previous ghost with `smudge` of the 3 x 3 binomial blur mixed in; edges clamp. */
float smudgedGhost(uint2 pixel)
{
    const int2 center = int2(pixel);
    const float centerGhost = previousGhost(center);
    if (gSmudge == 0.f) return centerGhost;
    const float edges = previousGhost(center + int2(-1, 0)) + previousGhost(center + int2(1, 0))
        + previousGhost(center + int2(0, -1)) + previousGhost(center + int2(0, 1));
    const float corners = previousGhost(center + int2(-1, -1)) + previousGhost(center + int2(1, -1))
        + previousGhost(center + int2(-1, 1)) + previousGhost(center + int2(1, 1));
    const float blurred = kSmudgeCenterWeight * centerGhost + kSmudgeEdgeWeight * edges + kSmudgeCornerWeight * corners;
    return centerGhost + (blurred - centerGhost) * gSmudge;
}

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gSource[pixel];

    float drawing = 0.f;
    float ghost = 0.f;
    if (gHistoryValid != 0 && gRedraw == 0)
    {
        // Held frame: the photographed drawing stays as it was, without erasure or decay.
        drawing = gPreviousDrawing[pixel];
        ghost = gPreviousGhost[pixel];
    }
    else
    {
        const float pressure = saturate(gPressure * pressureCurve(1.f - charcoalTone(source.rgb)));
        drawing = charcoalDeposit(pressure, paperTooth(pixel, gGrainScale, gSeed), gGrainStrength);
        if (gHistoryValid != 0)
        {
            // What left the drawing is erased imperfectly and stacked on the aged, smudged older ghosts.
            const float erased = max(gPreviousDrawing[pixel] - drawing, 0.f);
            const float agedGhost = (1.f - gGhostDecay) * smudgedGhost(pixel);
            ghost = overDensity(agedGhost, (1.f - gErasureEfficiency) * erased);
        }
    }
    gDrawingTarget[pixel] = drawing;
    gGhostTarget[pixel] = ghost;

    float4 result = source;
    // At zero strength the source is copied untouched (bitwise exact); alpha always stays the source's coverage.
    if (gStrength > 0.f)
    {
        const float3 charcoal = lerp(gPaperColour, gCharcoalColour, overDensity(drawing, ghost));
        // Weighted sum rather than lerp: at strength 1 the output is the canvas colour exactly, so held frames repeat
        // bit for bit whatever the current source is.
        result.rgb = charcoal * gStrength + source.rgb * (1.f - gStrength);
    }
    gDestination[pixel] = result;
}
