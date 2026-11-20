/**
 * PaintCanvasAdvection kernel: one semi-Lagrangian advection step of the paint canvas, re-injection of the current
 * colour, and the output colour, per pixel. See PaintCanvasAdvectionModel.ts for the model; PaintCanvasReference there
 * is the CPU reference of this kernel.
 *
 * Canvas contract (HistoryTextureRing attachment, RGBA32Float):
 *     rgb = paint colour (linear),
 *     a   = speed |v| in pixels per frame of the pixel when the paint was laid down (read by the disocclusion term).
 */
import WebFalcor.SeededNoise;

/** Boundary rules; mirror the CanvasBoundary enum in PaintCanvasAdvectionModel.ts. */
static const uint kBoundaryClamp = 0;
static const uint kBoundaryReinject = 1;
/** H09 stream of the bristle noise (mirrors kStrokeStream in PaintCanvasAdvectionModel.ts). */
static const uint kStrokeStream = 1u;

cbuffer CB
{
    uint2 gFrameDim;
    uint2 gFlowDim;                 ///< Size of the control flow texture (any size; sampled nearest by UV).
    uint gHistoryValid;             ///< 0 on the first frame after a reset: the canvas is painted from the frame as is.
    uint gHasMotion;                ///< 1 when `mvec` is connected.
    uint gHasFlow;                  ///< 1 when `flow` is connected.
    uint gBoundary;                 ///< kBoundary*.
    float gStrength;                ///< Blend of the paint over the source; 0 copies the source.
    float gStepScale;
    float gFlowWeight;
    float gInjectionRate;
    float gMotionInjection;
    float gDisocclusionInjection;
    float gStrokeJitter;
    float gStrokeWidth;
    uint gSeed;
};

Texture2D<float4> gSource;
Texture2D<float4> gMotion;          ///< G-buffer mvec: previous minus current position in UV units.
Texture2D<float4> gFlow;            ///< Control flow: forward paint velocity in UV units per frame.
Texture2D<float4> gPreviousCanvas;
RWTexture2D<float4> gDestination;
RWTexture2D<float4> gCanvasTarget;

/** Forward velocity in pixels per frame: the negated motion vector plus the weighted control flow. */
float2 paintVelocity(uint2 pixel)
{
    const float2 frameDim = float2(gFrameDim);
    float2 velocity = float2(0.f);
    if (gHasMotion != 0) velocity -= gMotion[pixel].xy * frameDim;
    if (gHasFlow != 0)
    {
        // Nearest texel by UV, so a control field of any size covers the frame.
        const float2 uv = (float2(pixel) + 0.5f) / frameDim;
        const uint2 flowPixel = min(uint2(uv * float2(gFlowDim)), gFlowDim - 1);
        velocity += gFlowWeight * gFlow[flowPixel].xy * frameDim;
    }
    return velocity;
}

/**
 * Bristle factor 1 +- strokeJitter: seeded value noise across the motion direction, constant along a stroke, so
 * neighbouring bristle lines advect by different lengths and the smear reads as brush strokes.
 */
float strokeFactor(uint2 pixel, float2 velocity, float speed)
{
    if (gStrokeJitter == 0.f || speed == 0.f) return 1.f;
    const float2 across = float2(-velocity.y, velocity.x) / speed;
    const float position = dot(float2(pixel) + 0.5f, across) / gStrokeWidth;
    return 1.f + gStrokeJitter * (2.f * seededValueNoise1D(position, gSeed, kStrokeStream) - 1.f);
}

float4 previousCanvas(int2 texel)
{
    const int2 clamped = clamp(texel, int2(0), int2(gFrameDim) - 1);
    return gPreviousCanvas[uint2(clamped)];
}

/**
 * Bilinear read of the previous canvas at texel coordinates (texel centres on integers), edges clamped. Explicit loads
 * rather than a sampler: the weights are the same on every GPU and an integer position returns the texel exactly.
 */
float4 sampleCanvas(float2 position)
{
    const float2 corner = floor(position);
    const float2 fraction = position - corner;
    const int2 texel = int2(corner);
    const float4 topLeft = previousCanvas(texel);
    const float4 topRight = previousCanvas(texel + int2(1, 0));
    const float4 bottomLeft = previousCanvas(texel + int2(0, 1));
    const float4 bottomRight = previousCanvas(texel + int2(1, 1));
    const float4 upper = topLeft + (topRight - topLeft) * fraction.x;
    const float4 lower = bottomLeft + (bottomRight - bottomLeft) * fraction.x;
    return upper + (lower - upper) * fraction.y;
}

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gSource[pixel];

    const float2 velocity = paintVelocity(pixel);
    const float speed = length(velocity);
    const float2 displacement = gStepScale * strokeFactor(pixel, velocity, speed) * velocity;
    // Semi-Lagrangian step: the paint arriving here was at the pixel centre minus one frame's displacement.
    const float2 sourcePosition = float2(pixel) + 0.5f - displacement;
    const bool offCanvas = any(sourcePosition < 0.f) || any(sourcePosition > float2(gFrameDim));
    const float4 arriving = sampleCanvas(sourcePosition - 0.5f);

    // Paint is unreliable when it travelled far or was laid down by a surface moving at another speed (disocclusion).
    float share = saturate(gInjectionRate + gMotionInjection * length(displacement)
        + gDisocclusionInjection * abs(speed - arriving.a));
    if (gHistoryValid == 0 || (offCanvas && gBoundary == kBoundaryReinject)) share = 1.f;
    // Exact at both ends: share 0 keeps the advected paint, share 1 repaints from the source.
    const float3 paint = share >= 1.f ? source.rgb : arriving.rgb + (source.rgb - arriving.rgb) * share;
    gCanvasTarget[pixel] = float4(paint, speed);

    float4 result = source;
    // At zero strength the source is copied untouched (bitwise exact); alpha always stays the source's coverage.
    if (gStrength > 0.f) result.rgb = paint * gStrength + source.rgb * (1.f - gStrength);
    gDestination[pixel] = result;
}
