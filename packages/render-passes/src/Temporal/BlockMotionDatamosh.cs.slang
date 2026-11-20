/**
 * Second BlockMotionDatamosh dispatch (see BlockMotionDatamosh.ts): one thread per output pixel.
 * Motion compensation of the previous OUTPUT by the block motion field, so prediction errors persist like a P-frame
 * chain whose I-frame was deleted. I-frames and intra-refreshed blocks copy the new source exactly.
 * Original implementation of the public block motion-compensation concept; no codec source is adapted.
 */
import RenderPasses.Temporal.BlockMotionField;

cbuffer CB
{
    uint2 gFrameDim;     ///< Output size in pixels.
    uint gBlockSize;     ///< Block edge length in pixels (the grid of gBlockMotion).
    uint gIntraFrame;    ///< Non-zero on an I-frame: every pixel copies the source exactly.
    float gResidual;     ///< Share of the new frame added to the prediction: 0 pure mosh, 1 clean source.
};

Texture2D<float4> gSource;           ///< New frame, linear HDR.
Texture2D<float4> gReference;        ///< Previous output (reference picture); a placeholder on an I-frame.
Texture2D<float4> gBlockMotion;      ///< This frame's block field (layout in BlockMotionField.slang).
RWTexture2D<float4> gDestination;    ///< Pass output.
RWTexture2D<float4> gNextReference;  ///< History ring writer: the reference picture of the next frame.

/**
 * Reference texel with edge replication. Codecs with unrestricted motion vectors pad the reference picture by
 * repeating its border, so motion that points outside the image smears the edge instead of reading black.
 */
float4 loadReference(int2 texel)
{
    return gReference[clamp(texel, int2(0), int2(gFrameDim) - 1)];
}

/**
 * Motion-compensated prediction of one pixel. Full-pixel motion copies a reference texel bit for bit; sub-pixel motion
 * is bilinearly interpolated from the four surrounding texels, standing in for a codec's half/quarter-pel filter.
 */
float4 predictFromReference(uint2 pixel, float2 motionPixels)
{
    // Clamping in float first keeps the integer conversion in range for arbitrarily large motion vectors.
    const float2 position = clamp(float2(pixel) + motionPixels, float2(0.f), float2(gFrameDim - 1));
    const float2 basePosition = floor(position);
    const float2 fraction = position - basePosition;
    const int2 texel = int2(basePosition);
    if (all(fraction == 0.f)) return loadReference(texel);
    const float4 upper = lerp(loadReference(texel), loadReference(texel + int2(1, 0)), fraction.x);
    const float4 lower = lerp(loadReference(texel + int2(0, 1)), loadReference(texel + int2(1, 1)), fraction.x);
    return lerp(upper, lower, fraction.y);
}

/**
 * Adds the share `residual` of the new frame to the prediction. Both endpoints return an input unchanged, so
 * residual 0 is a bit-exact mosh and residual 1 a bit-exact copy of the source (a lerp could round at either end).
 */
float3 addResidual(float3 prediction, float3 source, float residual)
{
    if (residual <= 0.f) return prediction;
    if (residual >= 1.f) return source;
    return lerp(prediction, source, residual);
}

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gFrameDim)) return;

    const float4 source = gSource[pixel];
    float3 color = source.rgb;
    if (gIntraFrame == 0)
    {
        const float4 block = gBlockMotion[blockOfPixel(pixel, gBlockSize)];
        if (!isIntraRefreshed(block))
        {
            const float4 prediction = predictFromReference(pixel, decodeBlockMotion(block));
            color = addResidual(prediction.rgb, source.rgb, gResidual);
        }
    }

    // Alpha is coverage for later compositing: it follows the new frame, only colour is moshed.
    const float4 result = float4(color, source.a);
    gDestination[pixel] = result;
    gNextReference[pixel] = result;
}
