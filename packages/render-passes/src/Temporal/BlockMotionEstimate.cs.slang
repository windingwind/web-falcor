/**
 * First BlockMotionDatamosh dispatch (see BlockMotionDatamosh.ts): one thread per codec-style block.
 * The thread reduces the new frame's per-pixel motion vectors to one quantised block motion, or re-applies the held
 * block motion of the previous frame, and draws the block's seeded intra-refresh decision.
 * Original implementation of the public block motion-compensation concept; no codec source is adapted.
 */
import WebFalcor.SeededNoise;
import RenderPasses.Temporal.BlockMotionField;

cbuffer CB
{
    uint2 gFrameDim;             ///< Output size in pixels (equal to the motion-vector size).
    uint2 gBlockGridDim;         ///< Blocks along x and y, partial edge blocks included.
    uint gBlockSize;             ///< Block edge length in pixels.
    float gMotionStepsPerPixel;  ///< Quantisation steps per pixel: 1 full-pixel, 2 half-pixel, 4 quarter-pixel.
    uint gReuseHeldMotion;       ///< Non-zero: copy the held field's motion instead of estimating a new one.
    float gRefreshProbability;   ///< Chance in [0, 1] that a block is intra-refreshed this frame.
    uint gRefreshFrameSeed;      ///< seededHash(seed, frameIndex, refresh stream), computed on the host.
};

Texture2D<float4> gMotionVectors;    ///< Falcor mvec: previous minus current position in UV units (xy).
Texture2D<float4> gHeldBlockMotion;  ///< Previous frame's block field; a placeholder when gReuseHeldMotion is 0.
RWTexture2D<float4> gBlockMotion;    ///< This frame's block field (layout in BlockMotionField.slang).

/**
 * Mean motion of the block's pixels, in pixels. One thread sums the block in a fixed order, so the result is
 * bitwise repeatable. Partial edge blocks average only the pixels inside the image.
 */
float2 meanBlockMotion(uint2 block)
{
    const uint2 firstPixel = block * gBlockSize;
    const uint2 endPixel = min(firstPixel + gBlockSize, gFrameDim);
    float2 sum = float2(0.f);
    for (uint y = firstPixel.y; y < endPixel.y; y++)
    {
        for (uint x = firstPixel.x; x < endPixel.x; x++) sum += gMotionVectors[uint2(x, y)].xy;
    }
    const uint2 extent = endPixel - firstPixel;
    const float pixelCount = float(extent.x * extent.y);
    // A UV unit spans the whole frame along its axis, so scaling by the frame size converts UV offsets to pixels.
    return sum / pixelCount * float2(gFrameDim);
}

/**
 * Rounds one motion component to the nearest quantisation step. Halves round away from zero so that opposite motions
 * quantise symmetrically (floor(x + 0.5) alone would treat left and right motion differently).
 */
float quantiseComponent(float motionPixels)
{
    const float magnitude = floor(abs(motionPixels) * gMotionStepsPerPixel + 0.5f) / gMotionStepsPerPixel;
    return motionPixels < 0.f ? -magnitude : magnitude;
}

[numthreads(8, 8, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 block = thread.xy;
    if (any(block >= gBlockGridDim)) return;

    float2 motion;
    if (gReuseHeldMotion != 0)
    {
        // Motion hold: the same P-frame motion is applied again, the classic datamosh "bloom" smear.
        motion = decodeBlockMotion(gHeldBlockMotion[block]);
    }
    else
    {
        const float2 meanMotion = meanBlockMotion(block);
        motion = float2(quantiseComponent(meanMotion.x), quantiseComponent(meanMotion.y));
    }

    // Row-major block index: the documented address of the refresh draw, reproducible on the host.
    const uint blockIndex = block.y * gBlockGridDim.x + block.x;
    const bool intraRefreshed = seededUniform(gRefreshFrameSeed, blockIndex) < gRefreshProbability;
    gBlockMotion[block] = encodeBlockMotion(motion, intraRefreshed);
}
