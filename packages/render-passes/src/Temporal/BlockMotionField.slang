/**
 * Block motion field shared by the two BlockMotionDatamosh dispatches: BlockMotionEstimate.cs.slang writes it,
 * BlockMotionDatamosh.cs.slang reads it. One texel describes one codec-style block of the output:
 *   xy = quantised block motion in pixels. It points from the block's pixels to where their content was in the previous
 *        frame, which is both the direction of a P-frame motion vector into its reference picture and the direction of
 *        Falcor's mvec (previous minus current position).
 *   z  = intra-refresh flag: non-zero when the block copies the new source this frame instead of being predicted.
 *   w  = unused, always 0.
 * Blocks are aligned to the top-left pixel; blocks on the right and bottom edges may be partial.
 */

// Value stored in z for an intra-refreshed block (any non-zero value reads as refreshed).
static const float kIntraRefreshedFlag = 1.f;

/** The block that owns a pixel. */
uint2 blockOfPixel(uint2 pixel, uint blockSize)
{
    return pixel / blockSize;
}

/** Packs one block's quantised motion and its refresh decision into a field texel. */
float4 encodeBlockMotion(float2 motionPixels, bool intraRefreshed)
{
    return float4(motionPixels, intraRefreshed ? kIntraRefreshedFlag : 0.f, 0.f);
}

/** Quantised motion of a block, in pixels. */
float2 decodeBlockMotion(float4 texel)
{
    return texel.xy;
}

/** True when the block copies the new source this frame. */
bool isIntraRefreshed(float4 texel)
{
    return texel.z != 0.f;
}
