/**
 * Bilinear sampling of a whole-frame texture at a continuous pixel position, with an explicit rule for taps outside
 * the frame. Shared by the Temporal passes that resample frames through authored transforms (feedback, folds).
 *
 * Positions are in pixel units: texel (i, j) covers [i, i + 1) x [j, j + 1) and its centre is at (i + 0.5, j + 0.5).
 *
 * Why manual taps instead of a hardware sampler: RGBA32Float is not filterable in core WebGPU, and the edge rule must
 * give the same result on every backend so that cold and replayed renders stay bitwise equal.
 * The edge codes mirror the FeedbackEdge enum in FeedbackTransform.ts.
 */

/** Outside taps read transparent black. */
static const uint kFrameEdgeBlack = 0;
/** Outside taps repeat the nearest edge texel. */
static const uint kFrameEdgeClamp = 1;
/** Outside taps reflect back into the frame; the edge texel repeats once, as with a mirrored-repeat sampler. */
static const uint kFrameEdgeMirror = 2;
/** Outside taps continue from the opposite side, so the frame tiles. */
static const uint kFrameEdgeWrap = 3;

/** Returned by resolveFrameCoordinate when the Black rule leaves a tap outside the frame. */
static const int kOutsideFrame = -1;

/** Non-negative remainder; `%` truncates towards zero, which would fold negative coordinates the wrong way. */
int positiveModulo(int value, int divisor)
{
    const int remainder = value % divisor;
    return remainder < 0 ? remainder + divisor : remainder;
}

/** Maps one texel coordinate into [0, size) by the edge rule, or returns kOutsideFrame for an outside Black tap. */
int resolveFrameCoordinate(int coordinate, int size, uint edgeMode)
{
    if (coordinate >= 0 && coordinate < size) return coordinate;
    if (edgeMode == kFrameEdgeClamp) return clamp(coordinate, 0, size - 1);
    if (edgeMode == kFrameEdgeWrap) return positiveModulo(coordinate, size);
    if (edgeMode == kFrameEdgeMirror)
    {
        // One period is the frame followed by its reflection: 0 .. size-1, size-1 .. 0.
        const int period = 2 * size;
        const int phase = positiveModulo(coordinate, period);
        return phase < size ? phase : period - 1 - phase;
    }
    return kOutsideFrame;
}

/** One texel fetched under the edge rule. */
float4 loadFrameTexel(Texture2D<float4> frame, uint2 dimensions, int2 texel, uint edgeMode)
{
    const int x = resolveFrameCoordinate(texel.x, int(dimensions.x), edgeMode);
    const int y = resolveFrameCoordinate(texel.y, int(dimensions.y), edgeMode);
    if (x == kOutsideFrame || y == kOutsideFrame) return float4(0.f);
    return frame.Load(int3(x, y, 0));
}

/**
 * Bilinear interpolation of the four texels around `position`. At a texel centre the weights are exactly 0 and 1,
 * so an untransformed frame is reproduced bit for bit.
 */
float4 sampleFrameBilinear(Texture2D<float4> frame, uint2 dimensions, float2 position, uint edgeMode)
{
    // Texel centres sit at half-integer positions: shift by half a texel to find the top-left neighbour.
    const float2 texelSpace = position - 0.5f;
    const float2 topLeftCorner = floor(texelSpace);
    const float2 weight = texelSpace - topLeftCorner;
    const int2 topLeft = int2(topLeftCorner);
    const float4 topLeftValue = loadFrameTexel(frame, dimensions, topLeft, edgeMode);
    const float4 topRightValue = loadFrameTexel(frame, dimensions, topLeft + int2(1, 0), edgeMode);
    const float4 bottomLeftValue = loadFrameTexel(frame, dimensions, topLeft + int2(0, 1), edgeMode);
    const float4 bottomRightValue = loadFrameTexel(frame, dimensions, topLeft + int2(1, 1), edgeMode);
    const float4 top = topLeftValue * (1.f - weight.x) + topRightValue * weight.x;
    const float4 bottom = bottomLeftValue * (1.f - weight.x) + bottomRightValue * weight.x;
    return top * (1.f - weight.y) + bottom * weight.y;
}
