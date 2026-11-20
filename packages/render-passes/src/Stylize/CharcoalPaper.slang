/**
 * CharcoalErasure, paper: the tooth of the drawing paper and how much charcoal it takes at a given pressure.
 * Mirrors paperTooth() and charcoalDeposit() in CharcoalErasureModel.ts. The noise is the pass's own 2D value noise
 * built on the H09 seeded hash (WebFalcor.SeededNoise); it holds no state and reads no clock.
 */
import WebFalcor.SeededNoise;

/** The coarse octave dominates so that grainScale stays the readable cell size; weights sum to one. */
static const float kCoarseToothWeight = 2.f / 3.f;
static const float kFineToothWeight = 1.f / 3.f;
/** Independent H09 streams of the two octaves (mirrors kTooth*Stream in CharcoalErasureModel.ts). */
static const uint kToothCoarseStream = 1u;
static const uint kToothFineStream = 2u;

/** Seeded uniform of a lattice point: the row hash becomes the seed of the column's sample. */
float toothLatticeValue(int column, int row, uint seed, uint stream)
{
    return seededUniform(seededHash(seed, uint(row), stream), uint(column), stream);
}

/** Smooth (smoothstep-weighted bilinear) value noise on the integer lattice; positions are nonnegative. */
float toothValueNoise(float2 position, uint seed, uint stream)
{
    const int2 cell = int2(floor(position));
    const float2 fraction = position - float2(cell);
    const float2 weight = fraction * fraction * (3.f - 2.f * fraction);
    const float topLeft = toothLatticeValue(cell.x, cell.y, seed, stream);
    const float topRight = toothLatticeValue(cell.x + 1, cell.y, seed, stream);
    const float bottomLeft = toothLatticeValue(cell.x, cell.y + 1, seed, stream);
    const float bottomRight = toothLatticeValue(cell.x + 1, cell.y + 1, seed, stream);
    const float top = topLeft + (topRight - topLeft) * weight.x;
    const float bottom = bottomLeft + (bottomRight - bottomLeft) * weight.x;
    return top + (bottom - top) * weight.y;
}

/**
 * Height of the paper's tooth in [0, 1) at a pixel: a coarse octave with cells of grainScale pixels and a fine one at
 * half that size. The tooth is fixed to the screen, like the sheet under a rostrum camera.
 */
float paperTooth(uint2 pixel, float grainScale, uint seed)
{
    const float2 position = (float2(pixel) + 0.5f) / grainScale;
    return kCoarseToothWeight * toothValueNoise(position, seed, kToothCoarseStream)
        + kFineToothWeight * toothValueNoise(2.f * position, seed, kToothFineStream);
}

/**
 * Charcoal density laid down by `pressure` on paper of tooth height `tooth`. Light pressure only catches the peaks of
 * the tooth; zero pressure leaves bare paper and full pressure fills the sheet for any tooth.
 */
float charcoalDeposit(float pressure, float tooth, float grainStrength)
{
    return saturate(pressure * (1.f + grainStrength) - grainStrength * (1.f - tooth));
}
