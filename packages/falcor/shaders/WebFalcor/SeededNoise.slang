/**
 * Counter-based seeded samples matching Utils/Sampling/SeededNoise.ts.
 * Original implementation of the PCG RXS-M-XS permutation; algorithm reference:
 * Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020.
 * No state or wall-clock input is hidden in this module.
 */

// PCG permutation parameters; unsigned multiplication deliberately wraps.
static const uint kSeededPcgMultiplier = 747796405u;
static const uint kSeededPcgIncrement = 2891336453u;
static const uint kSeededPcgOutputMultiplier = 277803737u;
// Fixed bit positions in the PCG RXS-M-XS permutation.
static const uint kSeededPcgStateShift = 28u;
static const uint kSeededPcgMinimumShift = 4u;
static const uint kSeededPcgOutputShift = 22u;
// High 24 bits fit exactly into an IEEE-754 shader float's significand.
static const uint kSeededUniformDiscardBits = 8u;
static const float kSeededUnitFloatScale = 1.f / 16777216.f;

/** Internal uint32 permutation, with no cross-invocation state. */
uint seededPcgHash(uint value)
{
    uint state = value * kSeededPcgMultiplier + kSeededPcgIncrement;
    uint shift = (state >> kSeededPcgStateShift) + kSeededPcgMinimumShift;
    uint word = ((state >> shift) ^ state) * kSeededPcgOutputMultiplier;
    return (word >> kSeededPcgOutputShift) ^ word;
}

/** Sample addressed by seed, index and stream; matches seededHash in TypeScript. */
uint seededHash(uint seed, uint index, uint stream = 0u)
{
    return seededPcgHash(seed ^ seededPcgHash(index ^ seededPcgHash(stream)));
}

/** Exact [0,1) float sample from the high 24 bits of the counter hash. */
float seededUniform(uint seed, uint index, uint stream = 0u)
{
    return float(seededHash(seed, index, stream) >> kSeededUniformDiscardBits) * kSeededUnitFloatScale;
}

/**
 * Cubic value noise. Caller must provide a finite position within +/-2^20;
 * this is the same validated input domain as the host utility.
 */
float seededValueNoise1D(float position, uint seed, uint stream = 0u)
{
    int lattice = int(floor(position));
    float fraction = position - float(lattice);
    float weight = fraction * fraction * (3.f - 2.f * fraction);
    float start = seededUniform(seed, uint(lattice), stream);
    float end = seededUniform(seed, uint(lattice + 1), stream);
    return start + (end - start) * weight;
}
