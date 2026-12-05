__exported import Utils.Sampling.SampleGeneratorInterface;
import Utils.Math.HashUtils;
#include "WebFalcor/Overrides/Utils/Sampling/SobolDirections.slangh"

// Apply a seeded triangular integer permutation from the most significant
// Sobol digit down. Each output prefix depends only on the matching input
// prefix, preserving the net's elementary intervals. See Burley, 2020.
uint nestedScramble(uint word, uint seed)
{
    uint digits = reversebits(word);
    digits += seed;
    digits ^= digits * 0x3d20adeau;
    digits *= (seed >> 16) | 1u;
    digits ^= digits * 0x05526c56u;
    digits ^= digits * 0x53a22864u;
    return reversebits(digits);
}

export struct SobolSampleGenerator : ISampleGenerator
{
    struct Padded
    {
        SobolSampleGenerator internal;
        uint _pad;
    };

    uint sampleIndex;
    uint pixelSeed;
    uint dimension;

    __init(uint2 pixel, uint sampleNumber)
    {
        // PathTracer's frame/fixed seed advances the index in a progressive
        // sequence. The per-pixel scramble is constant over those indices.
        sampleIndex = sampleNumber;
        pixelSeed = jenkinsHash(jenkinsHash(pixel.x) ^ pixel.y);
        dimension = 0u;
    }

    // Adaptive pixels may use any prefix length in each frame. Shuffle the
    // pixel scramble between frames so a short prefix cannot stay in a
    // fixed output stratum. Fixed-SPP paths retain the progressive index.
    [mutating]
    void scrambleFrame(uint frame)
    {
        pixelSeed = jenkinsHash(pixelSeed ^ jenkinsHash(frame));
    }

    [mutating]
    uint next()
    {
        uint axis = dimension & 63u;
        uint block = dimension >> 6u;
        // The nested permutation shuffles each aligned power-of-two index
        // interval independently. A digital shift would leave repeated axes
        // coupled across blocks because Sobol index evaluation is linear.
        uint index = block == 0u ? sampleIndex : nestedScramble(sampleIndex, jenkinsHash(pixelSeed ^ block));
        uint remaining = index ^ (index >> 1u);
        uint word = 0u;
        while (remaining != 0u)
        {
            uint bit = uint(firstbitlow(remaining));
            word ^= kSobolDirections[axis][bit];
            remaining &= remaining - 1u;
        }

        uint seed = jenkinsHash(pixelSeed ^ jenkinsHash(dimension));
        dimension++;
        return nestedScramble(word, seed);
    }
};
