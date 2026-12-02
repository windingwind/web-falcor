// WebGPU implementation of Falcor's directed conversion to binary16.
// A bit calculation keeps the discarded bits available even when native f16
// packing or a round-trip float comparison loses them during optimization.

uint f32tof16_directed(float value, bool roundUp)
{
    const uint bits = asuint(value);
    const uint sign = (bits >> 16) & 0x8000u;
    const uint exponent = (bits >> 23) & 0xffu;
    const uint fraction = bits & 0x7fffffu;
    if (exponent == 0xffu)
        return sign | (fraction == 0u ? 0x7c00u : 0x7e00u);

    uint magnitude;
    bool discarded;
    if (exponent < 103u)
    {
        // Values smaller than the least binary16 subnormal round toward zero.
        magnitude = 0u;
        discarded = (bits & 0x7fffffffu) != 0u;
    }
    else if (exponent < 113u)
    {
        const uint significand = 0x800000u | fraction;
        const uint shift = 126u - exponent;
        magnitude = significand >> shift;
        discarded = (significand & ((1u << shift) - 1u)) != 0u;
    }
    else if (exponent < 143u)
    {
        magnitude = ((exponent - 112u) << 10) | (fraction >> 13);
        discarded = (fraction & 0x1fffu) != 0u;
    }
    else
    {
        // The next magnitude after the maximum finite half is infinity.
        magnitude = 0x7bffu;
        discarded = true;
    }
    if (discarded && ((sign == 0u) == roundUp))
        magnitude++;
    return sign | magnitude;
}

uint f32tof16_roundDown(float value)
{
    return f32tof16_directed(value, false);
}

uint f32tof16_roundUp(float value)
{
    return f32tof16_directed(value, true);
}
