/**
 * Sensor noise model shared by SensorNoise.cs.slang and the model tests: a repeatable Gaussian approximation to
 * signal-dependent camera noise. Per pixel and channel the noise is
 *     n = sqrt(readNoise^2 + shotNoise * max(signal, 0)) * lerp(shared, independent, chroma),
 * where `shared` is one standard-normal draw for all three channels (luminance noise) and `independent` holds one draw
 * per channel (chroma noise). The variance term is the usual Poisson-Gaussian sensor model in normalized intensity:
 * read noise is signal-independent, shot noise grows linearly with the signal.
 *
 * Every draw is a pure function of a 32-bit seed (no state), so frames are repeatable and independent of run order.
 * SensorNoiseModel.ts mirrors this file on the CPU (statistics reference) and documents the realised variance.
 *
 * Bit-identity: SensorNoise must keep its pre-refactor output bits, so every expression below keeps the operation
 * order and constants of the original kernel (tests/gpu/suites/sensor-noise-bit-identity.gpu.test.ts). Do not
 * "simplify" the arithmetic here without accepting a change of every SensorNoise image.
 */

// Multipliers of the xor-shift-multiply integer finalizer (the xxHash32 primes PRIME32_2 and PRIME32_3, in the shape of
// MurmurHash3's fmix32 without its last xor-shift); they spread neighbouring seeds over the whole 32-bit range.
static const uint kHashMultiplierA = 2246822519u;
static const uint kHashMultiplierB = 3266489917u;
// A float32 mantissa holds 24 bits: the top 24 hash bits plus one half, times 2^-24, give a uniform value in (0, 1].
// Above 2^23 the half rounds to even, so the largest bucket rounds up to exactly 1 (log(1) = 0 is harmless below).
static const uint kUniformShift = 8u;
static const float kUniformScale = 1.f / 16777216.f;
// Keeps log() of the first Box-Muller uniform finite; caps a draw's magnitude at sqrt(-2 ln 1e-7), about 5.68 sigma.
static const float kMinimumBoxMullerUniform = 1e-7f;
// The second Box-Muller uniform hashes a seed this far away (a prime) from the first one.
static const uint kBoxMullerSeedOffset = 104729u;
static const float kTwoPi = 6.2831853f;

// Seed offsets (primes) of the per-channel chroma draws relative to the shared luminance draw of a pixel.
static const uint kChromaSeedOffsetR = 31u;
static const uint kChromaSeedOffsetG = 71u;
static const uint kChromaSeedOffsetB = 101u;
// Spreads consecutive frame seeds apart in the pixel-seed space (a prime).
static const uint kFrameSeedStride = 26699u;

// Rec. 709 luminance weights: the residual's diagnostic variance is the luminance of the per-channel variance.
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);

/** One noise sample of a pixel: the noise added to the signal and the per-channel variance it was scaled for. */
struct SensorNoiseSample
{
    float3 noise;    ///< Signed noise to add to the linear signal.
    float3 variance; ///< readNoise^2 + shotNoise * max(signal, 0), per channel.
};

/** Uniform value in (0, 1] hashed from a seed (2^24 buckets). */
float sensorNoiseUniform(uint value)
{
    value = (value ^ (value >> 16)) * kHashMultiplierA;
    value = (value ^ (value >> 13)) * kHashMultiplierB;
    return (float(value >> kUniformShift) + 0.5f) * kUniformScale;
}

/** Standard-normal value from a seed (Box-Muller, cosine branch). */
float sensorNoiseGaussian(uint value)
{
    const float first = max(sensorNoiseUniform(value), kMinimumBoxMullerUniform);
    const float second = sensorNoiseUniform(value + kBoxMullerSeedOffset);
    return sqrt(-2.f * log(first)) * cos(kTwoPi * second);
}

/**
 * Seed of a pixel's draws: the row-major pixel index plus the frame seed spread by kFrameSeedStride (uint arithmetic
 * wraps). Pixels kChromaSeedOffset* apart in index share draws between channels; see SensorNoiseModel.ts.
 */
uint sensorNoisePixelSeed(uint2 pixel, uint frameWidth, uint frameSeed)
{
    return pixel.x + pixel.y * frameWidth + frameSeed * kFrameSeedStride;
}

/** Per-channel noise variance of a linear signal; negative signal counts as zero for the shot term. */
float3 sensorNoiseVariance(float3 signal, float readNoise, float shotNoise)
{
    return readNoise * readNoise + shotNoise * max(signal, float3(0.f));
}

/**
 * The noise of one pixel. `chroma` in [0, 1] blends the shared luminance draw (0) towards independent per-channel
 * draws (1); the caller clamps it.
 */
SensorNoiseSample sampleSensorNoise(float3 signal, uint pixelSeed, float readNoise, float shotNoise, float chroma)
{
    const float shared = sensorNoiseGaussian(pixelSeed);
    const float3 independent = float3(
        sensorNoiseGaussian(pixelSeed + kChromaSeedOffsetR),
        sensorNoiseGaussian(pixelSeed + kChromaSeedOffsetG),
        sensorNoiseGaussian(pixelSeed + kChromaSeedOffsetB));
    SensorNoiseSample result;
    result.variance = sensorNoiseVariance(signal, readNoise, shotNoise);
    result.noise = sqrt(result.variance) * lerp(float3(shared), independent, chroma);
    return result;
}

/** The noisy signal; a sensor cannot read below zero, so the sum is clamped there. */
float3 applySensorNoise(float3 signal, float3 noise)
{
    return max(float3(0.f), signal + noise);
}

/** Luminance of a per-channel variance: the diagnostic the SensorNoise residual stores in alpha. */
float sensorNoiseLuminanceVariance(float3 variance)
{
    return dot(variance, kLuminanceWeights);
}
