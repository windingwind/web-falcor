/**
 * Sensor noise model of the SensorNoise pass: its settings, how they resolve to the kernel's constants, and a CPU
 * reference of SensorNoiseModel.slang for tests and for callers that need the noise statistics.
 *
 * The model (see SensorNoiseModel.slang) adds to every linear channel
 *     n = sigma * lerp(shared, independent, chroma),   sigma^2 = readNoise^2 + shotNoise * max(signal, 0),
 * with one standard-normal `shared` draw per pixel and one `independent` draw per channel. Because the two draws are
 * blended linearly rather than in quadrature, the realised variance of n is
 *     sigma^2 * ((1 - chroma)^2 + chroma^2),
 * which equals sigma^2 only at chroma 0 or 1 (0.58 sigma^2 at the default 0.3, 0.5 sigma^2 at 0.5). The residual's
 * diagnostic alpha reports the nominal luminance of sigma^2. Both are kept as they are: SensorNoise outputs stay bit
 * identical to the pre-refactor pass, and realisedVariance() gives tests and callers the true figure.
 *
 * Draws are hashed from seed = pixel index + frameSeed * kFrameSeedStride, and a pixel's channel draws use seed + 31,
 * + 71 and + 101. Pixels 31, 71 or 101 apart in row-major index therefore reuse each other's draws in another role
 * (e.g. the red chroma draw of pixel i is the shared draw of pixel i + 31): the noise field is not fully independent
 * between such pixels. A known limit of the original kernel, kept for bit identity.
 *
 * The CPU reference reproduces the integer hash and the uniform values bit for bit; the Gaussian draws use float64
 * log, sqrt and cos, so they match the GPU's float32 transcendentals to about 1e-5, not bitwise.
 */

// Mirrors the hash constants of SensorNoiseModel.slang (xxHash32 primes in a fmix32-shaped finalizer).
const kHashMultiplierA = 2246822519;
const kHashMultiplierB = 3266489917;
// The top 24 hash bits feed a float32 mantissa; values are scaled by 2^-24.
const kUniformShift = 8;
const kUniformScale = 1 / 16777216;
// float32 values of the kernel's literals 1e-7f and 6.2831853f, so the reference rounds like the GPU.
const kMinimumBoxMullerUniform = Math.fround(1e-7);
const kTwoPi = Math.fround(6.2831853);
// Seed offsets and strides of SensorNoiseModel.slang (primes).
const kBoxMullerSeedOffset = 104729;
const kChromaSeedOffsets: readonly [number, number, number] = [31, 71, 101];
const kFrameSeedStride = 26699;
// SensorNoise steps its frame seed by this prime per frame of `time * fps`, so consecutive frames get unrelated draws.
const kFrameSeedStep = 7919;
// Rec. 709 luminance weights, as in SensorNoiseModel.slang.
const kLuminanceWeights: readonly [number, number, number] = [0.2126, 0.7152, 0.0722];

/** An RGB triple of linear signal, noise or variance. */
export type SensorNoiseRgb = readonly [number, number, number];

/** SensorNoise's properties: noise levels in normalized sensor intensity and the explicit sampling clock. */
export interface SensorNoiseSettings {
    /** Standard deviation of the signal-independent read noise; negative values act as 0. */
    readonly readNoise: number;
    /** Shot-noise gain: variance added per unit of linear signal; negative values act as 0. */
    readonly shotNoise: number;
    /** Share of per-channel (chroma) noise against shared luminance noise, clamped to [0, 1]. */
    readonly chroma: number;
    /** Base seed; the frame seed adds kFrameSeedStep per frame. */
    readonly seed: number;
    /** Time in seconds that selects the noise frame together with fps. */
    readonly time: number;
    /** Frames per second of the noise clock: the noise changes every 1 / fps seconds. */
    readonly fps: number;
}

/** SensorNoise's defaults: a mild, clean-sensor look (unchanged since the pass was added). */
export const kSensorNoiseDefaults: SensorNoiseSettings = Object.freeze({
    readNoise: 0.015,
    shotNoise: 0.005,
    chroma: 0.3,
    seed: 23,
    time: 0,
    fps: 24,
});

/** The kernel constants of one frame (SensorNoise.cs.slang's CB). */
export interface ResolvedSensorNoise {
    readonly readNoise: number;
    readonly shotNoise: number;
    readonly chroma: number;
    /** Unsigned 32-bit seed of the frame. */
    readonly frameSeed: number;
}

/** One pixel's noise: the noise added to the signal and the per-channel variance it was scaled for. */
export interface SensorNoiseSample {
    readonly noise: SensorNoiseRgb;
    readonly variance: SensorNoiseRgb;
}

/**
 * Clamps the settings to the model's domain and derives the frame seed: frame round(time * fps), stepped by
 * kFrameSeedStep and wrapped to uint32 (fractional seeds truncate, negative ones wrap).
 */
export function resolveSensorNoise(settings: SensorNoiseSettings): ResolvedSensorNoise {
    return {
        readNoise: Math.max(0, settings.readNoise),
        shotNoise: Math.max(0, settings.shotNoise),
        chroma: Math.min(Math.max(settings.chroma, 0), 1),
        frameSeed: (settings.seed + Math.round(settings.time * settings.fps) * kFrameSeedStep) >>> 0,
    };
}

/** Uniform value in (0, 1] hashed from a uint32 seed, bit-identical to sensorNoiseUniform in the shader. */
export function sensorNoiseUniform(seed: number): number {
    let value = seed >>> 0;
    value = Math.imul(value ^ (value >>> 16), kHashMultiplierA) >>> 0;
    value = Math.imul(value ^ (value >>> 13), kHashMultiplierB) >>> 0;
    // float(value >> 8) is exact; adding 0.5f rounds once to float32, which fround reproduces.
    return Math.fround((value >>> kUniformShift) + 0.5) * kUniformScale;
}

/** Standard-normal value from a uint32 seed (Box-Muller, cosine branch), in float64. */
export function sensorNoiseGaussian(seed: number): number {
    const first = Math.max(sensorNoiseUniform(seed), kMinimumBoxMullerUniform);
    const second = sensorNoiseUniform((seed + kBoxMullerSeedOffset) >>> 0);
    return Math.sqrt(-2 * Math.log(first)) * Math.cos(Math.fround(kTwoPi * second));
}

/** Seed of pixel (x, y) in a frame `frameWidth` pixels wide, with uint32 wrap-around like the shader. */
export function sensorNoisePixelSeed(x: number, y: number, frameWidth: number, frameSeed: number): number {
    return (x + Math.imul(y, frameWidth) + Math.imul(frameSeed, kFrameSeedStride)) >>> 0;
}

/** Nominal per-channel variance: readNoise^2 + shotNoise * max(signal, 0). */
export function sensorNoiseVariance(signal: SensorNoiseRgb, readNoise: number, shotNoise: number): SensorNoiseRgb {
    const channel = (value: number): number => readNoise * readNoise + shotNoise * Math.max(value, 0);
    return [channel(signal[0]), channel(signal[1]), channel(signal[2])];
}

/** The noise of one pixel, as sampleSensorNoise in the shader computes it. */
export function sampleSensorNoise(signal: SensorNoiseRgb, pixelSeed: number, model: ResolvedSensorNoise): SensorNoiseSample {
    const shared = sensorNoiseGaussian(pixelSeed);
    const variance = sensorNoiseVariance(signal, model.readNoise, model.shotNoise);
    const channel = (index: 0 | 1 | 2): number => {
        const independent = sensorNoiseGaussian((pixelSeed + kChromaSeedOffsets[index]) >>> 0);
        return Math.sqrt(variance[index]) * (shared + (independent - shared) * model.chroma);
    };
    return { noise: [channel(0), channel(1), channel(2)], variance };
}

/** The noisy signal, clamped at zero like a sensor readout. */
export function applySensorNoise(signal: SensorNoiseRgb, noise: SensorNoiseRgb): SensorNoiseRgb {
    return [Math.max(0, signal[0] + noise[0]), Math.max(0, signal[1] + noise[1]), Math.max(0, signal[2] + noise[2])];
}

/** Rec. 709 luminance of a per-channel variance: the SensorNoise residual's alpha. */
export function sensorNoiseLuminanceVariance(variance: SensorNoiseRgb): number {
    return kLuminanceWeights[0] * variance[0] + kLuminanceWeights[1] * variance[1] + kLuminanceWeights[2] * variance[2];
}

/** Share of the nominal variance a channel actually receives: (1 - chroma)^2 + chroma^2 (see the file header). */
export function realisedVarianceFactor(chroma: number): number {
    return (1 - chroma) ** 2 + chroma ** 2;
}

/** Realised variance of a channel's noise (before the zero clamp of the noisy signal). */
export function realisedVariance(nominalVariance: number, chroma: number): number {
    return nominalVariance * realisedVarianceFactor(chroma);
}

/** Correlation between the noise of two channels of one pixel: the shared draw's share of the realised variance. */
export function interChannelCorrelation(chroma: number): number {
    return (1 - chroma) ** 2 / realisedVarianceFactor(chroma);
}
