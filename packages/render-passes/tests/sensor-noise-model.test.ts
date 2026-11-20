/**
 * CPU tests of the sensor noise model (SensorNoiseModel.ts, the reference of SensorNoiseModel.slang): settings
 * resolution, the hash and Gaussian draws, and the noise statistics against the analytic model, all at fixed seeds.
 *
 * Statistics are taken over one 256 x 256 frame per case (65536 samples): the sample mean of zero-mean noise stays
 * within 5 standard errors (5 / 256 of sigma), and the sample variance within 4 % of the analytic value (5 standard
 * errors of a Gaussian variance estimate are 2.8 %; the margin covers the seed overlap described in the model).
 */
import { describe, expect, it } from "vitest";
import {
    applySensorNoise,
    interChannelCorrelation,
    kSensorNoiseDefaults,
    realisedVariance,
    realisedVarianceFactor,
    resolveSensorNoise,
    sampleSensorNoise,
    sensorNoiseGaussian,
    sensorNoiseLuminanceVariance,
    sensorNoisePixelSeed,
    sensorNoiseUniform,
    sensorNoiseVariance,
    type ResolvedSensorNoise,
    type SensorNoiseRgb,
} from "../src/SensorNoise/SensorNoiseModel.js";

const kFrameSize = 256;
const kSampleCount = kFrameSize * kFrameSize;
const kMeanStandardErrors = 5;
const kVarianceRelativeTolerance = 0.04;
const kCorrelationTolerance = 0.02;

/** Mean and (population) variance of a list of values. */
function moments(values: readonly number[]): { mean: number; variance: number } {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
    return { mean, variance };
}

/** Pearson correlation of two equally long lists. */
function correlation(first: readonly number[], second: readonly number[]): number {
    const a = moments(first);
    const b = moments(second);
    let covariance = 0;
    for (let index = 0; index < first.length; index++) covariance += (first[index]! - a.mean) * (second[index]! - b.mean);
    return covariance / first.length / Math.sqrt(a.variance * b.variance);
}

/** The noise of every pixel of a uniform frame of `signal`, per channel. */
function noiseFrame(signal: SensorNoiseRgb, model: ResolvedSensorNoise): [number[], number[], number[]] {
    const channels: [number[], number[], number[]] = [[], [], []];
    for (let y = 0; y < kFrameSize; y++) {
        for (let x = 0; x < kFrameSize; x++) {
            const { noise } = sampleSensorNoise(signal, sensorNoisePixelSeed(x, y, kFrameSize, model.frameSeed), model);
            noise.forEach((value, channel) => channels[channel]!.push(value));
        }
    }
    return channels;
}

describe("SensorNoiseModel settings", () => {
    it("keeps the SensorNoise defaults", () => {
        expect(kSensorNoiseDefaults).toEqual({ readNoise: 0.015, shotNoise: 0.005, chroma: 0.3, seed: 23, time: 0, fps: 24 });
    });

    it("derives the frame seed from seed, time and fps", () => {
        expect(resolveSensorNoise(kSensorNoiseDefaults).frameSeed).toBe(23);
        // Frame round(1.5 * 30) = 45, stepped by the prime 7919.
        expect(resolveSensorNoise({ ...kSensorNoiseDefaults, seed: 7, time: 1.5, fps: 30 }).frameSeed).toBe(7 + 45 * 7919);
        // Times within one frame share the noise.
        const frame = (time: number): number => resolveSensorNoise({ ...kSensorNoiseDefaults, time }).frameSeed;
        expect(frame(1 / 24 + 0.01)).toBe(frame(1 / 24 - 0.01));
        expect(frame(2 / 24)).not.toBe(frame(1 / 24));
    });

    it("wraps seeds to uint32 and clamps levels and chroma", () => {
        expect(resolveSensorNoise({ ...kSensorNoiseDefaults, seed: 4294967295 }).frameSeed).toBe(4294967295);
        expect(resolveSensorNoise({ ...kSensorNoiseDefaults, seed: 4294967296 }).frameSeed).toBe(0);
        expect(resolveSensorNoise({ ...kSensorNoiseDefaults, seed: -1 }).frameSeed).toBe(4294967295);
        expect(resolveSensorNoise({ ...kSensorNoiseDefaults, seed: 3.7 }).frameSeed).toBe(3);
        const clamped = resolveSensorNoise({ ...kSensorNoiseDefaults, readNoise: -0.1, shotNoise: -1, chroma: 2 });
        expect([clamped.readNoise, clamped.shotNoise, clamped.chroma]).toEqual([0, 0, 1]);
        expect(resolveSensorNoise({ ...kSensorNoiseDefaults, chroma: -0.5 }).chroma).toBe(0);
    });
});

describe("SensorNoiseModel draws", () => {
    it("hashes seeds to float32 uniform values in (0, 1]", () => {
        const values = Array.from({ length: kSampleCount }, (_, seed) => sensorNoiseUniform(seed));
        for (const value of values.slice(0, 1000)) {
            expect(value).toBeGreaterThan(0);
            expect(value).toBeLessThanOrEqual(1);
            // Bucket k maps to (k + 0.5) * 2^-24; from k = 2^23 on, float32 rounds the half to an even integer.
            const scaled = value * 16777216;
            expect(Number.isInteger(scaled < 8388608 ? scaled - 0.5 : scaled)).toBe(true);
        }
        const { mean, variance } = moments(values);
        expect(Math.abs(mean - 0.5)).toBeLessThan(kMeanStandardErrors * Math.sqrt(1 / 12 / kSampleCount));
        expect(Math.abs(variance / (1 / 12) - 1)).toBeLessThan(kVarianceRelativeTolerance);
    });

    it("is a pure function of the seed, with uint32 wrap-around", () => {
        expect(sensorNoiseUniform(12345)).toBe(sensorNoiseUniform(12345));
        expect(sensorNoiseUniform(2 ** 32 + 5)).toBe(sensorNoiseUniform(5));
        expect(sensorNoiseGaussian(777)).toBe(sensorNoiseGaussian(777));
        expect(sensorNoisePixelSeed(3, 2, 100, 1)).toBe(3 + 200 + 26699);
        expect(sensorNoisePixelSeed(0, 0, 100, 4294967295)).toBe((4294967295 * 26699) % 2 ** 32);
    });

    it("draws standard-normal values capped at the Box-Muller clamp", () => {
        const values = Array.from({ length: kSampleCount }, (_, seed) => sensorNoiseGaussian(seed + 1000003));
        const { mean, variance } = moments(values);
        expect(Math.abs(mean)).toBeLessThan(kMeanStandardErrors / Math.sqrt(kSampleCount));
        expect(Math.abs(variance - 1)).toBeLessThan(kVarianceRelativeTolerance);
        // sqrt(-2 ln 1e-7) is the largest magnitude a draw can take.
        expect(Math.max(...values.map(Math.abs))).toBeLessThanOrEqual(Math.sqrt(-2 * Math.log(Math.fround(1e-7))));
    });
});

describe("SensorNoiseModel statistics", () => {
    // [readNoise, shotNoise, signal]: the defaults, read noise only, shot noise only, both on a dark and a bright signal.
    const kLevels: readonly [number, number, number][] = [
        [0.015, 0.005, 0.5],
        [0.04, 0, 0.2],
        [0, 0.2, 1],
        [0.1, 0.05, 0],
        [0.02, 0.01, 4],
    ];

    for (const chroma of [0, 0.3, 1]) {
        for (const [readNoise, shotNoise, signal] of kLevels) {
            it(`matches the analytic mean and variance (read ${readNoise}, shot ${shotNoise}, signal ${signal}, chroma ${chroma})`, () => {
                const model: ResolvedSensorNoise = { readNoise, shotNoise, chroma, frameSeed: 23 };
                const nominal = readNoise * readNoise + shotNoise * signal;
                const expected = realisedVariance(nominal, chroma);
                for (const channel of noiseFrame([signal, signal, signal], model)) {
                    const { mean, variance } = moments(channel);
                    expect(Math.abs(mean)).toBeLessThan((kMeanStandardErrors * Math.sqrt(expected)) / Math.sqrt(kSampleCount));
                    expect(Math.abs(variance / expected - 1)).toBeLessThan(kVarianceRelativeTolerance);
                }
            });
        }
    }

    it("grows the variance linearly with the signal (photon transfer: slope = shotNoise, intercept = readNoise^2)", () => {
        const model = resolveSensorNoise({ ...kSensorNoiseDefaults, readNoise: 0.03, shotNoise: 0.02, chroma: 1 });
        const signals = [0, 0.25, 1, 2, 4];
        const variances = signals.map((signal) => moments(noiseFrame([signal, signal, signal], model)[1]).variance);
        const slope = (variances[4]! - variances[0]!) / (signals[4]! - signals[0]!);
        expect(Math.abs(slope / 0.02 - 1)).toBeLessThan(kVarianceRelativeTolerance);
        expect(Math.abs(variances[0]! / (0.03 * 0.03) - 1)).toBeLessThan(kVarianceRelativeTolerance);
    });

    it("correlates channels by the shared draw's share of the variance", () => {
        for (const chroma of [0, 0.3, 0.5, 1]) {
            const model = resolveSensorNoise({ ...kSensorNoiseDefaults, chroma });
            const [red, green, blue] = noiseFrame([0.5, 0.5, 0.5], model);
            const expected = interChannelCorrelation(chroma);
            expect(Math.abs(correlation(red, green) - expected)).toBeLessThan(kCorrelationTolerance);
            expect(Math.abs(correlation(green, blue) - expected)).toBeLessThan(kCorrelationTolerance);
        }
        expect(realisedVarianceFactor(0.3)).toBeCloseTo(0.58, 12);
    });

    it("repeats a frame seed exactly and changes the noise with the frame", () => {
        const model = resolveSensorNoise(kSensorNoiseDefaults);
        const first = noiseFrame([0.5, 0.5, 0.5], model)[0];
        expect(noiseFrame([0.5, 0.5, 0.5], model)[0]).toEqual(first);
        const next = noiseFrame([0.5, 0.5, 0.5], resolveSensorNoise({ ...kSensorNoiseDefaults, time: 1 / 24 }))[0];
        const changed = next.filter((value, index) => value !== first[index]).length;
        expect(changed).toBeGreaterThan(0.99 * kSampleCount);
        expect(Math.abs(correlation(first, next))).toBeLessThan(kCorrelationTolerance);
    });
});

describe("SensorNoiseModel readout", () => {
    it("adds nothing without noise levels and clamps the readout at zero", () => {
        const model: ResolvedSensorNoise = { readNoise: 0, shotNoise: 0, chroma: 0.3, frameSeed: 23 };
        const { noise, variance } = sampleSensorNoise([0.2, -0.1, 3], 99, model);
        expect(noise.map(Math.abs)).toEqual([0, 0, 0]);
        expect(variance).toEqual([0, 0, 0]);
        expect(applySensorNoise([0.2, -0.1, 3], [0.05, 0.01, -4])).toEqual([0.25, 0, 0]);
    });

    it("ignores negative signal in the shot term and reports the luminance variance", () => {
        const [negative, zero, bright] = sensorNoiseVariance([-1, 0, 2], 0.1, 0.5);
        expect(negative).toBe(zero);
        expect(zero).toBeCloseTo(0.01, 12);
        expect(bright).toBeCloseTo(1.01, 12);
        expect(sensorNoiseLuminanceVariance([1, 1, 1])).toBeCloseTo(1, 12);
        expect(sensorNoiseLuminanceVariance([0, 1, 0])).toBe(0.7152);
    });
});
