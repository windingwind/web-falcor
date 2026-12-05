import { SAMPLE_GENERATOR_SOBOL, SAMPLE_GENERATOR_TINY_UNIFORM, SAMPLE_GENERATOR_UNIFORM, SampleGenerator, type Device } from "@web-falcor/falcor";
import { expectEq, gpuTest } from "../harness/registry.js";
import { GPUUnitTestContext } from "../harness/unit-test-context.js";

gpuTest("A219.Sobol.progressiveStrataAndReplay", async ({ device }) => {
    const samples = 256;
    const dimensions = 68;
    const pixels = 2;
    const ctx = new GPUUnitTestContext(device);
    const generator = SampleGenerator.create(device, SAMPLE_GENERATOR_SOBOL);
    ctx.createProgram("WebFalcor/SobolTest.cs.slang", "main", generator.getDefines());
    ctx.allocateStructuredBuffer("gSamples", samples * pixels * dimensions);
    ctx.runProgram(samples, pixels, 1);
    const result = await ctx.readBuffer("gSamples", Uint32Array);
    ctx.runProgram(samples, pixels, 1);
    const replay = await ctx.readBuffer("gSamples", Uint32Array);

    for (let i = 0; i < result.length; i++) expectEq(replay[i], result[i], `replay word ${i}`);
    const value = (pixel: number, sample: number, dim: number) => result[(pixel * samples + sample) * dimensions + dim]!;
    for (let pixel = 0; pixel < pixels; pixel++) {
        for (const exponent of [4, 8]) {
            const count = 1 << exponent;
            for (let axis = 0; axis < dimensions; axis++) {
                const bins = new Set<number>();
                for (let sample = 0; sample < count; sample++) bins.add(value(pixel, sample, axis) >>> (32 - exponent));
                expectEq(bins.size, count, `pixel ${pixel}, prefix ${count}, axis ${axis} strata`);
            }
        }
        for (const firstAxis of [0, 64]) {
            const cells = new Set<number>();
            for (let sample = 0; sample < samples; sample++) {
                const u = value(pixel, sample, firstAxis) >>> 28;
                const v = value(pixel, sample, firstAxis + 1) >>> 28;
                cells.add(u + 16 * v);
            }
            expectEq(cells.size, samples, `pixel ${pixel}, axes ${firstAxis} and ${firstAxis + 1} net`);
        }
    }
    const correlated = Array.from({ length: samples }, (_, sample) => (
        value(0, sample, 0) === value(1, sample, 0) || value(0, sample, 0) === value(0, sample, 64)
    )).filter(Boolean).length;
    expectEq(correlated, 0, "pixel and dimension block scrambles differ");
});

gpuTest("A219.Sobol.crossBlockQuadrantsConvergePerPixel", async ({ device }) => {
    const samples = 4096;
    const pixels = 16;
    const ctx = new GPUUnitTestContext(device);
    const generator = SampleGenerator.create(device, SAMPLE_GENERATOR_SOBOL);
    ctx.createProgram("WebFalcor/SobolTest.cs.slang", "crossBlockQuadrants", generator.getDefines());
    ctx.allocateStructuredBuffer("gSamples", samples * pixels);
    ctx.runProgram(samples, pixels, 1);
    const result = await ctx.readBuffer("gSamples", Uint32Array);

    // Probe axes [0, 3, 63, 64, 67, 128], so these pairs include repeated
    // columns across blocks and adjacent draws spanning a block boundary.
    for (const [a, b, label] of [[0, 3, "0/64"], [1, 4, "3/67"], [0, 5, "0/128"], [2, 3, "63/64"]] as const) {
        const pairMask = (1 << a) | (1 << b);
        let meanError = 0;
        for (let pixel = 0; pixel < pixels; pixel++) {
            let belowHalf = 0;
            for (let sample = 0; sample < samples; sample++) {
                if ((result[pixel * samples + sample]! & pairMask) === 0) belowHalf++;
            }
            const error = Math.abs(belowHalf / samples - 0.25);
            // At 4096 spp the iid standard error is <0.007. Reject per-pixel
            // coupling even if averaging all the pixels happens to hide it.
            expectEq(error < 0.04, true, `axes ${label} pixel ${pixel} quadrant error ${error}`);
            meanError += error / pixels;
        }
        console.log(`# A219 Sobol cross-block axes=${label} mean absolute error=${meanError}`);
        expectEq(meanError < 0.015, true, `axes ${label} mean quadrant error`);
    }
});

async function frameSamples(device: Device, type: number) {
    const frames = 1024;
    const pixels = 16;
    const ctx = new GPUUnitTestContext(device);
    const generator = SampleGenerator.create(device, type);
    ctx.createProgram("WebFalcor/SobolTest.cs.slang", "frameSamples", generator.getDefines());
    ctx.allocateStructuredBuffer("gSamples", frames * pixels * 4);
    ctx.runProgram(frames, pixels, 1);
    return ctx.readBuffer("gSamples", Uint32Array);
}

gpuTest("A219.Sobol.adaptiveOneSampleVisitsEveryStratum", async ({ device }) => {
    const data = await frameSamples(device, SAMPLE_GENERATOR_SOBOL);
    for (let pixel = 0; pixel < 16; pixel++) {
        const adaptiveBins = new Set<number>();
        const fixedBins = new Uint32Array(8);
        let quadrant = 0;
        for (let frame = 0; frame < 1024; frame++) {
            const offset = (pixel * 1024 + frame) * 4;
            if (frame < 64) {
                adaptiveBins.add(data[offset]! >>> 29);
                fixedBins[data[offset + 2]! >>> 29]!++;
            }
            if ((data[offset]! >>> 31) === 0 && (data[offset + 1]! >>> 31) === 0) quadrant++;
        }
        expectEq(adaptiveBins.size, 8, `pixel ${pixel} adaptive 1-spp initial 64-frame strata`);
        for (const count of fixedBins) expectEq(count, 8, `pixel ${pixel} fixed 1-spp progressive strata`);
        // At 1024 independent frame scrambles the Bernoulli standard error
        // is about 0.0135. This bound is under half the old 0.25 alias error.
        expectEq(Math.abs(quadrant / 1024 - 0.25) < 0.075, true, `pixel ${pixel} adaptive quadrant convergence`);
    }
});

gpuTest("A219.Sobol.keepsLegacyFrameStreamsBitExact", async ({ device }) => {
    for (const type of [SAMPLE_GENERATOR_TINY_UNIFORM, SAMPLE_GENERATOR_UNIFORM]) {
        const data = await frameSamples(device, type);
        for (let i = 3; i < data.length; i += 4) {
            expectEq(data[i], 1, `legacy sampler ${type} fixed and adaptive first-two-word replay`);
        }
    }
});
