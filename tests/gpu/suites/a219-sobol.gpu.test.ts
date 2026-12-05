import { SAMPLE_GENERATOR_SOBOL, SampleGenerator } from "@web-falcor/falcor";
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
