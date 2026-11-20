/** Exact integer/uniform parity, float-noise tolerance and GPU replay checks. */
import { ComputePass, ResourceBindFlags, seededHash, seededUniform, seededValueNoise1D } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";

// 257 covers an incomplete 64-thread workgroup and both sides of zero in noise.
const kSampleCount = 257;
// Four uint32 values are emitted for each sample by SeededNoiseTest.cs.slang.
const kResultStrideBytes = 16;

gpuTest("SeededNoise.cpuGpuParityAndReplay", async ({ device }) => {
    const output = device.createStructuredBuffer(
        kResultStrideBytes,
        kSampleCount,
        ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource,
    );
    try {
        const pass = ComputePass.create(device, { path: "WebFalcor/SeededNoiseTest.cs.slang" });
        const root = pass.getRootVar();
        root["gResults"] = output;
        root["TestParameters"]["gCount"] = kSampleCount;
        for (const seed of [0, 17, 0xffffffff]) {
            root["TestParameters"]["gSeed"] = seed;
            root["TestParameters"]["gStream"] = 7;
            pass.execute(device.renderContext, kSampleCount);
            const firstBytes = await output.getBlob();
            const first = new Uint32Array(firstBytes.buffer, firstBytes.byteOffset, firstBytes.byteLength / 4).slice();
            const floats = new Float32Array(first.buffer);
            for (let index = 0; index < kSampleCount; index++) {
                expectEq(first[index * 4], seededHash(seed, index, 7), "exact hash parity");
                expectEq(floats[index * 4 + 1], seededUniform(seed, index, 7), "exact uniform parity");
                const position = (index - 128) * 0.125;
                expectEq(Math.abs(floats[index * 4 + 2]! - seededValueNoise1D(position, seed, 7)) < 2e-7, true, "float noise parity");
                expectEq(first[index * 4 + 3], seededHash(seed, 0xffffffff - index, 7), "wrapping index parity");
            }
            pass.execute(device.renderContext, kSampleCount);
            const secondBytes = await output.getBlob();
            const second = new Uint32Array(secondBytes.buffer, secondBytes.byteOffset, secondBytes.byteLength / 4);
            expectEq(
                first.every((value, index) => value === second[index]),
                true,
                "repeated execution bit-identical",
            );
        }
    } finally {
        output.destroy();
    }
});
