/**
 * GPU tests of the sensor noise model module (SensorNoiseModel.slang) against its CPU reference (SensorNoiseModel.ts):
 * a probe kernel imports the module and writes its draws and noise for a uniform frame, which the tests compare per
 * pixel (hash bitwise, Gaussian draws within the precision of WebGPU's log and cos) and statistically (mean and
 * variance against the analytic model, with the tolerances of the CPU tests in sensor-noise-model.test.ts). A last
 * test ties the SensorNoise pass to the module: its residual is the model's noise and variance.
 */
import { ComputePass, Properties, RenderGraph, ResourceBindFlags, ResourceFormat, type Device, type Texture } from "@web-falcor/falcor";
import {
    SensorNoise,
    applySensorNoise,
    realisedVariance,
    resolveSensorNoise,
    sampleSensorNoise,
    sensorNoiseGaussian,
    sensorNoiseLuminanceVariance,
    sensorNoisePixelSeed,
    sensorNoiseUniform,
    type ResolvedSensorNoise,
} from "@web-falcor/render-passes";
import { gpuTest } from "../harness/registry.js";
import { read } from "./stylize-helpers.js";

const kProbeShader = `
import RenderPasses.SensorNoise.SensorNoiseModel;

cbuffer CB
{
    uint2 gFrameDim;
    uint gFrameSeed;
    float gReadNoise;
    float gShotNoise;
    float gChroma;
    float gSignal;
};
RWTexture2D<float4> gDraws; // r = uniform draw, g = Gaussian draw, b = luminance variance
RWTexture2D<float4> gNoise; // rgb = noise, a = noisy red readout

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const uint seed = sensorNoisePixelSeed(pixel, gFrameDim.x, gFrameSeed);
    const SensorNoiseSample noiseSample = sampleSensorNoise(float3(gSignal), seed, gReadNoise, gShotNoise, gChroma);
    gDraws[pixel] = float4(sensorNoiseUniform(seed), sensorNoiseGaussian(seed), sensorNoiseLuminanceVariance(noiseSample.variance), 0.f);
    gNoise[pixel] = float4(noiseSample.noise, applySensorNoise(float3(gSignal), noiseSample.noise).r);
}
`;

const kFrameSize = 256;
const kSampleCount = kFrameSize * kFrameSize;
// Same tolerances as the CPU statistics tests.
const kMeanStandardErrors = 5;
const kVarianceRelativeTolerance = 0.04;
// WebGPU guarantees log to 2^-21 absolute near 1 and cos to 2^-11 absolute; in practice the GPU draws agree with the
// float64 reference to about 1e-5. 1e-3 (in units of one standard deviation) still catches any change of the model.
const kDrawTolerance = 1e-3;
// GPU and CPU see the same draws, so their sample variances agree far more tightly than either matches the analytic one.
const kGpuCpuVarianceTolerance = 1e-3;

/** One probe frame: [readNoise, shotNoise, signal, chroma, frameSeed]. */
type ProbeCase = readonly [number, number, number, number, number];
const kProbeCases: readonly ProbeCase[] = [
    [0.015, 0.005, 0.5, 0.3, 23],
    [0.04, 0, 0.2, 0, 23],
    [0, 0.2, 1, 1, 7 + 45 * 7919],
    [0.02, 0.01, 4, 0.5, 4294967295],
];

interface ProbeFrame {
    readonly model: ResolvedSensorNoise;
    readonly signal: number;
    readonly draws: Float32Array;
    readonly noise: Float32Array;
}

function storageTexture(device: Device, size: number): Texture {
    const flags = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
    return device.createTexture2D(size, size, ResourceFormat.RGBA32Float, 1, 1, undefined, flags);
}

async function runProbe(device: Device, kernel: ComputePass, probe: ProbeCase): Promise<ProbeFrame> {
    const [readNoise, shotNoise, signal, chroma, frameSeed] = probe;
    const draws = storageTexture(device, kFrameSize);
    const noise = storageTexture(device, kFrameSize);
    const root = kernel.getRootVar();
    root["CB"]!["gFrameDim"] = [kFrameSize, kFrameSize];
    root["CB"]!["gFrameSeed"] = frameSeed;
    root["CB"]!["gReadNoise"] = readNoise;
    root["CB"]!["gShotNoise"] = shotNoise;
    root["CB"]!["gChroma"] = chroma;
    root["CB"]!["gSignal"] = signal;
    root["gDraws"] = draws;
    root["gNoise"] = noise;
    kernel.execute(device.renderContext, kFrameSize, kFrameSize);
    return {
        model: { readNoise, shotNoise, chroma, frameSeed },
        signal,
        draws: await read(device, draws),
        noise: await read(device, noise),
    };
}

function createProbeKernel(device: Device): ComputePass {
    return ComputePass.create(device, {
        modules: [{ sources: [{ string: kProbeShader, path: "Tests/SensorNoiseModelProbe.cs.slang" }] }],
        csEntry: "main",
    });
}

/** Mean and population variance of every fourth value from `offset` (one channel of an RGBA readback). */
function channelMoments(data: Float32Array, offset: number): { mean: number; variance: number } {
    let sum = 0;
    for (let index = offset; index < data.length; index += 4) sum += data[index]!;
    const mean = sum / (data.length / 4);
    let squares = 0;
    for (let index = offset; index < data.length; index += 4) squares += (data[index]! - mean) ** 2;
    return { mean, variance: squares / (data.length / 4) };
}

gpuTest("SensorNoiseModel.gpuDrawsMatchCpuReference", async ({ device }) => {
    const kernel = createProbeKernel(device);
    const failures: string[] = [];
    for (const probe of kProbeCases) {
        const frame = await runProbe(device, kernel, probe);
        const sigma = Math.sqrt(frame.model.readNoise ** 2 + frame.model.shotNoise * frame.signal);
        let uniformMismatches = 0;
        let gaussianError = 0;
        let noiseError = 0;
        let readoutError = 0;
        for (let y = 0; y < kFrameSize; y++) {
            for (let x = 0; x < kFrameSize; x++) {
                const pixel = (y * kFrameSize + x) * 4;
                const seed = sensorNoisePixelSeed(x, y, kFrameSize, frame.model.frameSeed);
                if (frame.draws[pixel] !== sensorNoiseUniform(seed)) uniformMismatches++;
                gaussianError = Math.max(gaussianError, Math.abs(frame.draws[pixel + 1]! - sensorNoiseGaussian(seed)));
                const expected = sampleSensorNoise([frame.signal, frame.signal, frame.signal], seed, frame.model);
                for (let channel = 0; channel < 3; channel++) {
                    noiseError = Math.max(noiseError, Math.abs(frame.noise[pixel + channel]! - expected.noise[channel]!) / sigma);
                }
                const readout = applySensorNoise([frame.signal, frame.signal, frame.signal], expected.noise)[0];
                readoutError = Math.max(readoutError, Math.abs(frame.noise[pixel + 3]! - readout) / sigma);
            }
        }
        const lumaVariance = sensorNoiseLuminanceVariance([sigma ** 2, sigma ** 2, sigma ** 2]);
        const lumaError = Math.abs(frame.draws[2]! - lumaVariance) / lumaVariance;
        console.log(
            `# probe ${probe.join(",")}: uniform mismatches ${uniformMismatches}, max |dz| ${gaussianError.toExponential(2)}, ` +
                `max |dn|/sigma ${noiseError.toExponential(2)}, readout ${readoutError.toExponential(2)}, luma ${lumaError.toExponential(2)}`,
        );
        if (uniformMismatches > 0) failures.push(`${probe.join(",")}: ${uniformMismatches} uniform draws differ from the CPU hash`);
        if (!(gaussianError <= kDrawTolerance)) failures.push(`${probe.join(",")}: Gaussian draws off by ${gaussianError}`);
        if (!(noiseError <= kDrawTolerance)) failures.push(`${probe.join(",")}: noise off by ${noiseError} sigma`);
        if (!(readoutError <= kDrawTolerance)) failures.push(`${probe.join(",")}: readout off by ${readoutError} sigma`);
        if (!(lumaError <= 1e-6)) failures.push(`${probe.join(",")}: luminance variance off by ${lumaError} (relative)`);
    }
    if (failures.length > 0) throw new Error(`SensorNoiseModel.slang differs from SensorNoiseModel.ts:\n${failures.join("\n")}`);
});

gpuTest("SensorNoiseModel.gpuStatisticsMatchAnalyticModel", async ({ device }) => {
    const kernel = createProbeKernel(device);
    const failures: string[] = [];
    for (const probe of kProbeCases) {
        const frame = await runProbe(device, kernel, probe);
        const nominal = frame.model.readNoise ** 2 + frame.model.shotNoise * frame.signal;
        const expected = realisedVariance(nominal, frame.model.chroma);
        const cpu: number[] = [];
        for (let y = 0; y < kFrameSize; y++) {
            for (let x = 0; x < kFrameSize; x++) {
                const seed = sensorNoisePixelSeed(x, y, kFrameSize, frame.model.frameSeed);
                cpu.push(...sampleSensorNoise([frame.signal, frame.signal, frame.signal], seed, frame.model).noise, 0);
            }
        }
        const cpuNoise = new Float32Array(cpu);
        for (let channel = 0; channel < 3; channel++) {
            const gpu = channelMoments(frame.noise, channel);
            const reference = channelMoments(cpuNoise, channel);
            const label = `${probe.join(",")} channel ${channel}`;
            console.log(
                `# ${label}: mean ${gpu.mean.toExponential(3)}, variance ${gpu.variance.toExponential(4)} ` +
                    `(analytic ${expected.toExponential(4)}, CPU ${reference.variance.toExponential(4)})`,
            );
            if (!(Math.abs(gpu.mean) < (kMeanStandardErrors * Math.sqrt(expected)) / Math.sqrt(kSampleCount))) {
                failures.push(`${label}: mean ${gpu.mean} is not zero`);
            }
            if (!(Math.abs(gpu.variance / expected - 1) < kVarianceRelativeTolerance)) {
                failures.push(`${label}: variance ${gpu.variance}, analytic ${expected}`);
            }
            if (!(Math.abs(gpu.variance / reference.variance - 1) < kGpuCpuVarianceTolerance)) {
                failures.push(`${label}: variance ${gpu.variance}, CPU reference ${reference.variance}`);
            }
        }
    }
    if (failures.length > 0) throw new Error(`SensorNoiseModel statistics are off:\n${failures.join("\n")}`);
});

gpuTest("SensorNoise.residualIsTheModelNoise", async ({ device }) => {
    const kSignal = 0.5;
    const properties = { readNoise: 0.02, shotNoise: 0.01, chroma: 0.4, seed: 5, time: 0.5, fps: 24 };
    const source = device.createTexture2D(
        kFrameSize,
        kFrameSize,
        ResourceFormat.RGBA32Float,
        1,
        1,
        new Float32Array(kSampleCount * 4).fill(kSignal),
        ResourceBindFlags.ShaderResource,
    );
    const graph = new RenderGraph(device, "SensorNoiseResidual");
    graph.onResize(kFrameSize, kFrameSize);
    graph.addPass(new SensorNoise(device, new Properties(properties)), "P");
    graph.setInput("P.src", source);
    graph.markOutput("P.dst");
    graph.markOutput("P.residual");
    graph.execute(device.renderContext);
    const destination = await read(device, graph.getOutput("P.dst")!);
    const residual = await read(device, graph.getOutput("P.residual")!);
    const model = resolveSensorNoise(properties);
    const sigma = Math.sqrt(model.readNoise ** 2 + model.shotNoise * kSignal);
    const lumaVariance = sensorNoiseLuminanceVariance([sigma ** 2, sigma ** 2, sigma ** 2]);
    let noiseError = 0;
    let readoutError = 0;
    let lumaError = 0;
    for (let y = 0; y < kFrameSize; y++) {
        for (let x = 0; x < kFrameSize; x++) {
            const pixel = (y * kFrameSize + x) * 4;
            const expected = sampleSensorNoise([kSignal, kSignal, kSignal], sensorNoisePixelSeed(x, y, kFrameSize, model.frameSeed), model);
            const readout = applySensorNoise([kSignal, kSignal, kSignal], expected.noise);
            for (let channel = 0; channel < 3; channel++) {
                noiseError = Math.max(noiseError, Math.abs(residual[pixel + channel]! - expected.noise[channel]!) / sigma);
                readoutError = Math.max(readoutError, Math.abs(destination[pixel + channel]! - readout[channel]!) / sigma);
            }
            lumaError = Math.max(lumaError, Math.abs(residual[pixel + 3]! - lumaVariance) / lumaVariance);
        }
    }
    console.log(
        `# SensorNoise residual vs model: |dn|/sigma ${noiseError.toExponential(2)}, readout ${readoutError.toExponential(2)}, luma ${lumaError.toExponential(2)}`,
    );
    if (!(noiseError <= kDrawTolerance)) throw new Error(`Residual noise is off the model by ${noiseError} sigma.`);
    if (!(readoutError <= kDrawTolerance)) throw new Error(`Noisy readout is off the model by ${readoutError} sigma.`);
    if (!(lumaError <= 1e-6)) throw new Error(`Residual variance is off the model by ${lumaError} (relative).`);
});
