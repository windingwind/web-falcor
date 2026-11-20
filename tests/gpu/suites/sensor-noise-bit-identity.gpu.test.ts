/**
 * Bit-identity guard of the SensorNoise refactor: the pass, driven through a render graph exactly as existing graphs
 * drive it, must write the same bits as the frozen pre-refactor kernel (fixtures/sensor-noise-reference.ts, a verbatim
 * copy of SensorNoise.cs.slang at d03bc3c5 whose git blob id the test re-checks) fed with the pre-refactor constant
 * buffer arithmetic. Both run in the same session on the same synthetic frames, so compiler or driver updates cannot
 * fake a pass or a failure: only a change of the pass's own arithmetic can make them differ.
 *
 * The parameter sets cover the defaults, the sets of Domains2.sensorNoiseIdentityAndResidual, the chroma extremes,
 * seed and frame-time wrap-around, out-of-range values the pass clamps, and the setTime() entry point; the frames hold
 * negative, zero, mid-grey and HDR signal and sizes that are not multiples of the 16 x 16 thread group.
 */
import {
    ComputePass,
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    type Device,
    type PropertyValue,
    type Texture,
} from "@web-falcor/falcor";
import { SensorNoise } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import {
    kReferenceDefaults,
    kSensorNoiseReferenceBlob,
    kSensorNoiseReferenceShader,
    referenceConstants,
    type ReferenceSensorNoiseProperties,
} from "./fixtures/sensor-noise-reference.js";
import { read } from "./stylize-helpers.js";

/** One comparison: pass properties, plus an optional setTime() call after construction. */
interface ParameterCase {
    readonly name: string;
    readonly properties: Partial<ReferenceSensorNoiseProperties>;
    readonly setTime?: number;
    /** False for cases whose noise levels are (or clamp to) zero. */
    readonly noisy?: boolean;
}

const kCases: readonly ParameterCase[] = [
    { name: "defaults", properties: {} },
    // The two sets of Domains2.sensorNoiseIdentityAndResidual.
    { name: "zero-noise", properties: { readNoise: 0, shotNoise: 0 }, noisy: false },
    { name: "read-only", properties: { readNoise: 0.04, shotNoise: 0 } },
    { name: "luminance-only", properties: { readNoise: 0.1, shotNoise: 0.05, chroma: 0, seed: 0 } },
    { name: "chroma-only-max-seed", properties: { readNoise: 0.002, shotNoise: 0.2, chroma: 1, seed: 4294967295 } },
    { name: "frame-time", properties: { chroma: 0.5, seed: 7, time: 1.5, fps: 30 } },
    { name: "set-time", properties: { seed: 11, fps: 60 }, setTime: 2.25 },
    // Out-of-range values: negative levels, chroma outside [0, 1], fractional and negative seeds, negative time.
    { name: "clamped", properties: { readNoise: -0.1, shotNoise: 0.05, chroma: 2, seed: -5.3, time: -0.25 } },
    { name: "clamped-to-zero", properties: { readNoise: -0.1, shotNoise: -1, chroma: -1 }, noisy: false },
];

// 100 x 75 and 33 x 17 leave partial thread groups in both directions.
const kFrameSizes: readonly [number, number][] = [
    [100, 75],
    [33, 17],
];

/** A deterministic frame: a signal ramp from -0.5 to 20 (negative, zero, mid-grey and HDR texels) and varying alpha. */
function syntheticFrame(width: number, height: number): Float32Array {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const index = (y * width + x) * 4;
            const ramp = (x + 0.37 * y) / width;
            data[index] = -0.5 + 1.5 * ramp;
            data[index + 1] = x % 7 === 0 ? 0 : 0.18 + 0.05 * Math.sin(0.3 * x + 0.7 * y);
            data[index + 2] = 20 * ramp * ramp;
            data[index + 3] = (y % 4) / 3;
        }
    }
    return data;
}

function inputTexture(device: Device, width: number, height: number): Texture {
    return device.createTexture2D(
        width,
        height,
        ResourceFormat.RGBA32Float,
        1,
        1,
        syntheticFrame(width, height),
        ResourceBindFlags.ShaderResource,
    );
}

function storageTexture(device: Device, width: number, height: number): Texture {
    const flags = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
    return device.createTexture2D(width, height, ResourceFormat.RGBA32Float, 1, 1, undefined, flags);
}

/** SensorNoise in a one-pass graph, as render graphs use it; returns [dst, residual]. */
async function renderPass(device: Device, source: Texture, testCase: ParameterCase): Promise<Float32Array[]> {
    const pass = new SensorNoise(device, new Properties(testCase.properties as Record<string, PropertyValue>));
    if (testCase.setTime !== undefined) pass.setTime(testCase.setTime);
    const graph = new RenderGraph(device, `SensorNoiseBitIdentity-${testCase.name}`);
    graph.onResize(source.width, source.height);
    graph.addPass(pass, "P");
    graph.setInput("P.src", source);
    graph.markOutput("P.dst");
    graph.markOutput("P.residual");
    graph.execute(device.renderContext);
    return [await read(device, graph.getOutput("P.dst")!), await read(device, graph.getOutput("P.residual")!)];
}

/** The frozen pre-refactor kernel with the pre-refactor constants; returns [dst, residual]. */
async function renderReference(device: Device, kernel: ComputePass, source: Texture, testCase: ParameterCase): Promise<Float32Array[]> {
    const properties = { ...kReferenceDefaults, ...testCase.properties };
    if (testCase.setTime !== undefined) properties.time = testCase.setTime;
    const constants = referenceConstants(properties);
    const destination = storageTexture(device, source.width, source.height);
    const residual = storageTexture(device, source.width, source.height);
    const root = kernel.getRootVar();
    root["CB"]!["gFrameDim"] = [source.width, source.height];
    root["CB"]!["gReadNoise"] = constants.gReadNoise;
    root["CB"]!["gShotNoise"] = constants.gShotNoise;
    root["CB"]!["gChroma"] = constants.gChroma;
    root["CB"]!["gSeed"] = constants.gSeed;
    root["gSrc"] = source;
    root["gDst"] = destination;
    root["gResidual"] = residual;
    kernel.execute(device.renderContext, source.width, source.height);
    return [await read(device, destination), await read(device, residual)];
}

/** Number of 32-bit words that differ between two readbacks. */
function differingWords(first: Float32Array, second: Float32Array): number {
    const a = new Uint32Array(first.buffer, first.byteOffset, first.length);
    const b = new Uint32Array(second.buffer, second.byteOffset, second.length);
    if (a.length !== b.length) return Math.max(a.length, b.length);
    let count = 0;
    for (let index = 0; index < a.length; index++) if (a[index] !== b[index]) count++;
    return count;
}

/** Git blob id (SHA-1 of "blob <bytes>\0<content>") of a text. */
async function gitBlobId(text: string): Promise<string> {
    const content = new TextEncoder().encode(text);
    const header = new TextEncoder().encode(`blob ${content.length}\0`);
    const bytes = new Uint8Array(header.length + content.length);
    bytes.set(header);
    bytes.set(content, header.length);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-1", bytes));
    return Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

gpuTest("SensorNoise.bitIdenticalToPreRefactorKernel", async ({ device }) => {
    expectEq(await gitBlobId(kSensorNoiseReferenceShader), kSensorNoiseReferenceBlob, "frozen reference kernel blob id");
    const kernel = ComputePass.create(device, {
        modules: [{ sources: [{ string: kSensorNoiseReferenceShader, path: "Tests/SensorNoiseReference.cs.slang" }] }],
        csEntry: "main",
    });
    const failures: string[] = [];
    let comparedWords = 0;
    for (const [width, height] of kFrameSizes) {
        const source = inputTexture(device, width, height);
        for (const testCase of kCases) {
            const [destination, residual] = await renderPass(device, source, testCase);
            const [referenceDestination, referenceResidual] = await renderReference(device, kernel, source, testCase);
            const label = `${testCase.name} ${width}x${height}`;
            const destinationDiff = differingWords(destination!, referenceDestination!);
            const residualDiff = differingWords(residual!, referenceResidual!);
            comparedWords += destination!.length + residual!.length;
            if (destinationDiff > 0) failures.push(`${label}: dst differs in ${destinationDiff} words`);
            if (residualDiff > 0) failures.push(`${label}: residual differs in ${residualDiff} words`);
            // A case whose noise vanished everywhere would compare trivially; only the zero-level cases may do that.
            if (testCase.noisy !== false && !residual!.some((value, index) => index % 4 < 3 && value !== 0)) {
                failures.push(`${label}: the residual holds no noise`);
            }
        }
    }
    console.log(`# SensorNoise bit identity: ${kCases.length} parameter sets x ${kFrameSizes.length} frames, ${comparedWords} words`);
    if (failures.length > 0) throw new Error(`SensorNoise differs from the pre-refactor kernel:\n${failures.join("\n")}`);
});
