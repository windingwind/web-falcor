/**
 * PaperOverlay `relief` amplitude (stack/4).
 *
 * - Default identity: with relief unset or 1, the pass, driven through a render graph as item graphs drive it, writes
 *   the same bits as the frozen stack/3.1 kernel (fixtures/paper-overlay-reference.ts, whose git blob id the test
 *   re-checks) fed with the stack/3.1 constant-buffer arithmetic. Both run in the same session on the same synthetic
 *   frames, so only a change of the pass's own arithmetic can make them differ. This is what lets items built on
 *   stack/3.1 replay unchanged on stack/4.
 * - Amplitude: relief scales the relief term linearly. With strength 1 the output is source * tint * (1 + relief * R),
 *   so the term recovered from relief 3 is three times the term recovered from relief 1, relief 0 leaves the tint only,
 *   and values above kMaxPaperRelief clamp to it.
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
import { PaperOverlay, kMaxPaperRelief } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import {
    kPaperOverlayReferenceBlob,
    kPaperOverlayReferenceShader,
    kReferenceDefaults,
    referenceConstants,
    type ReferencePaperOverlayProperties,
} from "./fixtures/paper-overlay-reference.js";
import { read } from "./stylize-helpers.js";

/** Pass properties of one comparison; `relief` is the only property the stack/3.1 kernel does not know. */
type PaperProperties = Partial<ReferencePaperOverlayProperties> & { relief?: number };

/** One default-identity comparison. */
interface IdentityCase {
    readonly name: string;
    readonly properties: PaperProperties;
}

const kIdentityCases: readonly IdentityCase[] = [
    { name: "defaults", properties: {} },
    { name: "explicit-relief-1", properties: { relief: 1 } },
    { name: "full-strength", properties: { strength: 1 } },
    { name: "coarse-scale-seed-tint", properties: { strength: 0.7, scale: 2.5, seed: 4096, tint: [1, 0.9, 0.7], relief: 1 } },
    // Out-of-range values the pass clamps: strength above 1, scale below 0.1, a fractional negative seed.
    { name: "clamped", properties: { strength: 3, scale: 0.01, seed: -5.3 } },
    { name: "zero-strength-copy", properties: { strength: 0 } },
];

// 100 x 75 and 33 x 17 leave partial thread groups in both directions.
const kFrameSizes: readonly [number, number][] = [
    [100, 75],
    [33, 17],
];

/** A deterministic frame of mid and high luminance (every channel in [0.2, 1.2]) with varying alpha. */
function syntheticFrame(width: number, height: number): Float32Array {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const index = (y * width + x) * 4;
            const ramp = (x + 0.37 * y) / width;
            data[index] = 0.2 + 0.6 * (ramp % 1);
            data[index + 1] = 0.45 + 0.25 * Math.sin(0.3 * x + 0.7 * y);
            data[index + 2] = 0.2 + ramp * ramp;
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

/** PaperOverlay in a one-pass graph, as render graphs use it; returns dst. */
async function renderPass(device: Device, source: Texture, name: string, properties: PaperProperties): Promise<Float32Array> {
    const graph = new RenderGraph(device, `PaperOverlayRelief-${name}`);
    graph.onResize(source.width, source.height);
    graph.addPass(new PaperOverlay(device, new Properties(properties as Record<string, PropertyValue>)), "P");
    graph.setInput("P.src", source);
    graph.markOutput("P.dst");
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("P.dst")!);
}

/** The frozen stack/3.1 kernel with the stack/3.1 constants (and its zero-strength copy); returns dst. */
async function renderReference(device: Device, kernel: ComputePass, source: Texture, properties: PaperProperties): Promise<Float32Array> {
    const constants = referenceConstants({ ...kReferenceDefaults, ...properties });
    if ((properties.strength ?? kReferenceDefaults.strength) === 0) return read(device, source);
    const flags = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
    const destination = device.createTexture2D(source.width, source.height, ResourceFormat.RGBA32Float, 1, 1, undefined, flags);
    const root = kernel.getRootVar();
    root["CB"]!["gFrameDim"] = [source.width, source.height];
    root["CB"]!["gStrength"] = constants.gStrength;
    root["CB"]!["gScale"] = constants.gScale;
    root["CB"]!["gSeed"] = constants.gSeed;
    root["CB"]!["gTint"] = constants.gTint;
    root["gSrc"] = source;
    root["gDst"] = destination;
    kernel.execute(device.renderContext, source.width, source.height);
    return read(device, destination);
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

gpuTest("PaperOverlay.reliefDefaultBitIdenticalToStack31Kernel", async ({ device }) => {
    expectEq(await gitBlobId(kPaperOverlayReferenceShader), kPaperOverlayReferenceBlob, "frozen reference kernel blob id");
    const kernel = ComputePass.create(device, {
        modules: [{ sources: [{ string: kPaperOverlayReferenceShader, path: "Tests/PaperOverlayReference.cs.slang" }] }],
        csEntry: "main",
    });
    const failures: string[] = [];
    let comparedWords = 0;
    for (const [width, height] of kFrameSizes) {
        const source = inputTexture(device, width, height);
        for (const testCase of kIdentityCases) {
            const label = `${testCase.name} ${width}x${height}`;
            const destination = await renderPass(device, source, label, testCase.properties);
            const reference = await renderReference(device, kernel, source, testCase.properties);
            const diff = differingWords(destination, reference);
            comparedWords += destination.length;
            if (diff > 0) failures.push(`${label}: dst differs in ${diff} words`);
        }
    }
    console.log(
        `# PaperOverlay default relief: ${kIdentityCases.length} parameter sets x ${kFrameSizes.length} frames, ${comparedWords} words`,
    );
    if (failures.length > 0) throw new Error(`PaperOverlay differs from the stack/3.1 kernel:\n${failures.join("\n")}`);
});

/** Per-channel relief term recovered from a strength-1 render: dst / (src * tint) - 1, over the colour channels. */
function recoveredRelief(destination: Float32Array, source: Float32Array, tint: readonly number[]): Float64Array {
    const term = new Float64Array((destination.length / 4) * 3);
    for (let pixel = 0; pixel < destination.length / 4; pixel++) {
        for (let channel = 0; channel < 3; channel++) {
            const index = pixel * 4 + channel;
            term[pixel * 3 + channel] = destination[index]! / (source[index]! * tint[channel]!) - 1;
        }
    }
    return term;
}

function rms(values: Float64Array): number {
    return Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length);
}

gpuTest("PaperOverlay.reliefScalesTheReliefTerm", async ({ device }) => {
    const [width, height] = kFrameSizes[0]!;
    const source = inputTexture(device, width, height);
    const sourceData = syntheticFrame(width, height);
    const tint = kReferenceDefaults.tint;
    const render = (relief: number): Promise<Float32Array> => renderPass(device, source, `relief-${relief}`, { strength: 1, relief });
    const renders: Float32Array[] = [];
    for (const relief of [0, 1, 3, kMaxPaperRelief, kMaxPaperRelief + 4]) renders.push(await render(relief));
    const [flat, unit, triple, maximum, beyond] = renders;

    // Relief 0 leaves only the tint; the default term is the documented ~6% RMS (0.16 and 0.12 uniform terms: 0.0577).
    const flatTerm = recoveredRelief(flat!, sourceData, tint);
    if (Math.max(...flatTerm.map(Math.abs)) > 1e-5)
        throw new Error(`relief 0 left a relief term of ${Math.max(...flatTerm.map(Math.abs))}`);
    const unitTerm = recoveredRelief(unit!, sourceData, tint);
    const unitRms = rms(unitTerm);
    if (unitRms < 0.05 || unitRms > 0.065) throw new Error(`default relief RMS ${unitRms.toFixed(4)} outside [0.05, 0.065]`);

    // Linear amplitude: relief 3 triples the term pixel for pixel.
    const tripleTerm = recoveredRelief(triple!, sourceData, tint);
    let worst = 0;
    for (let index = 0; index < unitTerm.length; index++) worst = Math.max(worst, Math.abs(tripleTerm[index]! - 3 * unitTerm[index]!));
    if (worst > 1e-4) throw new Error(`relief 3 is not three times relief 1 (worst deviation ${worst})`);
    console.log(`# PaperOverlay relief RMS: 1 -> ${unitRms.toFixed(4)}, 3 -> ${rms(tripleTerm).toFixed(4)}`);

    // The range keeps the paper factor positive (the shader's clamp never engages), and larger values clamp to it.
    if (maximum!.some((value, index) => index % 4 < 3 && !(value > 0)))
        throw new Error("the largest relief made the paper factor non-positive");
    if (differingWords(maximum!, beyond!) > 0) throw new Error(`relief above ${kMaxPaperRelief} was not clamped`);
});
