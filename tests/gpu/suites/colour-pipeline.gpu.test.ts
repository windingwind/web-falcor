/**
 * Colour pipeline GPU suite (A188, P0-6).
 *  1. ToneMapper operators: the shader matches a CPU transcription of each operator (AgX, AgXPunchy, PBRNeutral, and
 *     upstream Aces unchanged), and AgX / PBR Neutral are scored against Blender 4.4.3's view transforms on the same
 *     linear samples (tests/gpu/assets/colour; regenerate with gen-blender-view-transforms.py there).
 *  2. AutoExposureHistogramPass: metered EV100 and exposure on synthetic images, percentile clipping, the EV clamp,
 *     temporal adaptation and its resets; ToneMapper applies the 'exposure' edge.
 *  3. ToneMapper with autoExposure refuses to compile without the 'exposure' edge (no hidden fallback).
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device, type PropertyValue } from "@web-falcor/falcor";
import { evalAgXBlenderOcioCpu, kAgXBlenderLookLabels, type AgXLookName } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

type RGB = [number, number, number];

interface BlenderFixture {
    samples: RGB[];
    AgX: RGB[];
    AgXLooks: Record<string, RGB[]>;
    "Khronos PBR Neutral": RGB[];
    Standard: RGB[];
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU transcriptions of ToneMapperDisplay.ps.slang (row-major matrices, mul(M, v)).

const mul = (m: number[], v: RGB): RGB => [
    m[0]! * v[0] + m[1]! * v[1] + m[2]! * v[2],
    m[3]! * v[0] + m[4]! * v[1] + m[5]! * v[2],
    m[6]! * v[0] + m[7]! * v[1] + m[8]! * v[2],
];
const map = (v: RGB, f: (x: number) => number): RGB => [f(v[0]), f(v[1]), f(v[2])];
const kRec709ToRec2020 = [0.627404, 0.329282, 0.0433136, 0.069097, 0.91954, 0.0113612, 0.0163916, 0.0880132, 0.895595];
const kRec2020ToRec709 = [1.660490295801, -0.58763910575, -0.072851598175, -0.124549970069, 1.132899922013, -0.008347964214, -0.018151118873, -0.100578723921, 1.118729878238];
const kAgXInset = [0.856627153315983, 0.0951212405381588, 0.0482516061458583, 0.137318972929847, 0.761241990602591, 0.101439036467562, 0.11189821299995, 0.0767994186031903, 0.811302368396859];
const kAgXOutset = [1.127100581814, -0.110606643097, -0.016493938718, -0.141329763498, 1.157823702216, -0.016493938718, -0.141329763498, -0.110606643097, 1.251936406595];
const kAgXMinEv = -12.47393, kAgXMaxEv = 4.026069;

function agx(color: RGB, punchy: boolean): RGB {
    let v = map(mul(kRec709ToRec2020, color), (x) => Math.max(0, x));
    v = mul(kAgXInset, v);
    v = map(v, (x) => Math.min(1, Math.max(0, (Math.log2(Math.max(x, 1e-10)) - kAgXMinEv) / (kAgXMaxEv - kAgXMinEv))));
    v = map(v, (x) => {
        const x2 = x * x, x4 = x2 * x2, x6 = x4 * x2;
        return -17.86 * x6 * x + 78.01 * x6 - 126.7 * x4 * x + 92.06 * x4 - 28.72 * x2 * x + 4.361 * x2 - 0.1718 * x + 0.002857;
    });
    if (punchy) {
        const luma = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
        v = map(v, (x) => luma + 1.4 * (Math.pow(x, 1.35) - luma));
    }
    v = map(mul(kAgXOutset, v), (x) => Math.pow(Math.max(0, x), 2.4));
    return mul(kRec2020ToRec709, v);
}

function pbrNeutral(input: RGB): RGB {
    const startCompression = 0.8 - 0.04, desaturation = 0.15;
    const x = Math.min(...input);
    const offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    let c = map(input, (v) => v - offset);
    const peak = Math.max(...c);
    if (peak < startCompression) return c;
    const d = 1 - startCompression;
    const newPeak = 1 - (d * d) / (peak + d - startCompression);
    c = map(c, (v) => (v * newPeak) / peak);
    const g = 1 - 1 / (desaturation * (peak - newPeak) + 1);
    return map(c, (v) => v * (1 - g) + newPeak * g);
}

function aces(input: RGB): RGB {
    return map(input, (v) => {
        const c = v * 0.6;
        return Math.min(1, Math.max(0, (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)));
    });
}

const saturate = (x: number) => Math.min(1, Math.max(0, x));
const srgbEncode = (x: number) => {
    const c = saturate(x);
    return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
};

// ---------------------------------------------------------------------------------------------------------------------

/** Runs ToneMapper over a row of linear samples and returns its clamped linear output. */
async function toneMapRow(
    device: Device,
    samples: RGB[],
    operator: string,
    extraProps: Record<string, PropertyValue> = {},
): Promise<RGB[]> {
    const data = new Float32Array(samples.length * 4);
    samples.forEach((s, i) => data.set([s[0], s[1], s[2], 1], i * 4));
    const src = device.createTexture2D(samples.length, 1, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "ToneMapRow");
    graph.addPass(createPass(device, "ToneMapper", new Properties({ operator, outputFormat: "RGBA32Float", clamp: true, ...extraProps })), "T");
    graph.markOutput("T.dst");
    graph.setInput("T.src", src);
    await graph.init();
    graph.onResize(samples.length, 1);
    graph.execute(device.renderContext);
    const out = new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("T.dst")!)).buffer);
    return samples.map((_, i) => [out[i * 4]!, out[i * 4 + 1]!, out[i * 4 + 2]!]);
}

async function blenderFixture(): Promise<BlenderFixture> {
    return (await (await fetch("/tests/gpu/assets/colour/blender-view-transforms.json")).json()) as BlenderFixture;
}

function maxAbs(a: RGB[], b: RGB[], f: (x: number) => number = (x) => x): number {
    let m = 0;
    a.forEach((v, i) => v.forEach((c, ch) => (m = Math.max(m, Math.abs(f(c) - f(b[i]![ch]!))))));
    return m;
}

/** 8-bit-scale error and PSNR of display-encoded values against Blender's. */
function displayError(linear: RGB[], blender: RGB[]): { max255: number; mean255: number; psnr: number } {
    let max = 0, sum = 0, sq = 0, n = 0;
    linear.forEach((v, i) =>
        v.forEach((c, ch) => {
            const d = srgbEncode(c) - blender[i]![ch]!;
            max = Math.max(max, Math.abs(d));
            sum += Math.abs(d);
            sq += d * d;
            n++;
        }),
    );
    return { max255: max * 255, mean255: (sum / n) * 255, psnr: 10 * Math.log10(1 / (sq / n)) };
}

gpuTest("ColourPipeline.toneMapperOperatorsMatchCpuTranscription", async ({ device }) => {
    const { samples } = await blenderFixture();
    const cases: [string, (c: RGB) => RGB][] = [
        ["AgX", (c) => agx(c, false)],
        ["AgXPunchy", (c) => agx(c, true)],
        ["PBRNeutral", pbrNeutral],
        ["Aces", aces],
    ];
    for (const [operator, reference] of cases) {
        const gpu = await toneMapRow(device, samples, operator);
        const cpu = samples.map((s) => map(reference(s), saturate));
        const err = maxAbs(gpu, cpu);
        console.error(`# ${operator}: max |gpu - cpu| = ${err.toExponential(2)} (linear)`);
        expectEq(err < 2e-4, true, `${operator} shader matches its CPU transcription (max ${err})`);
    }
    const plain = await toneMapRow(device, samples, "AgX");
    const punchy = await toneMapRow(device, samples, "AgXPunchy");
    expectEq(maxAbs(plain, punchy) > 0.02, true, "AgXPunchy applies its look");
});

gpuTest("ColourPipeline.toneMapperMatchesBlenderViewTransforms", async ({ device }) => {
    const fixture = await blenderFixture();
    // Khronos PBR Neutral: Blender evaluates the same curve through a 3D LUT (its interpolation is the residual).
    const neutral = displayError(await toneMapRow(device, fixture.samples, "PBRNeutral"), fixture["Khronos PBR Neutral"]);
    // AgX: Filament's analytic fit of the AgX sigmoid vs Blender's LUT (the LUT also restores purity on saturated
    // colours); greys stay close, saturated highlights differ most. Thresholds are the measured gap plus margin.
    const agxAll = displayError(await toneMapRow(device, fixture.samples, "AgX"), fixture.AgX);
    const greys = fixture.samples.slice(0, 73);
    const agxGreys = displayError(await toneMapRow(device, greys, "AgX"), fixture.AgX.slice(0, 73));
    // Standard view = clamped sRGB of the linear value = ToneMapper Linear.
    const standard = displayError(await toneMapRow(device, fixture.samples, "Linear"), fixture.Standard);
    for (const [name, e] of [["PBRNeutral", neutral], ["AgX", agxAll], ["AgX greys", agxGreys], ["Linear vs Standard", standard]] as const) {
        console.error(`# ${name} vs Blender: max ${e.max255.toFixed(2)}/255 mean ${e.mean255.toFixed(2)}/255 PSNR ${e.psnr.toFixed(1)} dB`);
    }
    expectEq(neutral.max255 < 3 && neutral.psnr > 50, true, `PBRNeutral within 3/255 of Blender (max ${neutral.max255})`);
    expectEq(agxGreys.max255 < 8, true, `AgX greys within 8/255 of Blender (max ${agxGreys.max255})`);
    expectEq(agxAll.psnr > 33 && agxAll.max255 < 45, true, `AgX overall PSNR ${agxAll.psnr} dB, max ${agxAll.max255}/255`);
    expectEq(standard.max255 < 0.6, true, `Linear matches Blender Standard (max ${standard.max255})`);
});

gpuTest("ColourPipeline.agxBlenderOcioMatchesBlender443AcrossAllLooks", async ({ device }) => {
    const fixture = await blenderFixture();
    // Verify all 10 Blender 4.4.3 AgX looks with explicit agxMode: "BlenderOCIO" (<= 1/255 display target).
    for (const [lookKey, blenderLabel] of Object.entries(kAgXBlenderLookLabels) as [AgXLookName, string][]) {
        const gpu = await toneMapRow(device, fixture.samples, "AgX", {
            agxMode: "BlenderOCIO",
            ...(lookKey !== "None" ? { agxLook: lookKey } : {}),
        });
        const cpu = fixture.samples.map((s) => map(evalAgXBlenderOcioCpu(s, lookKey), saturate));
        const gpuVsCpu = maxAbs(gpu, cpu);
        const vsBlender = displayError(gpu, fixture.AgXLooks[blenderLabel]!);
        console.error(
            `# AgX BlenderOCIO [${blenderLabel}]: max ${vsBlender.max255.toFixed(4)}/255 mean ${vsBlender.mean255.toFixed(4)}/255 ` +
            `PSNR ${vsBlender.psnr.toFixed(1)} dB |gpu-cpu|=${gpuVsCpu.toExponential(2)}`,
        );
        expectEq(gpuVsCpu < 2e-4, true, `AgX BlenderOCIO ${lookKey} matches CPU transcription (max ${gpuVsCpu})`);
        expectEq(
            vsBlender.max255 <= 1.0,
            true,
            `AgX BlenderOCIO ${blenderLabel} within <= 1/255 of Blender 4.4.3 (max ${vsBlender.max255}/255)`,
        );
    }
    // Also verify operator: "AgXPunchy" with agxMode: "BlenderOCIO" maps to Blender's "AgX - Punchy" look by default.
    const agxPunchyOp = await toneMapRow(device, fixture.samples, "AgXPunchy", { agxMode: "BlenderOCIO" });
    const punchyErr = displayError(agxPunchyOp, fixture.AgXLooks["AgX - Punchy"]!);
    expectEq(punchyErr.max255 <= 1.0, true, `AgXPunchy + BlenderOCIO matches Blender 'AgX - Punchy' <= 1/255 (max ${punchyErr.max255})`);
});

// ---------------------------------------------------------------------------------------------------------------------
// AutoExposureHistogramPass

const kBins = 64;
const kMinLogLum = -12, kMaxLogLum = 16;
const binCenter = (bin: number) => kMinLogLum + ((bin + 0.5) * (kMaxLogLum - kMinLogLum)) / kBins;
/** Lagarde: EV100 = log2(L * 100 / 12.5); exposure = 1 / (1.2 * 2^EV100). */
const ev100 = (logLum: number) => logLum + Math.log2(8);
const exposureOf = (ev: number) => 1 / (1.2 * Math.pow(2, ev));

interface Meter {
    graph: RenderGraph;
    src: ReturnType<Device["createTexture2D"]>;
    read: () => Promise<[number, number, number, number]>;
}

function greyImage(width: number, height: number, luminanceAt: (i: number) => number): Float32Array {
    const data = new Float32Array(width * height * 4);
    for (let i = 0; i < width * height; i++) {
        const l = luminanceAt(i);
        data.set([l, l, l, 1], i * 4);
    }
    return data;
}

async function meter(device: Device, width: number, height: number, data: Float32Array, props: Record<string, number> = {}): Promise<Meter> {
    const src = device.createTexture2D(width, height, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "Meter");
    graph.addPass(createPass(device, "AutoExposureHistogramPass", new Properties(props)), "AE");
    graph.markOutput("AE.exposure");
    graph.setInput("AE.color", src);
    await graph.init();
    graph.onResize(width, height);
    const read = async (): Promise<[number, number, number, number]> => {
        graph.execute(device.renderContext);
        const v = new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("AE.exposure")!)).buffer);
        return [v[0]!, v[1]!, v[2]!, v[3]!];
    };
    return { graph, src, read };
}

const close = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));

gpuTest("ColourPipeline.histogramMetersUniformImage", async ({ device }) => {
    // A uniform image at a bin centre meters exactly that luminance.
    const logLum = binCenter(40);
    const [exposure, ev, luminance, target] = await (await meter(device, 64, 48, greyImage(64, 48, () => Math.pow(2, logLum)))).read();
    console.error(`# uniform 2^${logLum.toFixed(4)}: exposure ${exposure} EV ${ev} L ${luminance} target ${target}`);
    expectEq(close(luminance, Math.pow(2, logLum), 1e-4), true, `metered luminance ${luminance}`);
    expectEq(close(ev, ev100(logLum), 1e-4) && close(target, ev, 1e-6), true, `EV100 ${ev} vs ${ev100(logLum)}`);
    expectEq(close(exposure, exposureOf(ev100(logLum)), 1e-4), true, `exposure ${exposure}`);
});

gpuTest("ColourPipeline.histogramClipsPercentiles", async ({ device }) => {
    // 10% black, 80% grey at bin 30, 10% very bright at bin 60. Window [10%, 95%]: black out, all grey, half the bright.
    const width = 100, height = 10, n = width * height;
    const grey = binCenter(30), bright = binCenter(60);
    const data = greyImage(width, height, (i) => (i < n * 0.1 ? 0 : i < n * 0.9 ? Math.pow(2, grey) : Math.pow(2, bright)));
    const [, ev, luminance] = await (await meter(device, width, height, data)).read();
    const expectedLog = (0.8 * grey + 0.05 * bright) / 0.85;
    console.error(`# percentile mean log2 L ${Math.log2(luminance)} expected ${expectedLog}`);
    expectEq(close(Math.log2(luminance), expectedLog, 1e-4), true, `clipped mean ${Math.log2(luminance)} vs ${expectedLog}`);
    expectEq(close(ev, ev100(expectedLog), 1e-4), true, `EV100 ${ev}`);
    // Without clipping (window [0, 1]) the black pixels pull the mean down to the bottom bin.
    const all = await (await meter(device, width, height, data, { lowPercentile: 0, highPercentile: 1 })).read();
    const unclippedLog = 0.1 * binCenter(0) + 0.8 * grey + 0.1 * bright;
    expectEq(close(Math.log2(all[2]), unclippedLog, 1e-4), true, `unclipped mean ${Math.log2(all[2])} vs ${unclippedLog}`);
});

gpuTest("ColourPipeline.histogramClampsEV", async ({ device }) => {
    const black = await (await meter(device, 32, 32, greyImage(32, 32, () => 0))).read();
    expectEq(black[1], -4, `black frame clamps to minEV (${black[1]})`);
    expectEq(close(black[0], exposureOf(-4), 1e-5), true, `black frame exposure ${black[0]}`);
    const sun = await (await meter(device, 32, 32, greyImage(32, 32, () => Math.pow(2, 15)))).read();
    expectEq(sun[1], 12, `bright frame clamps to maxEV (${sun[1]})`);
    const custom = await (await meter(device, 32, 32, greyImage(32, 32, () => Math.pow(2, 15)), { maxEV: 9 })).read();
    expectEq(custom[1], 9, `maxEV property (${custom[1]})`);
});

gpuTest("ColourPipeline.histogramAdaptsAndResets", async ({ device }) => {
    const width = 32, height = 32;
    const dark = binCenter(20), lit = binCenter(44);
    const m = await meter(device, width, height, greyImage(width, height, () => Math.pow(2, dark)), { speedUp: 0.5, speedDown: 0.25 });
    const first = await m.read();
    expectEq(close(first[1], ev100(dark), 1e-4), true, `first frame takes the target (${first[1]})`);

    const upload = (logLum: number) => m.src.setSubresourceBlob(0, 0, greyImage(width, height, () => Math.pow(2, logLum)));
    upload(lit);
    const up1 = await m.read();
    const expectedUp = ev100(lit) + (ev100(dark) - ev100(lit)) * Math.exp(-0.5);
    expectEq(close(up1[1], expectedUp, 1e-4) && close(up1[3], ev100(lit), 1e-4), true, `brightening adapts at speedUp: ${up1[1]} vs ${expectedUp}`);
    upload(dark);
    const down1 = await m.read();
    const expectedDown = ev100(dark) + (expectedUp - ev100(dark)) * Math.exp(-0.25);
    expectEq(close(down1[1], expectedDown, 1e-4), true, `darkening adapts at speedDown: ${down1[1]} vs ${expectedDown}`);

    // A property change takes the target again on the next frame.
    upload(lit);
    m.graph.getPass("AE")!.setProperties(new Properties({ speedUp: 0.1 }));
    const reset = await m.read();
    expectEq(close(reset[1], ev100(lit), 1e-4), true, `property change resets adaptation (${reset[1]})`);
});

gpuTest("ColourPipeline.toneMapperAppliesExposureEdge", async ({ device }) => {
    // Uniform grey at a bin centre: ToneMapper(Linear) output = L * 1 / (1.2 * L * 8) = 1 / 9.6, independent of L.
    const logLum = binCenter(46);
    const data = greyImage(16, 16, () => Math.pow(2, logLum));
    const src = device.createTexture2D(16, 16, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "AutoExposed");
    graph.addPass(createPass(device, "AutoExposureHistogramPass", new Properties()), "AE");
    graph.addPass(createPass(device, "ToneMapper", new Properties({ operator: "Linear", autoExposure: true, outputFormat: "RGBA32Float" })), "T");
    graph.addEdge("AE.exposure", "T.exposure");
    graph.markOutput("T.dst");
    graph.setInput("AE.color", src);
    graph.setInput("T.src", src);
    await graph.init();
    graph.onResize(16, 16);
    graph.execute(device.renderContext);
    const out = new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("T.dst")!)).buffer);
    expectEq(close(out[0]!, 1 / 9.6, 1e-4), true, `auto-exposed grey ${out[0]} vs ${1 / 9.6}`);
});

gpuTest("ColourPipeline.autoExposureWithoutEdgeFailsToCompile", async ({ device }) => {
    const src = device.createTexture2D(4, 4, ResourceFormat.RGBA32Float, 1, 1, new Float32Array(64).fill(1), ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "MissingExposure");
    graph.addPass(createPass(device, "ToneMapper", new Properties({ autoExposure: true })), "T");
    graph.markOutput("T.dst");
    graph.setInput("T.src", src);
    graph.onResize(4, 4);
    let message = "";
    try {
        await graph.init();
        graph.execute(device.renderContext);
    } catch (error) {
        message = error instanceof Error ? error.message : String(error);
    }
    expectEq(/Required input 'T\.exposure' is not connected|Required input 'exposure'/.test(message), true, `compile error names the missing edge: '${message}'`);
});

gpuTest("ColourPipeline.exposureInputRejectsInvalidSources", async ({ device }) => {
    const src = device.createTexture2D(16, 16, ResourceFormat.RGBA32Float, 1, 1, new Float32Array(16 * 16 * 4).fill(1), ResourceBindFlags.ShaderResource);
    const failure = async (build: (graph: RenderGraph) => void): Promise<string> => {
        const graph = new RenderGraph(device, "BadExposure");
        graph.addPass(createPass(device, "ToneMapper", new Properties({ autoExposure: true, outputFormat: "RGBA32Float" })), "T");
        graph.markOutput("T.dst");
        graph.setInput("T.src", src);
        build(graph);
        graph.onResize(16, 16);
        try {
            await graph.init();
            graph.execute(device.renderContext);
        } catch (error) {
            return error instanceof Error ? error.message : String(error);
        }
        return "";
    };
    // A full-size image edge (here another ToneMapper's output) is not an exposure texel.
    const edge = await failure((graph) => {
        graph.addPass(createPass(device, "ToneMapper", new Properties({ outputFormat: "RGBA32Float" })), "Other");
        graph.setInput("Other.src", src);
        graph.addEdge("Other.dst", "T.exposure");
    });
    expectEq(/'exposure' input must be a 1x1 single-layer single-sample RGBA32Float Texture2D .*got Texture2D 16x16 layers=1 samples=1 RGBA32Float/.test(edge), true, `full-size edge refused: '${edge}'`);
    // External bindings are checked the same way.
    const external = await failure((graph) => graph.setInput("T.exposure", src));
    expectEq(/got Texture2D 16x16 layers=1 samples=1 RGBA32Float/.test(external), true, `full-size external refused: '${external}'`);
    const halfTexel = device.createTexture2D(1, 1, ResourceFormat.RGBA16Float, 1, 1, new Uint16Array(4), ResourceBindFlags.ShaderResource);
    const format = await failure((graph) => graph.setInput("T.exposure", halfTexel));
    expectEq(/got Texture2D 1x1 layers=1 samples=1 RGBA16Float/.test(format), true, `wrong format refused: '${format}'`);
    // A real two-layer 1x1 RGBA32Float texture (its default view is 2d-array).
    const layered = device.createTexture2D(1, 1, ResourceFormat.RGBA32Float, 2, 1, undefined, ResourceBindFlags.ShaderResource);
    const array = await failure((graph) => graph.setInput("T.exposure", layered));
    expectEq(/got Texture2D 1x1 layers=2 samples=1 RGBA32Float/.test(array), true, `layered external refused: '${array}'`);
    // (WebGPU cannot multisample RGBA32Float, so the multisampled case is covered by the CPU contract only.)
    // A 1x1 RGBA32Float external texel is a valid source.
    const texel = device.createTexture2D(1, 1, ResourceFormat.RGBA32Float, 1, 1, new Float32Array([0.25, 0, 0, 0]), ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "ExternalExposure");
    graph.addPass(createPass(device, "ToneMapper", new Properties({ operator: "Linear", autoExposure: true, outputFormat: "RGBA32Float" })), "T");
    graph.markOutput("T.dst");
    graph.setInput("T.src", src);
    graph.setInput("T.exposure", texel);
    await graph.init();
    graph.onResize(16, 16);
    graph.execute(device.renderContext);
    const out = new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("T.dst")!)).buffer);
    expectEq(close(out[0]!, 0.25, 1e-6), true, `valid external exposure applied (${out[0]})`);
});

gpuTest("ColourPipeline.histogramSkipsNonFinitePixels", async ({ device }) => {
    // A grey at a bin centre mixed with NaN, +Inf and -Inf pixels (in single channels and all channels) meters as the
    // grey alone; an image with nothing finite meters the bottom of the range and clamps to minEV.
    const width = 16, height = 16, logLum = binCenter(36), grey = Math.pow(2, logLum);
    const data = greyImage(width, height, () => grey);
    const poison = [NaN, Infinity, -Infinity];
    for (let i = 0; i < 48; i++) {
        const pixel = i * 5;
        const v = poison[i % 3]!;
        if (i % 2) data.set([v, v, v, 1], pixel * 4);
        else data[pixel * 4 + (i % 3)] = v;
    }
    const [, ev, luminance] = await (await meter(device, width, height, data)).read();
    expectEq(close(luminance, grey, 1e-4) && close(ev, ev100(logLum), 1e-4), true, `mixed image meters the finite grey: L ${luminance} vs ${grey}, EV ${ev}`);
    const none = await (await meter(device, 4, 4, new Float32Array(64).fill(Infinity))).read();
    expectEq(none[1], -4, `all non-finite: EV clamps to minEV (${none[1]})`);
});
