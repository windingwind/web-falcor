/**
 * DisplayTransform GPU suite (A220).
 *  1. The shader matches a CPU transcription (colorSpaceMatrix, clip, transfer) for every display and two input spaces, in a
 *     float target (the OETF runs in the shader), including out-of-gamut, negative and above-one inputs.
 *  2. The sRGB-suffixed target (hardware OETF) equals the shader OETF into RGBA8Unorm within 1/255.
 *  3. ToneMapper(float, clamp) -> DisplayTransform(default) reproduces ToneMapper's own implicit sRGB output
 *     (outputFormat RGBA8UnormSrgb) byte for byte, which is what lets every default factory adopt the explicit node.
 *  4. Against Blender 4.4.3's Standard view on its sRGB, Display P3, Rec.1886 and Rec.2020 displays
 *     (tests/gpu/assets/colour/blender-display-devices.json; regenerate with gen-blender-display-devices.py).
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device } from "@web-falcor/falcor";
import { ColorSpace, colorSpaceMatrix } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

type RGB = [number, number, number];
type Display = "sRGB" | "DisplayP3" | "Rec1886" | "Rec2020" | "Linear";

const saturate = (x: number) => Math.min(1, Math.max(0, x));
const srgbOetf = (x: number) => (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055);

const kPrimaries: Record<Display, keyof typeof ColorSpace> = { sRGB: "Rec709", DisplayP3: "DisplayP3", Rec1886: "Rec709", Rec2020: "Rec2020", Linear: "Rec709" };

/** CPU transcription of DisplayTransform.ps.slang with the shader-side encoding. */
function cpuDisplay(c: RGB, inputSpace: keyof typeof ColorSpace, display: Display): RGB {
    const m = colorSpaceMatrix(ColorSpace[inputSpace], ColorSpace[kPrimaries[display]]);
    let v: RGB = [m[0] * c[0] + m[1] * c[1] + m[2] * c[2], m[3] * c[0] + m[4] * c[1] + m[5] * c[2], m[6] * c[0] + m[7] * c[1] + m[8] * c[2]];
    if (display === "Linear") return v;
    v = v.map(saturate) as RGB;
    const f = display === "sRGB" || display === "DisplayP3" ? srgbOetf : (x: number) => Math.pow(x, 1 / 2.4);
    return v.map(f) as RGB;
}

async function samplesOf(file: string): Promise<RGB[]> {
    return ((await (await fetch(`/tests/gpu/assets/colour/${file}`)).json()) as { samples: RGB[] }).samples;
}

/** Runs DisplayTransform over a row of samples; returns the raw bytes of dst. */
async function transformRow(device: Device, samples: RGB[], props: Record<string, string>): Promise<Float32Array | Uint8Array> {
    const data = new Float32Array(samples.length * 4);
    samples.forEach((s, i) => data.set([s[0], s[1], s[2], 1], i * 4));
    const src = device.createTexture2D(samples.length, 1, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "DisplayRow");
    graph.addPass(createPass(device, "DisplayTransform", new Properties(props as never)), "D");
    graph.markOutput("D.dst");
    graph.setInput("D.src", src);
    await graph.init();
    graph.onResize(samples.length, 1);
    graph.execute(device.renderContext);
    const buf = (await device.renderContext.readTextureSubresource(graph.getOutput("D.dst")!)).buffer;
    return props.outputFormat === "RGBA32Float" ? new Float32Array(buf) : new Uint8Array(buf);
}

const rgbAt = (a: ArrayLike<number>, i: number): RGB => [a[i * 4]!, a[i * 4 + 1]!, a[i * 4 + 2]!];

gpuTest("DisplayTransform.shaderMatchesCpuTranscription", async ({ device }) => {
    const samples = await samplesOf("blender-colour-spaces.json");
    for (const inputSpace of ["Rec709", "ACEScg"] as const) {
        for (const display of ["sRGB", "DisplayP3", "Rec1886", "Rec2020", "Linear"] as const) {
            const out = (await transformRow(device, samples, { inputSpace, display, outputFormat: "RGBA32Float" })) as Float32Array;
            let err = 0;
            samples.forEach((s, i) => {
                const ref = cpuDisplay(s, inputSpace, display);
                const got = rgbAt(out, i);
                // relative to max(1, |ref|): Linear keeps values up to 2^8
                ref.forEach((r, ch) => (err = Math.max(err, Math.abs(got[ch]! - r) / Math.max(1, Math.abs(r)))));
            });
            console.error(`# ${inputSpace} -> ${display}: max rel |gpu - cpu| = ${err.toExponential(2)}`);
            expectEq(err < 2e-5, true, `${inputSpace} -> ${display} shader matches its CPU transcription (max ${err})`);
        }
    }
});

gpuTest("DisplayTransform.hardwareSrgbEqualsShaderSrgb", async ({ device }) => {
    const samples = await samplesOf("blender-colour-spaces.json");
    for (const display of ["sRGB", "DisplayP3"] as const) {
        const hw = (await transformRow(device, samples, { display, outputFormat: "RGBA8UnormSrgb" })) as Uint8Array;
        const sh = (await transformRow(device, samples, { display, outputFormat: "RGBA8Unorm" })) as Uint8Array;
        let max = 0;
        for (let i = 0; i < samples.length * 4; i++) if (i % 4 !== 3) max = Math.max(max, Math.abs(hw[i]! - sh[i]!));
        console.error(`# ${display}: hardware sRGB target vs shader OETF, max ${max}/255`);
        expectEq(max <= 1, true, `${display}: hardware and shader encodings agree within 1/255 (max ${max})`);
    }
});

/** A 256x64 test image: a grey ramp (rows 0..15), ten hues over 2^-6..2^2 (rows 16..47) and a smooth colour field. */
function chart(): { w: number; h: number; data: Float32Array } {
    const w = 256, h = 64, data = new Float32Array(w * h * 4);
    const hues: RGB[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 0.5, 0.1], [0.2, 0.6, 1], [0.9, 0.2, 0.5], [0.3, 1, 0.3]];
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const t = x / (w - 1);
            let c: RGB;
            if (y < 16) { const v = Math.pow(2, -10 + 11 * t); c = [v, v, v]; }
            else if (y < 48) { const hh = hues[(y - 16) % 10]!, s = Math.pow(2, -6 + 8 * t); c = [hh[0] * s, hh[1] * s, hh[2] * s]; }
            else c = [t, 1 - t, (y - 48) / 16];
            data.set([c[0], c[1], c[2], 1], (y * w + x) * 4);
        }
    }
    return { w, h, data };
}

async function renderToneMapped(device: Device, withDisplayNode: boolean, intermediate: string, operator: string): Promise<Uint8Array> {
    const { w, h, data } = chart();
    const src = device.createTexture2D(w, h, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "ToneMapDisplay");
    const toneProps = withDisplayNode ? { operator, outputFormat: intermediate, clamp: true } : { operator, clamp: true };
    graph.addPass(createPass(device, "ToneMapper", new Properties(toneProps as never)), "T");
    let out = "T.dst";
    if (withDisplayNode) {
        graph.addPass(createPass(device, "DisplayTransform", new Properties({})), "D");
        graph.addEdge("T.dst", "D.src");
        out = "D.dst";
    }
    graph.markOutput(out);
    graph.setInput("T.src", src);
    await graph.init();
    graph.onResize(w, h);
    graph.execute(device.renderContext);
    return new Uint8Array((await device.renderContext.readTextureSubresource(graph.getOutput(out)!)).buffer);
}

gpuTest("DisplayTransform.reproducesToneMapperImplicitSrgb", async ({ device }) => {
    for (const operator of ["Linear", "AgX", "PBRNeutral", "Aces"]) {
        const implicit = await renderToneMapped(device, false, "", operator);
        for (const intermediate of ["RGBA32Float", "RGBA16Float"]) {
            const explicit = await renderToneMapped(device, true, intermediate, operator);
            let differing = 0, max = 0;
            for (let i = 0; i < implicit.length; i++) {
                const d = Math.abs(implicit[i]! - explicit[i]!);
                if (d) differing++;
                max = Math.max(max, d);
            }
            console.error(`# ${operator} via ${intermediate}: ${differing} of ${implicit.length} bytes differ, max ${max}/255`);
            if (intermediate === "RGBA32Float") expectEq(differing, 0, `${operator}: ToneMapper(RGBA32Float) -> DisplayTransform(default) is byte-identical to the implicit sRGB output`);
            else expectEq(max <= 1, true, `${operator}: RGBA16Float intermediate within 1/255 (max ${max})`);
        }
    }
});

gpuTest("DisplayTransform.matchesBlenderDisplayDevices", async ({ device }) => {
    const fx = (await (await fetch("/tests/gpu/assets/colour/blender-display-devices.json")).json()) as { samples: RGB[] } & Record<string, RGB[]>;
    // Blender: Standard view, 16-bit PNG. sRGB and Rec.1886 share the Rec.709 gamut; P3 and Rec.2020 add the gamut conversion
    // between Blender's whites (see colour-space.gpu.test.ts), hence the slightly wider bar.
    const cases: [Display, number][] = [["sRGB", 1], ["Rec1886", 1], ["DisplayP3", 2], ["Rec2020", 2]];
    for (const [display, bar] of cases) {
        const out = (await transformRow(device, fx.samples, { display, outputFormat: "RGBA32Float" })) as Float32Array;
        let max = 0;
        fx.samples.forEach((_, i) => {
            const got = rgbAt(out, i), ref = fx[display]![i]!;
            for (let ch = 0; ch < 3; ch++) max = Math.max(max, Math.abs(got[ch]! - ref[ch]!));
        });
        console.error(`# ${display}: max |gpu - Blender| = ${(max * 255).toFixed(3)}/255 (bar ${bar}/255)`);
        expectEq(max * 255 <= bar, true, `${display} within ${bar}/255 of Blender's Standard view (max ${(max * 255).toFixed(3)}/255)`);
    }
});
