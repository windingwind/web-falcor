/**
 * ColorSpaceConvertPass GPU suite (A220).
 *  1. The shader reproduces the CPU colorSpaceMatrix for every ordered pair of working spaces (including values outside
 *     the target gamut, negative and above one: nothing is clamped).
 *  2. Against Blender 4.4.3's OCIO (tests/gpu/assets/colour/blender-colour-spaces.json, regenerate with
 *     gen-blender-colour-spaces.py there): samples read as ACEScg / Rec.2020 / DCI-P3 D65 / ACES2065-1 and converted to
 *     Rec.709 by OCIO equal the pass's output from that space to Rec.709.
 *  3. A pair there and back is the identity within float precision.
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device } from "@web-falcor/falcor";
import { ColorSpace, colorSpaceMatrix } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

type RGB = [number, number, number];

interface SpaceFixture {
    samples: RGB[];
    ACEScg: RGB[];
    Rec2020: RGB[];
    DisplayP3: RGB[];
    ACES2065_1: RGB[];
}

const kSpaces = ["Rec709", "Rec2020", "DisplayP3", "ACEScg", "ACES2065_1"] as const;

/** Runs ColorSpaceConvertPass over a row of RGB samples (alpha 0.25 to check it is carried through). */
async function convertRow(device: Device, samples: RGB[], from: string, to: string): Promise<{ rgb: RGB[]; alpha: number[] }> {
    const data = new Float32Array(samples.length * 4);
    samples.forEach((s, i) => data.set([s[0], s[1], s[2], 0.25], i * 4));
    const src = device.createTexture2D(samples.length, 1, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = new RenderGraph(device, "ColorSpaceRow");
    graph.addPass(createPass(device, "ColorSpaceConvertPass", new Properties({ from, to, outputFormat: "RGBA32Float" })), "C");
    graph.markOutput("C.dst");
    graph.setInput("C.src", src);
    await graph.init();
    graph.onResize(samples.length, 1);
    graph.execute(device.renderContext);
    const out = new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("C.dst")!)).buffer);
    return {
        rgb: samples.map((_, i) => [out[i * 4]!, out[i * 4 + 1]!, out[i * 4 + 2]!]),
        alpha: samples.map((_, i) => out[i * 4 + 3]!),
    };
}

const mulRow = (m: readonly number[], v: RGB): RGB => [
    m[0]! * v[0] + m[1]! * v[1] + m[2]! * v[2],
    m[3]! * v[0] + m[4]! * v[1] + m[5]! * v[2],
    m[6]! * v[0] + m[7]! * v[1] + m[8]! * v[2],
];

/** Max error relative to max(1, |reference|), so the 2^8 samples are judged by float precision, not absolute size. */
function maxRelErr(a: RGB[], b: RGB[]): number {
    let m = 0;
    a.forEach((v, i) => v.forEach((c, ch) => (m = Math.max(m, Math.abs(c - b[i]![ch]!) / Math.max(1, Math.abs(b[i]![ch]!))))));
    return m;
}

async function fixture(): Promise<SpaceFixture> {
    return (await (await fetch("/tests/gpu/assets/colour/blender-colour-spaces.json")).json()) as SpaceFixture;
}

gpuTest("ColourSpace.shaderMatchesCpuMatrixForAllPairs", async ({ device }) => {
    const { samples } = await fixture();
    for (const from of kSpaces) {
        for (const to of kSpaces) {
            if (from === to) continue;
            const m = colorSpaceMatrix(ColorSpace[from], ColorSpace[to]);
            const gpu = await convertRow(device, samples, from, to);
            const err = maxRelErr(gpu.rgb, samples.map((s) => mulRow(m, s)));
            expectEq(err < 1e-5, true, `${from} -> ${to} shader matches colorSpaceMatrix (max rel ${err})`);
            expectEq(gpu.alpha.every((a) => a === 0.25), true, `${from} -> ${to} carries alpha through`);
        }
    }
    console.error("# 20 ordered pairs: shader == CPU matrix within 1e-5 (relative)");
});

gpuTest("ColourSpace.matchesBlenderOcio", async ({ device }) => {
    const fx = await fixture();
    // Blender's config.ocio stores its matrices rounded and adapts the ACES white with its own transform, so agreement is
    // ~1e-4 relative (below 0.1/255 in display terms), not float precision.
    const worst: string[] = [];
    let all = 0;
    for (const space of ["ACEScg", "Rec2020", "DisplayP3", "ACES2065_1"] as const) {
        const gpu = await convertRow(device, fx.samples, space, "Rec709");
        const err = maxRelErr(gpu.rgb, fx[space]);
        all = Math.max(all, err);
        worst.push(`${space} ${err.toExponential(2)}`);
    }
    console.error(`# max rel |gpu - Blender OCIO| to Rec709: ${worst.join(", ")}`);
    expectEq(all < 5e-4, true, `matches Blender OCIO within 5e-4 relative (${worst.join(", ")})`);
});

gpuTest("ColourSpace.roundTripIsIdentity", async ({ device }) => {
    const { samples } = await fixture();
    for (const space of ["Rec2020", "DisplayP3", "ACEScg", "ACES2065_1"] as const) {
        const there = await convertRow(device, samples, "Rec709", space);
        const back = await convertRow(device, there.rgb, space, "Rec709");
        const err = maxRelErr(back.rgb, samples);
        expectEq(err < 1e-4, true, `Rec709 -> ${space} -> Rec709 round trip (max rel ${err})`);
    }
});
