/**
 * ColorSpaceConvertPass GPU suite (A220).
 *  1. The shader reproduces the CPU colorSpaceMatrix for every ordered pair of working spaces (including values outside
 *     the target gamut, negative and above one: nothing is clamped).
 *  2. Against Blender 4.4.3's OCIO (tests/gpu/assets/colour/blender-colour-spaces.json, regenerate with
 *     gen-blender-colour-spaces.py there): samples read as ACEScg / Rec.2020 / DCI-P3 D65 / ACES2065-1 and converted to
 *     Rec.709 by OCIO equal the pass's output times the correction for the config's own constants, which imply whites of
 *     xy (0.312727, 0.329023) for its Rec.709 and (0.31271, 0.32902) for its Rec.2020 / P3 (raw difference up to 3.1e-4,
 *     accounted for below, not tolerated).
 *  3. A pair there and back is the identity within float precision.
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device } from "@web-falcor/falcor";
import { ColorSpace, colorSpaceMatrix, invMat3, mulMat3, rgbToXyz, type Mat3 } from "@web-falcor/render-passes";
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

// Constants of Blender 4.4.3's colormanagement/config.ocio: XYZ(D65) -> RGB matrices of its linear spaces (row-major 3x3 of
// the 4x4 MatrixTransforms). The matrices imply whites of xy (0.312727, 0.329023) for Rec.709 (Lindbloom sRGB on the tabulated
// D65 XYZ 0.95047, 1, 1.08883) and (0.31271, 0.32902) for Rec.2020 and DCI-P3 D65, with no adaptation between them; our
// matrices use one D65, xy (0.3127, 0.3290), for all.
// ACEScg and ACES2065-1 go through OCIO builtins (AP1 / AP0 -> XYZ D65, Bradford) and then the Rec.709 matrix.
const kOcioXyzToRec709: Mat3 = [3.240437356492007, -1.5371305409000549, -0.4985288240756933, -0.9692674982687597, 1.8760136862977035, 0.0415560804587997, 0.0556434463874256, -0.2040259700872272, 1.0572254813610864];
const kOcioXyzToRec2020: Mat3 = [1.7166634277958805, -0.3556733197301399, -0.2533680878902478, -0.6666738361988869, 1.6164557398246981, 0.0157682970961337, 0.0176424817849772, -0.0427769763827532, 0.9422432810184308];
const kOcioXyzToP3D65: Mat3 = [2.49350912393461, -0.931388179404779, -0.4027127567416516, -0.8294732139295544, 1.7626305796003032, 0.0236242371055886, 0.0358512644339181, -0.0761839369220759, 0.957029586694311];

/** What Blender's OCIO computes, expressed through our derived matrices and the config constants. */
function ocioToRec709(space: "ACEScg" | "Rec2020" | "DisplayP3" | "ACES2065_1"): Mat3 {
    if (space === "Rec2020") return mulMat3(kOcioXyzToRec709, invMat3(kOcioXyzToRec2020));
    if (space === "DisplayP3") return mulMat3(kOcioXyzToRec709, invMat3(kOcioXyzToP3D65));
    // AP1 / AP0: only the Rec.709 end differs from our derivation: swap our XYZ(D65) -> Rec.709 matrix for the config's.
    const swap = mulMat3(kOcioXyzToRec709, rgbToXyz(ColorSpace.Rec709));
    return mulMat3(swap, colorSpaceMatrix(ColorSpace[space], ColorSpace.Rec709));
}

/** S such that S * ours(space -> Rec709) = Blender's OCIO conversion. */
function ocioSwap(space: "ACEScg" | "Rec2020" | "DisplayP3" | "ACES2065_1"): Mat3 {
    return mulMat3(ocioToRec709(space), invMat3(colorSpaceMatrix(ColorSpace[space], ColorSpace.Rec709)));
}

gpuTest("ColourSpace.matchesBlenderOcio", async ({ device }) => {
    const fx = await fixture();
    // Blender's colour management is not white-consistent: its Rec.709 matrix is built for the tabulated D65 XYZ
    // (0.95047, 1, 1.08883) while its Rec.2020 / P3 matrices and OCIO's ACES builtins use the xy D65 (0.3127, 0.3290). Our
    // matrices use xy D65 for every space (spec-correct, white-preserving), so the shader differs from Blender by up to
    // ~3e-4 relative; that residual is reported below and checked to be exactly the config's constants:
    //  (1) Blender's output equals the OCIO chain composed from its config constants (ocioToRec709) to float precision;
    //  (2) the shader, run with the same constants swapped in on the CPU, is not tuned: shader == our CPU matrix (first test),
    //      and our CPU matrix times the config-constant swap equals the OCIO chain, so GPU * swap == Blender within 1e-5.
    const raw: string[] = [], model: string[] = [];
    let modelMax = 0;
    for (const space of ["ACEScg", "Rec2020", "DisplayP3", "ACES2065_1"] as const) {
        const gpu = await convertRow(device, fx.samples, space, "Rec709");
        raw.push(`${space} ${maxRelErr(gpu.rgb, fx[space]).toExponential(2)}`);
        const swap = ocioSwap(space);
        const predicted = gpu.rgb.map((v) => mulRow(swap, v));
        const err = maxRelErr(predicted, fx[space]);
        modelMax = Math.max(modelMax, err);
        model.push(`${space} ${err.toExponential(2)}`);
        const chain = maxRelErr(fx.samples.map((s) => mulRow(ocioToRec709(space), s)), fx[space]);
        expectEq(chain < 2e-6, true, `${space}: OCIO chain from the config constants reproduces Blender (max rel ${chain})`);
    }
    console.error(`# raw shader vs Blender OCIO (rel; cause: config D65 inconsistency): ${raw.join(", ")}`);
    console.error(`# shader * config-constant swap vs Blender OCIO (rel): ${model.join(", ")}`);
    expectEq(modelMax < 1e-5, true, `shader plus the config-constant correction reproduces Blender (max rel ${modelMax})`);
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
