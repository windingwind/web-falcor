/**
 * Web goldens for the native-oracle tests that A211 phase 2 deliberately moved from Falcor's StandardBSDF to Cycles'
 * Principled energy model (precedence Cycles > Falcor). Conductor ruling, option B:
 *  1. the test compares the web render with a golden rendered once from the reviewed phase-2 pin, at the OLD bounds
 *     (so it keeps its sensitivity to infrastructure regressions: LightBVH, power sampling, env sampling, SAH builders);
 *  2. the comparison with the native Falcor render stays as a named, logged divergence ("# <label> native divergence");
 *  3. deterministic tests (BSDFIntegrator) carry the new expected values beside the native ones.
 * Goldens live in tests/oracle/out-web-golden/a211-p2/<name>.f32z: gzip of the Float32Array the test reads from the
 * graph output (RGBA32F, size x size, web row order). The extension is .f32z, not .gz: Vite serves .gz as an encoded body. A missing golden is an error that prints the golden
 * (`# WEB_GOLDEN_B64 <name> <base64>`) so it can be produced on the reviewed pin and committed.
 */

import { expectEq } from "../harness/registry.js";

const kDir = "/tests/oracle/out-web-golden/a211-p2";

async function gzip(bytes: Uint8Array): Promise<Uint8Array> {
    const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new CompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function loadGolden(name: string): Promise<Float32Array | null> {
    const res = await fetch(`${kDir}/${name}.f32z`);
    if (!res.ok) return null;
    const stream = res.body!.pipeThrough(new DecompressionStream("gzip"));
    return new Float32Array(await new Response(stream).arrayBuffer());
}

function base64(bytes: Uint8Array): string {
    let s = "";
    for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(s);
}

/** Mean abs RGB difference, and pixels whose largest channel difference exceeds 0.05 (the oracle tests' measure). */
export function imageDiff(a: Float32Array, b: Float32Array, size: number, bIndex: (x: number, y: number) => number = (x, y) => (y * size + x) * 4) {
    let sum = 0, refSum = 0, bad = 0;
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const ai = (y * size + x) * 4, bi = bIndex(x, y);
            let pixelMax = 0;
            for (let c = 0; c < 3; c++) {
                const d = Math.abs(a[ai + c]! - b[bi + c]!);
                sum += d;
                refSum += Math.abs(b[bi + c]!);
                pixelMax = Math.max(pixelMax, d);
            }
            if (pixelMax > 0.05) bad++;
        }
    }
    return { mean: sum / (size * size * 3), rel: sum / Math.max(refSum, 1e-6), bad };
}

/** The golden (or an error that prints it) for the web render `web`. */
export async function requireGolden(name: string, web: Float32Array): Promise<Float32Array> {
    const golden = await loadGolden(name);
    if (golden) return golden;
    console.error(`# WEB_GOLDEN_B64 ${name} ${base64(await gzip(new Uint8Array(web.buffer, web.byteOffset, web.byteLength)))}`);
    throw new Error(`web golden ${name} is missing (printed as WEB_GOLDEN_B64; commit it to tests/oracle/out-web-golden/a211-p2/${name}.f32z)`);
}

/**
 * Golden comparison at the old bounds, plus the logged native divergence.
 * `native`: the native Falcor EXR (rows bottom-up); `limits`: the test's old mean bound and bad-pixel bound.
 */
export async function checkAgainstGolden(o: {
    name: string;
    label: string;
    web: Float32Array;
    size: number;
    native: { data: Float32Array; width: number; height: number };
    meanBound?: number;
    badBound: number;
}): Promise<void> {
    const { name, label, web, size, native } = o;
    const nat = imageDiff(web, native.data, size, (x, y) => ((native.height - 1 - y) * native.width + x) * 4);
    console.error(`# ${label} native divergence (Cycles > Falcor, A211 p2): meanAbs=${nat.mean.toExponential(2)} rel=${nat.rel.toExponential(2)} bad=${nat.bad}`);
    const golden = await requireGolden(name, web);
    expectEq(golden.length, size * size * 4, `golden ${name} size`);
    const g = imageDiff(web, golden, size);
    console.error(`# ${label} vs web golden: meanAbs=${g.mean.toExponential(2)} rel=${g.rel.toExponential(2)} bad=${g.bad}`);
    expectEq(g.mean < (o.meanBound ?? 5e-3), true, `${label}: radiance mean abs diff vs web golden ${g.mean}`);
    expectEq(g.bad < o.badBound, true, `${label}: bad pixels vs web golden ${g.bad}`);
}
