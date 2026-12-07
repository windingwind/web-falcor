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


/** Aggregates of an RGBA image (lit-pixel fraction, mean RGB, max RGB), for the logged native divergence. */
function stats(a: ArrayLike<number>, pixels: number): string {
    let lit = 0, total = 0, max = 0;
    for (let i = 0; i < pixels; i++) {
        const m = Math.max(a[i * 4]!, a[i * 4 + 1]!, a[i * 4 + 2]!);
        if (m > 0) lit++;
        total += a[i * 4]! + a[i * 4 + 1]! + a[i * 4 + 2]!;
        if (m > max) max = m;
    }
    return `lit=${(lit / pixels).toFixed(3)} mean=${(total / (pixels * 3)).toFixed(4)} max=${max.toFixed(2)}`;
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
    console.error(`# ${label} native divergence (Cycles > Falcor, A211 p2): meanAbs=${nat.mean.toExponential(2)} rel=${nat.rel.toExponential(2)} bad=${nat.bad}; web ${stats(web, size * size)}; native ${stats(native.data, size * size)}`);
    const golden = await requireGolden(name, web);
    expectEq(golden.length, size * size * 4, `golden ${name} size`);
    const g = imageDiff(web, golden, size);
    console.error(`# ${label} vs web golden: meanAbs=${g.mean.toExponential(2)} rel=${g.rel.toExponential(2)} bad=${g.bad}`);
    expectEq(g.mean < (o.meanBound ?? 5e-3), true, `${label}: radiance mean abs diff vs web golden ${g.mean}`);
    expectEq(g.bad < o.badBound, true, `${label}: bad pixels vs web golden ${g.bad}`);
}

/**
 * For oracle tests with their own measure (signed bias, MSE, block checks, ...): the web golden laid out like the native
 * EXR (rows bottom-up, native width/height), so the test's existing comparison code and its old bounds run unchanged against
 * the golden. The native divergence is logged (imageDiff measure) as in checkAgainstGolden.
 * `web`: the Float32Array the test compares (RGBA32F, size x size, web row order); `name`: unique golden file name.
 */
export async function goldenAsNative(
    name: string,
    label: string,
    web: Float32Array,
    native: { data: Float32Array; width: number; height: number },
): Promise<{ data: Float32Array; width: number; height: number }> {
    // The web output has the native capture's dimensions (square for most tests, w x h for the USD ones).
    const width = native.width;
    const height = native.height;
    expectEq(width * height * 4, web.length, `${label}: web output is the native capture's width x height RGBA`);
    let sum = 0, refSum = 0, bad = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const ai = (y * width + x) * 4, bi = ((height - 1 - y) * width + x) * 4;
            let pixelMax = 0;
            for (let c = 0; c < 3; c++) {
                const d = Math.abs(web[ai + c]! - native.data[bi + c]!);
                sum += d;
                refSum += Math.abs(native.data[bi + c]!);
                pixelMax = Math.max(pixelMax, d);
            }
            if (pixelMax > 0.05) bad++;
        }
    }
    console.error(`# ${label} native divergence (Cycles > Falcor, A211 p2): meanAbs=${(sum / (width * height * 3)).toExponential(2)} rel=${(sum / Math.max(refSum, 1e-6)).toExponential(2)} bad=${bad}; web ${stats(web, width * height)}; native ${stats(native.data, width * height)}`);
    const golden = await requireGolden(name, web);
    expectEq(golden.length, web.length, `golden ${name} size`);
    const data = new Float32Array(golden.length);
    for (let y = 0; y < height; y++) {
        const src = y * width * 4;
        const dst = (height - 1 - y) * width * 4;
        data.set(golden.subarray(src, src + width * 4), dst);
    }
    return { data, width, height };
}

/** Linear float -> sRGB byte, the encoding of the native 8-bit PNG oracles. */
function toSrgbByte(v: number): number {
    const c = Math.min(Math.max(v, 0), 1);
    return Math.round((c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055) * 255);
}

/**
 * Like goldenAsNative, for tests whose native oracle is an 8-bit sRGB PNG (RGBA bytes, rows top-down = web order):
 * returns the golden encoded as sRGB bytes in the PNG's layout, so the test's own MSE / byte-diff code runs unchanged.
 * `nat` (the decoded native PNG bytes) only feeds the logged native divergence (mean abs byte difference, RGB).
 */
export async function goldenAsSrgbBytes(name: string, label: string, web: Float32Array, nat: ArrayLike<number>): Promise<Uint8ClampedArray> {
    const px = web.length / 4;
    let sum = 0;
    if (nat.length === px * 4) {
        for (let i = 0; i < px; i++) for (let c = 0; c < 3; c++) sum += Math.abs(toSrgbByte(web[i * 4 + c]!) - nat[i * 4 + c]!);
    }
    console.error(`# ${label} native divergence (Cycles > Falcor, A211 p2): meanAbsByte=${(sum / (px * 3)).toFixed(3)}`);
    const golden = await requireGolden(name, web);
    expectEq(golden.length, web.length, `golden ${name} size`);
    const out = new Uint8ClampedArray(golden.length);
    for (let i = 0; i < px; i++) {
        for (let c = 0; c < 3; c++) out[i * 4 + c] = toSrgbByte(golden[i * 4 + c]!);
        out[i * 4 + 3] = 255;
    }
    return out;
}

/**
 * For tests that read an 8-bit target (RGBA8UnormSrgb readback bytes) and compare it with a native PNG: the golden holds
 * the bytes as exact float values (same .f32z format); returns them as bytes. `nat`: native PNG bytes (log only).
 */
export async function goldenAsBytes(name: string, label: string, web: Uint8Array, nat: ArrayLike<number>): Promise<Uint8Array> {
    let sum = 0;
    if (nat.length === web.length) for (let i = 0; i < web.length; i++) if (i % 4 !== 3) sum += Math.abs(web[i]! - nat[i]!);
    console.error(`# ${label} native divergence (Cycles > Falcor, A211 p2): meanAbsByte=${(sum / ((web.length / 4) * 3)).toFixed(3)}`);
    const asFloat = Float32Array.from(web);
    const golden = await requireGolden(name, asFloat);
    expectEq(golden.length, web.length, `golden ${name} size`);
    return Uint8Array.from(golden, (v) => Math.round(v));
}
