/**
 * Adobe/Iridas `.cube` 3D LUT parser and CPU trilinear reference (A428 / N2).
 *
 * Follows the `.cube` 1.0 specification used by Blender/OCIO and Unreal Engine:
 *  - `LUT_3D_SIZE N` (`2 <= N <= 65`), R-fastest ordering (`idx = r + N * (g + N * b)`).
 *  - Optional `TITLE "..."`, `DOMAIN_MIN r g b` (default `0 0 0`), `DOMAIN_MAX r g b` (default `1 1 1`).
 *  - Rejects `LUT_1D_SIZE`, unknown header keywords, non-finite values, or mismatched table length.
 */

export const kMinCubeLutSize = 2;
export const kMaxCubeLutSize = 65;

export interface ParsedCubeLut {
    readonly title: string;
    readonly size: number;
    readonly domainMin: readonly [number, number, number];
    readonly domainMax: readonly [number, number, number];
    /** Packed RGBA32Float entries (`size^3 * 4` floats), R-fastest (`r + size * (g + size * b)`). */
    readonly data: Float32Array;
}

function parseTriple(tokens: readonly string[], label: string, lineNo: number): [number, number, number] {
    if (tokens.length !== 3) {
        throw new Error(`CubeLut line ${lineNo}: ${label} requires 3 numbers, got ${tokens.length}`);
    }
    const vals = tokens.map(Number);
    if (vals.some((v) => !Number.isFinite(v))) {
        throw new Error(`CubeLut line ${lineNo}: ${label} values must be finite numbers`);
    }
    return [vals[0]!, vals[1]!, vals[2]!];
}

/** Parses and strictly validates an Adobe/Iridas `.cube` 3D LUT file string. */
export function parseCubeLut(text: string): ParsedCubeLut {
    if (typeof text !== "string" || text.trim().length === 0) {
        throw new Error("CubeLut: input must be a non-empty .cube string");
    }
    let title = "";
    let size = 0;
    let domainMin: [number, number, number] = [0, 0, 0];
    let domainMax: [number, number, number] = [1, 1, 1];
    const entries: number[] = [];

    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
        const lineNo = i + 1;
        const raw = lines[i]!;
        const hashIdx = raw.indexOf("#");
        const stripped = (hashIdx >= 0 ? raw.slice(0, hashIdx) : raw).trim();
        if (stripped.length === 0) continue;

        const first = stripped.split(/\s+/, 1)[0]!;
        if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(first)) {
            const parts = stripped.split(/\s+/);
            const [r, g, b] = parseTriple(parts, "RGB entry", lineNo);
            entries.push(r, g, b, 1);
            continue;
        }

        if (entries.length > 0) {
            throw new Error(`CubeLut line ${lineNo}: header keyword '${first}' cannot appear after LUT data`);
        }

        const upper = first.toUpperCase();
        if (upper === "TITLE") {
            const rest = stripped.slice(first.length).trim();
            title = rest.replace(/^"(.*)"$/, "$1");
        } else if (upper === "LUT_3D_SIZE") {
            const parts = stripped.split(/\s+/);
            if (parts.length !== 2) throw new Error(`CubeLut line ${lineNo}: LUT_3D_SIZE expects 1 integer`);
            const n = Number(parts[1]);
            if (!Number.isInteger(n) || n < kMinCubeLutSize || n > kMaxCubeLutSize) {
                throw new Error(`CubeLut line ${lineNo}: LUT_3D_SIZE must be an integer in [${kMinCubeLutSize}, ${kMaxCubeLutSize}], got ${parts[1]}`);
            }
            size = n;
        } else if (upper === "LUT_1D_SIZE") {
            throw new Error(`CubeLut line ${lineNo}: LUT_1D_SIZE is not supported; supply a 3D .cube LUT (LUT_3D_SIZE)`);
        } else if (upper === "DOMAIN_MIN") {
            domainMin = parseTriple(stripped.split(/\s+/).slice(1), "DOMAIN_MIN", lineNo);
        } else if (upper === "DOMAIN_MAX") {
            domainMax = parseTriple(stripped.split(/\s+/).slice(1), "DOMAIN_MAX", lineNo);
        } else {
            throw new Error(`CubeLut line ${lineNo}: unknown keyword '${first}'`);
        }
    }

    if (size === 0) {
        throw new Error("CubeLut: missing required LUT_3D_SIZE header");
    }
    for (let c = 0; c < 3; c++) {
        if (!(domainMax[c]! > domainMin[c]!)) {
            throw new Error(`CubeLut: DOMAIN_MAX[${c}] (${domainMax[c]}) must be > DOMAIN_MIN[${c}] (${domainMin[c]})`);
        }
    }
    const expectedEntries = size * size * size;
    const actualEntries = entries.length / 4;
    if (actualEntries !== expectedEntries) {
        throw new Error(`CubeLut: expected ${expectedEntries} RGB entries for LUT_3D_SIZE ${size}, got ${actualEntries}`);
    }
    return {
        title,
        size,
        domainMin,
        domainMax,
        data: new Float32Array(entries),
    };
}

/** Trilinearly samples a `ParsedCubeLut` at an input RGB triple (exact CPU reference). */
export function sampleCubeLutCpu(lut: ParsedCubeLut, rgb: readonly [number, number, number]): [number, number, number] {
    const n = lut.size;
    const maxIdx = n - 1;
    const u = [0, 1, 2].map((c) => {
        const norm = (rgb[c]! - lut.domainMin[c]!) / (lut.domainMax[c]! - lut.domainMin[c]!);
        return Math.min(1, Math.max(0, norm)) * maxIdx;
    });
    const i0 = u.map((v) => Math.floor(v));
    const i1 = i0.map((v) => Math.min(v + 1, maxIdx));
    const w1 = [u[0]! - i0[0]!, u[1]! - i0[1]!, u[2]! - i0[2]!];
    const w0 = [1 - w1[0]!, 1 - w1[1]!, 1 - w1[2]!];

    const out: [number, number, number] = [0, 0, 0];
    for (let corner = 0; corner < 8; corner++) {
        const bx = corner & 1;
        const by = (corner >> 1) & 1;
        const bz = (corner >> 2) & 1;
        const w = (bx ? w1[0]! : w0[0]!) * (by ? w1[1]! : w0[1]!) * (bz ? w1[2]! : w0[2]!);
        const rx = bx ? i1[0]! : i0[0]!;
        const gy = by ? i1[1]! : i0[1]!;
        const bzIdx = bz ? i1[2]! : i0[2]!;
        const off = (rx + n * (gy + n * bzIdx)) * 4;
        out[0] += w * lut.data[off]!;
        out[1] += w * lut.data[off + 1]!;
        out[2] += w * lut.data[off + 2]!;
    }
    return out;
}
