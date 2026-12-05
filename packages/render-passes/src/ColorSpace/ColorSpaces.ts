/**
 * Linear RGB colour spaces and the 3x3 conversions between them (A220).
 *
 * Every matrix is derived here from the published primaries and white point (RGB -> XYZ from the primaries, Bradford
 * chromatic adaptation when the white points differ), never typed in. The unit tests compare the result with the
 * published matrices (BT.709/BT.2087, Display P3, ACES S-2014-004 / Bradford). Values are linear; there is no transfer
 * function in this file.
 *
 * Primaries and white points:
 *  - Rec709:     ITU-R BT.709, D65 (0.3127, 0.3290). The engine's working space, Blender's `scene_linear`.
 *  - Rec2020:    ITU-R BT.2020, D65.
 *  - DisplayP3:  SMPTE EG 432-1 primaries, D65.
 *  - ACEScg:     ACES AP1 (S-2014-004), white (0.32168, 0.33767), the ACES white point (~D60).
 *  - ACES2065_1: ACES AP0 (SMPTE ST 2065-1), same white.
 */

import { RuntimeError } from "@web-falcor/falcor";

export type Mat3 = readonly [number, number, number, number, number, number, number, number, number];

export enum ColorSpace {
    Rec709 = 0,
    Rec2020 = 1,
    DisplayP3 = 2,
    ACEScg = 3,
    ACES2065_1 = 4,
}

interface Chromaticities {
    readonly r: readonly [number, number];
    readonly g: readonly [number, number];
    readonly b: readonly [number, number];
    readonly white: readonly [number, number];
}

const kD65: readonly [number, number] = [0.3127, 0.329];
const kACESWhite: readonly [number, number] = [0.32168, 0.33767];

const kChromaticities: Readonly<Record<ColorSpace, Chromaticities>> = {
    [ColorSpace.Rec709]: { r: [0.64, 0.33], g: [0.3, 0.6], b: [0.15, 0.06], white: kD65 },
    [ColorSpace.Rec2020]: { r: [0.708, 0.292], g: [0.17, 0.797], b: [0.131, 0.046], white: kD65 },
    [ColorSpace.DisplayP3]: { r: [0.68, 0.32], g: [0.265, 0.69], b: [0.15, 0.06], white: kD65 },
    [ColorSpace.ACEScg]: { r: [0.713, 0.293], g: [0.165, 0.83], b: [0.128, 0.044], white: kACESWhite },
    [ColorSpace.ACES2065_1]: { r: [0.7347, 0.2653], g: [0, 1], b: [0.0001, -0.077], white: kACESWhite },
};

export function mulMat3(a: Mat3, b: Mat3): Mat3 {
    const o = new Array<number>(9);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3]! * b[c]! + a[r * 3 + 1]! * b[3 + c]! + a[r * 3 + 2]! * b[6 + c]!;
    return o as unknown as Mat3;
}

export function invMat3(m: Mat3): Mat3 {
    const [a, b, c, d, e, f, g, h, i] = m as readonly number[] as [number, number, number, number, number, number, number, number, number];
    const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) throw new RuntimeError("ColorSpaces: singular matrix");
    const k = 1 / det;
    return [
        (e * i - f * h) * k, (c * h - b * i) * k, (b * f - c * e) * k,
        (f * g - d * i) * k, (a * i - c * g) * k, (c * d - a * f) * k,
        (d * h - e * g) * k, (b * g - a * h) * k, (a * e - b * d) * k,
    ];
}

const xyzOfXy = ([x, y]: readonly [number, number]): [number, number, number] => [x / y, 1, (1 - x - y) / y];

/** Linear RGB -> CIE XYZ (relative to the space's own white, Y = 1) from the chromaticities. */
export function rgbToXyz(space: ColorSpace): Mat3 {
    const ch = kChromaticities[space];
    const r = xyzOfXy(ch.r), g = xyzOfXy(ch.g), b = xyzOfXy(ch.b), w = xyzOfXy(ch.white);
    const primaries: Mat3 = [r[0], g[0], b[0], r[1], g[1], b[1], r[2], g[2], b[2]];
    const inv = invMat3(primaries);
    const s = [0, 1, 2].map((row) => inv[row * 3]! * w[0] + inv[row * 3 + 1]! * w[1] + inv[row * 3 + 2]! * w[2]) as [number, number, number];
    return [r[0] * s[0], g[0] * s[1], b[0] * s[2], r[1] * s[0], g[1] * s[1], b[1] * s[2], r[2] * s[0], g[2] * s[1], b[2] * s[2]];
}

/** Bradford cone response matrix (Lam 1985, as used by ICC, ACES and Blender/OCIO). */
const kBradford: Mat3 = [0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296];

/** XYZ -> XYZ Bradford adaptation from a source to a destination white (xy). Identity when the whites are equal. */
export function bradfordAdaptation(from: readonly [number, number], to: readonly [number, number]): Mat3 {
    if (from[0] === to[0] && from[1] === to[1]) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const cone = (xy: readonly [number, number]) => {
        const w = xyzOfXy(xy);
        return [0, 1, 2].map((row) => kBradford[row * 3]! * w[0] + kBradford[row * 3 + 1]! * w[1] + kBradford[row * 3 + 2]! * w[2]) as [number, number, number];
    };
    const s = cone(from), d = cone(to);
    const scale: Mat3 = [d[0] / s[0], 0, 0, 0, d[1] / s[1], 0, 0, 0, d[2] / s[2]];
    return mulMat3(invMat3(kBradford), mulMat3(scale, kBradford));
}

/** Row-major 3x3 taking linear `from` RGB to linear `to` RGB (column vectors: out = M * in). */
export function colorSpaceMatrix(from: ColorSpace, to: ColorSpace): Mat3 {
    const a = kChromaticities[from], b = kChromaticities[to];
    return mulMat3(invMat3(rgbToXyz(to)), mulMat3(bradfordAdaptation(a.white, b.white), rgbToXyz(from)));
}
