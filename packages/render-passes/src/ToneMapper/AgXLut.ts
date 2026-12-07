/**
 * Clean-room deterministic AgX OCIO 3D LUT generator and CPU reference evaluator (A411 / G55).
 *
 * Generates the two 3D LUTs used by Blender 4.4.3's OpenColorIO AgX view transform directly from
 * published colorimetric specifications — without copying or redistributing prebaked .cube files:
 *  1. `luminance_compensation_bt2020` (37^3 RGBA16Float over FilmLight E-Gamut lg2 [-12.47393, 12.5260688117]):
 *     offsets negative linear BT.2020 tristimulus components and applies 50% CIE 2012 2-deg physiological
 *     luminance compensation ([0.2658180370250449, 0.59846986045365, 0.1357121025213052]), re-encoded as E-Gamut lg2.
 *  2. `AgX_Base_sRGB` (57^3 RGBA16Float over FilmLight E-Gamut lg2 [-12.47393, 12.5260688117]):
 *     BT.2020 low-side compensation -> AgX inset primary rotation ([3, -1, -2] deg, [0.4, 0.22, 0.13] inset) ->
 *     16.5-stop log2 domain [-10, +6.5] around 0.18 -> Troy Sobotka's MIT AgX hyperbolic sigmoid
 *     (pivot 10/16.5 -> 0.18^(1/2.4), slope 2.4, power 1.5, unclamped highlight shoulder) -> 2.4 linearisation ->
 *     40% HSV hue restoration -> outset ([0.4, 0.22, 0.04]) -> BT.709 80% CIE 2012 low-side compensation ->
 *     closed-domain [0, 1] 1/2.4 transfer encoding.
 *
 * Look math (`None`, `Punchy`, `Greyscale`, and the seven contrast looks) follows OpenColorIO v2's
 * BSD-3-Clause `GradingToneOpShader` (quadratic B-spline shadow curve) and `GradingPrimaryOpShader` (log contrast
 * around pivot 0.4 and BT.709 luma saturation); see THIRD-PARTY-NOTICES.md.
 */

export const kAgXBaseLutSize = 57;
export const kAgXLumCompLutSize = 37;

export const kAgXOcioMinEv = -12.47393;
export const kAgXOcioMaxEv = 12.5260688117;
const kAgXOcioSpanEv = kAgXOcioMaxEv - kAgXOcioMinEv; // 24.9999988117
const kFltMin = 1.17549435e-38;

const kAgXCurveMinEv = Math.log2(0.18 * Math.pow(2, -10));
const kAgXCurveMaxEv = Math.log2(0.18 * Math.pow(2, 6.5));
const kAgXCurveSpanEv = kAgXCurveMaxEv - kAgXCurveMinEv; // 16.5

export type AgXLookName =
    | "None"
    | "Punchy"
    | "Greyscale"
    | "VeryHighContrast"
    | "HighContrast"
    | "MediumHighContrast"
    | "BaseContrast"
    | "MediumLowContrast"
    | "LowContrast"
    | "VeryLowContrast";

export const kAgXBlenderLookLabels: Readonly<Record<AgXLookName, string>> = {
    None: "None",
    Punchy: "AgX - Punchy",
    Greyscale: "AgX - Greyscale",
    VeryHighContrast: "AgX - Very High Contrast",
    HighContrast: "AgX - High Contrast",
    MediumHighContrast: "AgX - Medium High Contrast",
    BaseContrast: "AgX - Base Contrast",
    MediumLowContrast: "AgX - Medium Low Contrast",
    LowContrast: "AgX - Low Contrast",
    VeryLowContrast: "AgX - Very Low Contrast",
};

type Vec2 = readonly [number, number];
type Vec3 = readonly [number, number, number];
type Mat3 = readonly [number, number, number, number, number, number, number, number, number];

function mat3Mul(a: Mat3, b: Mat3): Mat3 {
    return [
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
        a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
        a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
        a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
        a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
        a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
        a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    ];
}

function mat3Inv(m: Mat3): Mat3 {
    const c00 = m[4] * m[8] - m[5] * m[7];
    const c01 = -(m[3] * m[8] - m[5] * m[6]);
    const c02 = m[3] * m[7] - m[4] * m[6];
    const c10 = -(m[1] * m[8] - m[2] * m[7]);
    const c11 = m[0] * m[8] - m[2] * m[6];
    const c12 = -(m[0] * m[7] - m[1] * m[6]);
    const c20 = m[1] * m[5] - m[2] * m[4];
    const c21 = -(m[0] * m[5] - m[2] * m[3]);
    const c22 = m[0] * m[4] - m[1] * m[3];
    const det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    const invDet = 1 / det;
    return [
        c00 * invDet, c10 * invDet, c20 * invDet,
        c01 * invDet, c11 * invDet, c21 * invDet,
        c02 * invDet, c12 * invDet, c22 * invDet,
    ];
}

function mat3Vec(m: Mat3, v: Vec3): [number, number, number] {
    return [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ];
}

function vec3Dot(a: Vec3, b: Vec3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function primariesToXyz(primaries: readonly [Vec2, Vec2, Vec2], white: Vec2): Mat3 {
    const cols = primaries.map(([x, y]) => [x / y, 1, (1 - x - y) / y] as const);
    const P: Mat3 = [
        cols[0]![0], cols[1]![0], cols[2]![0],
        cols[0]![1], cols[1]![1], cols[2]![1],
        cols[0]![2], cols[1]![2], cols[2]![2],
    ];
    const W: Vec3 = [white[0] / white[1], 1, (1 - white[0] - white[1]) / white[1]];
    const S = mat3Vec(mat3Inv(P), W);
    return [
        P[0] * S[0], P[1] * S[1], P[2] * S[2],
        P[3] * S[0], P[4] * S[1], P[5] * S[2],
        P[6] * S[0], P[7] * S[1], P[8] * S[2],
    ];
}

function rotateAndInsetPrimaries(
    basePrimaries: readonly [Vec2, Vec2, Vec2],
    white: Vec2,
    rotationsDeg: Vec3,
    insets: Vec3,
    invert: boolean,
): Mat3 {
    const outPrimaries: [Vec2, Vec2, Vec2] = [[0, 0], [0, 0], [0, 0]];
    for (let i = 0; i < 3; i++) {
        const th = (rotationsDeg[i]! * Math.PI) / 180;
        const px = basePrimaries[i]![0] - white[0];
        const py = basePrimaries[i]![1] - white[1];
        const dx = Math.cos(th) * px - Math.sin(th) * py;
        const dy = Math.sin(th) * px + Math.cos(th) * py;
        let tUse = 1;
        if (Math.abs(rotationsDeg[i]!) > 1e-12) {
            let bestT = Number.POSITIVE_INFINITY;
            for (const j of [(i + 1) % 3, (i + 2) % 3]) {
                const ax = basePrimaries[i]![0], ay = basePrimaries[i]![1];
                const bx = basePrimaries[j]![0] - ax, by = basePrimaries[j]![1] - ay;
                // Solve [dx, -bx; dy, -by] * [t; u] = [ax - wx; ay - wy]
                const det = dx * (-by) - (-bx) * dy;
                if (Math.abs(det) < 1e-12) continue;
                const rx = ax - white[0], ry = ay - white[1];
                const t = (rx * (-by) - (-bx) * ry) / det;
                const u = (dx * ry - rx * dy) / det;
                if (t > 0 && u >= -1e-9 && u <= 1 + 1e-9 && t < bestT) bestT = t;
            }
            tUse = bestT;
        }
        const s = insets[i]!;
        const rotX = white[0] + tUse * dx;
        const rotY = white[1] + tUse * dy;
        outPrimaries[i] = [(1 - s) * rotX + s * white[0], (1 - s) * rotY + s * white[1]];
    }
    const m = mat3Mul(mat3Inv(primariesToXyz(basePrimaries, white)), primariesToXyz(outPrimaries, white));
    return invert ? mat3Inv(m) : m;
}

const kD65: Vec2 = [0.3127, 0.3290];
const kPrimaries709: readonly [Vec2, Vec2, Vec2] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
const kPrimaries2020: readonly [Vec2, Vec2, Vec2] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];
const kPrimariesEGamut: readonly [Vec2, Vec2, Vec2] = [[0.8000, 0.3177], [0.1800, 0.9000], [0.0650, -0.0805]];

const kM709 = primariesToXyz(kPrimaries709, kD65);
const kM2020 = primariesToXyz(kPrimaries2020, kD65);
const kMEGamut = primariesToXyz(kPrimariesEGamut, kD65);

export const kMat709ToEGamut: Mat3 = mat3Mul(mat3Inv(kMEGamut), kM709);
export const kMatEGamutTo2020: Mat3 = mat3Mul(mat3Inv(kM2020), kMEGamut);
export const kMat2020ToEGamut: Mat3 = mat3Mul(mat3Inv(kMEGamut), kM2020);
export const kMat2020To709: Mat3 = mat3Mul(mat3Inv(kM709), kM2020);

export const kMatAgXInset: Mat3 = rotateAndInsetPrimaries(kPrimaries709, kD65, [3, -1, -2], [0.4, 0.22, 0.13], false);
export const kMatAgXInsetInv: Mat3 = mat3Inv(kMatAgXInset);
export const kMatAgXOutset: Mat3 = rotateAndInsetPrimaries(kPrimaries709, kD65, [0, 0, 0], [0.4, 0.22, 0.04], true);

export const kMatEGamutToInset2020: Mat3 = mat3Mul(kMatAgXInset, kMatEGamutTo2020);
export const kMatInset2020ToEGamut: Mat3 = mat3Mul(kMat2020ToEGamut, kMatAgXInsetInv);

/** CIE 2012 2-degree physiological luminance weights in BT.2020 (published in AgX Greyscale & False Color). */
export const kW2012Rec2020: Vec3 = [0.2658180370250449, 0.59846986045365, 0.1357121025213052];
/** CIE 2012 2-degree physiological luminance weights mapped to BT.709 via XYZ. */
const kW2012Xyz: Vec3 = (() => {
    const inv = mat3Inv(kM2020);
    return [
        kW2012Rec2020[0] * inv[0] + kW2012Rec2020[1] * inv[3] + kW2012Rec2020[2] * inv[6],
        kW2012Rec2020[0] * inv[1] + kW2012Rec2020[1] * inv[4] + kW2012Rec2020[2] * inv[7],
        kW2012Rec2020[0] * inv[2] + kW2012Rec2020[1] * inv[5] + kW2012Rec2020[2] * inv[8],
    ];
})();
export const kW2012Rec709: Vec3 = [
    kW2012Xyz[0] * kM709[0] + kW2012Xyz[1] * kM709[3] + kW2012Xyz[2] * kM709[6],
    kW2012Xyz[0] * kM709[1] + kW2012Xyz[1] * kM709[4] + kW2012Xyz[2] * kM709[7],
    kW2012Xyz[0] * kM709[2] + kW2012Xyz[1] * kM709[5] + kW2012Xyz[2] * kM709[8],
];
const kLuma709: Vec3 = [0.2126, 0.7152, 0.0722];

function ocioLg2FwdScalar(x: number): number {
    return (Math.log2(Math.max(x, kFltMin)) - kAgXOcioMinEv) / kAgXOcioSpanEv;
}

function ocioLg2InvScalar(y: number): number {
    return Math.pow(2, y * kAgXOcioSpanEv + kAgXOcioMinEv);
}

function ocioLg2Fwd(v: Vec3): [number, number, number] {
    return [ocioLg2FwdScalar(v[0]), ocioLg2FwdScalar(v[1]), ocioLg2FwdScalar(v[2])];
}

function ocioLg2Inv(v: Vec3): [number, number, number] {
    return [ocioLg2InvScalar(v[0]), ocioLg2InvScalar(v[1]), ocioLg2InvScalar(v[2])];
}

function compensateLowSide(rgb: Vec3, weights: Vec3, strength: number): [number, number, number] {
    const m = Math.min(rgb[0], rgb[1], rgb[2]);
    if (m >= 0) return [rgb[0], rgb[1], rgb[2]];
    const off: Vec3 = [rgb[0] - m, rgb[1] - m, rgb[2] - m];
    const yOrig = Math.max(vec3Dot(rgb, weights), 0);
    const yOff = Math.max(vec3Dot(off, weights), 1e-12);
    const ratio = (1 - strength) + strength * (yOrig / yOff);
    return [Math.max(off[0] * ratio, 0), Math.max(off[1] * ratio, 0), Math.max(off[2] * ratio, 0)];
}

// Precomputed AgX hyperbolic sigmoid constants (Troy Sobotka, MIT):
const kSigPx = 10 / 16.5;
const kSigPy = Math.pow(0.18, 1 / 2.4);
const kSigSlope = 2.4;
const kSigPower = 1.5;
const kSigTs = Math.pow(
    (Math.pow(kSigSlope * (kSigPx / kSigPy), kSigPower) - 1) * Math.pow(kSigSlope * kSigPx, -kSigPower),
    -1 / kSigPower,
);
const kSigSs = Math.pow(
    (Math.pow(kSigSlope * ((1 - kSigPx) / (1 - kSigPy)), kSigPower) - 1) * Math.pow(kSigSlope * (1 - kSigPx), -kSigPower),
    -1 / kSigPower,
);

function agxSigmoidUnclamped(x: number): number {
    const dx = kSigSlope * (x - kSigPx);
    let out: number;
    if (x < kSigPx) {
        const mr = -dx / kSigTs;
        out = kSigPy - kSigTs * (mr / Math.pow(1 + Math.pow(mr, kSigPower), 1 / kSigPower));
    } else {
        const ms = dx / kSigSs;
        out = kSigPy + kSigSs * (ms / Math.pow(1 + Math.pow(ms, kSigPower), 1 / kSigPower));
    }
    return Math.max(out, 0);
}

function rgbToHsv(rgb: Vec3): [number, number, number] {
    const r = rgb[0], g = rgb[1], b = rgb[2];
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const d = mx - mn;
    let h = 0;
    if (d > 1e-12) {
        if (mx === r) h = (((g - b) / d) % 6 + 6) % 6;
        else if (mx === g) h = (b - r) / d + 2;
        else h = (r - g) / d + 4;
        h = ((h / 6) % 1 + 1) % 1;
    }
    const s = mx > 1e-12 ? d / mx : 0;
    return [h, s, mx];
}

function hsvToRgb(hIn: number, s: number, v: number): [number, number, number] {
    const h = (((hIn % 1) + 1) % 1) * 6;
    const i = Math.floor(h);
    const f = h - i;
    const p = v * (1 - s);
    const q = v * (1 - s * f);
    const t = v * (1 - s * (1 - f));
    switch (i % 6) {
        case 0: return [v, t, p];
        case 1: return [q, v, p];
        case 2: return [p, v, t];
        case 3: return [p, q, v];
        case 4: return [t, p, v];
        default: return [v, p, q];
    }
}

/** Exact IEEE 754 float64 -> binary16 round-to-nearest-even converter (for RGBA16Float Texture3D upload). */
const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

export function floatToHalfBits(value: number): number {
    if (Number.isNaN(value)) return 0x7e00;
    f32Scratch[0] = value;
    const bits = u32Scratch[0]!;
    const sign = (bits >>> 16) & 0x8000;
    const exp = (bits >>> 23) & 0xff;
    const mant = bits & 0x7fffff;
    if (exp === 0xff) return sign | (mant ? 0x7e00 : 0x7c00);
    const halfExp = exp - 127 + 15;
    if (halfExp >= 31) return sign | 0x7c00;
    if (halfExp <= 0) {
        if (halfExp < -10) return sign;
        const fullMant = mant | 0x800000;
        const shift = 14 - halfExp;
        const halfMant = fullMant >>> shift;
        const rem = fullMant & ((1 << shift) - 1);
        const halfWay = 1 << (shift - 1);
        const round = rem > halfWay || (rem === halfWay && (halfMant & 1) !== 0) ? 1 : 0;
        return sign | (halfMant + round);
    }
    const halfMant = mant >>> 13;
    const rem = mant & 0x1fff;
    const round = rem > 0x1000 || (rem === 0x1000 && (halfMant & 1) !== 0) ? 1 : 0;
    return sign | ((halfExp << 10) + halfMant + round);
}

export function halfBitsToFloat(bits: number): number {
    const sign = (bits & 0x8000) !== 0 ? -1 : 1;
    const exp = (bits >>> 10) & 0x1f;
    const mant = bits & 0x03ff;
    if (exp === 0) return mant === 0 ? sign * 0 : sign * Math.pow(2, -14) * (mant / 1024);
    if (exp === 31) return mant === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
    return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

const kHalfOne = 0x3c00;

export function generateAgXLutTables(): { readonly baseSrgb57: Uint16Array; readonly lumComp37: Uint16Array } {
    // 1. 37^3 luminance_compensation_bt2020 (x = R fastest, y = G middle, z = B outermost).
    const n37 = kAgXLumCompLutSize;
    const lumComp37 = new Uint16Array(n37 * n37 * n37 * 4);
    let ptr37 = 0;
    for (let iz = 0; iz < n37; iz++) {
        const bz = ocioLg2InvScalar(iz / (n37 - 1));
        for (let iy = 0; iy < n37; iy++) {
            const gy = ocioLg2InvScalar(iy / (n37 - 1));
            for (let ix = 0; ix < n37; ix++) {
                const rx = ocioLg2InvScalar(ix / (n37 - 1));
                const raw2020 = mat3Vec(kMatEGamutTo2020, [rx, gy, bz]);
                const comp2020 = compensateLowSide(raw2020, kW2012Rec2020, 0.5);
                const outEG = mat3Vec(kMat2020ToEGamut, comp2020);
                const enc = ocioLg2Fwd(outEG);
                lumComp37[ptr37++] = floatToHalfBits(enc[0]);
                lumComp37[ptr37++] = floatToHalfBits(enc[1]);
                lumComp37[ptr37++] = floatToHalfBits(enc[2]);
                lumComp37[ptr37++] = kHalfOne;
            }
        }
    }

    // 2. 57^3 AgX_Base_sRGB (x = R fastest, y = G middle, z = B outermost).
    const n57 = kAgXBaseLutSize;
    const baseSrgb57 = new Uint16Array(n57 * n57 * n57 * 4);
    let ptr57 = 0;
    for (let iz = 0; iz < n57; iz++) {
        const bz = ocioLg2InvScalar(iz / (n57 - 1));
        for (let iy = 0; iy < n57; iy++) {
            const gy = ocioLg2InvScalar(iy / (n57 - 1));
            for (let ix = 0; ix < n57; ix++) {
                const rx = ocioLg2InvScalar(ix / (n57 - 1));
                const r2020 = compensateLowSide(mat3Vec(kMatEGamutTo2020, [rx, gy, bz]), kW2012Rec2020, 0.5);
                const insRaw = mat3Vec(kMatAgXInset, r2020);
                const ins: Vec3 = [Math.max(insRaw[0], 0), Math.max(insRaw[1], 0), Math.max(insRaw[2], 0)];
                const preHsv = rgbToHsv(ins);
                const post: Vec3 = [
                    Math.pow(agxSigmoidUnclamped(Math.max((Math.log2(Math.max(ins[0], 1e-12)) - kAgXCurveMinEv) / kAgXCurveSpanEv, 0)), 2.4),
                    Math.pow(agxSigmoidUnclamped(Math.max((Math.log2(Math.max(ins[1], 1e-12)) - kAgXCurveMinEv) / kAgXCurveSpanEv, 0)), 2.4),
                    Math.pow(agxSigmoidUnclamped(Math.max((Math.log2(Math.max(ins[2], 1e-12)) - kAgXCurveMinEv) / kAgXCurveSpanEv, 0)), 2.4),
                ];
                const postHsv = rgbToHsv(post);
                let dh = postHsv[0] - preHsv[0];
                if (dh > 0.5) dh -= 1;
                else if (dh < -0.5) dh += 1;
                const mixH = preHsv[1] > 1e-6 && postHsv[1] > 1e-6 ? preHsv[0] + 0.4 * dh : postHsv[0];
                const restored = hsvToRgb(mixH, postHsv[1], postHsv[2]);
                const raw709 = mat3Vec(kMat2020To709, mat3Vec(kMatAgXOutset, restored));
                const comp709 = compensateLowSide(raw709, kW2012Rec709, 0.8);
                const rOut = Math.pow(Math.min(1, Math.max(0, comp709[0])), 1 / 2.4);
                const gOut = Math.pow(Math.min(1, Math.max(0, comp709[1])), 1 / 2.4);
                const bOut = Math.pow(Math.min(1, Math.max(0, comp709[2])), 1 / 2.4);
                baseSrgb57[ptr57++] = floatToHalfBits(rOut);
                baseSrgb57[ptr57++] = floatToHalfBits(gOut);
                baseSrgb57[ptr57++] = floatToHalfBits(bOut);
                baseSrgb57[ptr57++] = kHalfOne;
            }
        }
    }

    return { baseSrgb57, lumComp37 };
}

let cachedBaseSrgb57: Uint16Array | null = null;
let cachedLumComp37: Uint16Array | null = null;
let cachedBaseSrgb57F32: Float32Array | null = null;
let cachedLumComp37F32: Float32Array | null = null;

export function getAgXLutTables(): { readonly baseSrgb57: Uint16Array; readonly lumComp37: Uint16Array } {
    if (!cachedBaseSrgb57 || !cachedLumComp37) {
        const tables = generateAgXLutTables();
        cachedBaseSrgb57 = tables.baseSrgb57;
        cachedLumComp37 = tables.lumComp37;
    }
    return { baseSrgb57: cachedBaseSrgb57, lumComp37: cachedLumComp37 };
}

function getDecodedAgXLutF32(): { readonly base57: Float32Array; readonly lum37: Float32Array } {
    if (!cachedBaseSrgb57F32 || !cachedLumComp37F32) {
        const { baseSrgb57, lumComp37 } = getAgXLutTables();
        cachedBaseSrgb57F32 = new Float32Array(baseSrgb57.length);
        for (let i = 0; i < baseSrgb57.length; i++) cachedBaseSrgb57F32[i] = halfBitsToFloat(baseSrgb57[i]!);
        cachedLumComp37F32 = new Float32Array(lumComp37.length);
        for (let i = 0; i < lumComp37.length; i++) cachedLumComp37F32[i] = halfBitsToFloat(lumComp37[i]!);
    }
    return { base57: cachedBaseSrgb57F32, lum37: cachedLumComp37F32 };
}

function sampleTetrahedralCpu(cube: Float32Array, size: number, uvw: Vec3): [number, number, number] {
    const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
    const px = clamp01(uvw[0]) * (size - 1);
    const py = clamp01(uvw[1]) * (size - 1);
    const pz = clamp01(uvw[2]) * (size - 1);
    const x0 = Math.min(Math.floor(px), size - 2);
    const y0 = Math.min(Math.floor(py), size - 2);
    const z0 = Math.min(Math.floor(pz), size - 2);
    const fx = px - x0, fy = py - y0, fz = pz - z0;
    const fetch = (dx: number, dy: number, dz: number): Vec3 => {
        const o = (((z0 + dz) * size + (y0 + dy)) * size + (x0 + dx)) * 4;
        return [cube[o]!, cube[o + 1]!, cube[o + 2]!];
    };
    const c000 = fetch(0, 0, 0);
    const c111 = fetch(1, 1, 1);
    let w0: number, w1: number, w2: number, w3: number;
    let c1: Vec3, c2: Vec3;
    if (fx >= fy) {
        if (fy >= fz) {
            c1 = fetch(1, 0, 0); c2 = fetch(1, 1, 0);
            w0 = 1 - fx; w1 = fx - fy; w2 = fy - fz; w3 = fz;
        } else if (fx >= fz) {
            c1 = fetch(1, 0, 0); c2 = fetch(1, 0, 1);
            w0 = 1 - fx; w1 = fx - fz; w2 = fz - fy; w3 = fy;
        } else {
            c1 = fetch(0, 0, 1); c2 = fetch(1, 0, 1);
            w0 = 1 - fz; w1 = fz - fx; w2 = fx - fy; w3 = fy;
        }
    } else {
        if (fx >= fz) {
            c1 = fetch(0, 1, 0); c2 = fetch(1, 1, 0);
            w0 = 1 - fy; w1 = fy - fx; w2 = fx - fz; w3 = fz;
        } else if (fy >= fz) {
            c1 = fetch(0, 1, 0); c2 = fetch(0, 1, 1);
            w0 = 1 - fy; w1 = fy - fz; w2 = fz - fx; w3 = fx;
        } else {
            c1 = fetch(0, 0, 1); c2 = fetch(0, 1, 1);
            w0 = 1 - fz; w1 = fz - fy; w2 = fy - fx; w3 = fx;
        }
    }
    return [
        w0 * c000[0] + w1 * c1[0] + w2 * c2[0] + w3 * c111[0],
        w0 * c000[1] + w1 * c1[1] + w2 * c2[1] + w3 * c111[1],
        w0 * c000[2] + w1 * c1[2] + w2 * c2[2] + w3 * c111[2],
    ];
}

function ocioShadowSplineScalar(t: number, val: number): number {
    const x0 = 0.1, x2 = 0.4, y0 = 0.1, y2 = 0.4, m2 = 1.0;
    const x1 = 0.25;
    const m0 = Math.max(0.01, val);
    const y1 = (0.5 / (x2 - x0)) * ((2 * y0 + m0 * (x1 - x0)) * (x2 - x1) + (2 * y2 - m2 * (x2 - x1)) * (x1 - x0));
    if (t < x0) return y0 + (t - x0) * m0;
    if (t > x2) return y2 + (t - x2) * m2;
    if (t < x1) {
        const tL = (t - x0) / (x1 - x0);
        return y0 * (1 - tL * tL) + y1 * (tL * tL) + m0 * (1 - tL) * tL * (x1 - x0);
    }
    const tR = (t - x1) / (x2 - x1);
    return y1 * (1 - tR) * (1 - tR) + y2 * (2 - tR) * tR + m2 * (tR - 1) * tR * (x2 - x1);
}

const kContrastLookParams: Readonly<Partial<Record<AgXLookName, readonly [number, number]>>> = {
    VeryHighContrast: [1.57, 0.90],
    HighContrast: [1.40, 0.95],
    MediumHighContrast: [1.20, 1.00],
    BaseContrast: [1.00, 1.00],
    MediumLowContrast: [0.90, 1.05],
    LowContrast: [0.80, 1.10],
    VeryLowContrast: [0.70, 1.15],
};

/** Exact CPU transcription of the GPU ToneMapperDisplay.ps.slang BlenderOCIO path (outputs linear Rec.709). */
export function evalAgXBlenderOcioCpu(color709: Vec3, look: AgXLookName = "None"): [number, number, number] {
    const { base57, lum37 } = getDecodedAgXLutF32();
    const shaperIn = ocioLg2Fwd(mat3Vec(kMat709ToEGamut, color709));
    if (look === "None") {
        const enc = sampleTetrahedralCpu(base57, kAgXBaseLutSize, shaperIn);
        return [
            Math.pow(Math.max(0, enc[0]), 2.4),
            Math.pow(Math.max(0, enc[1]), 2.4),
            Math.pow(Math.max(0, enc[2]), 2.4),
        ];
    }
    const compLg2 = sampleTetrahedralCpu(lum37, kAgXLumCompLutSize, shaperIn);
    const compEG = ocioLg2Inv(compLg2);
    let agxLog = ocioLg2Fwd(mat3Vec(kMatEGamutToInset2020, compEG));
    if (look === "Punchy") {
        agxLog = [
            ocioShadowSplineScalar(ocioShadowSplineScalar(agxLog[0], 0.2), 0.35),
            ocioShadowSplineScalar(ocioShadowSplineScalar(agxLog[1], 0.2), 0.35),
            ocioShadowSplineScalar(ocioShadowSplineScalar(agxLog[2], 0.2), 0.35),
        ];
        agxLog = [
            agxLog[0] >= 0 ? Math.pow(agxLog[0], 1.0912) : agxLog[0],
            agxLog[1] >= 0 ? Math.pow(agxLog[1], 1.0912) : agxLog[1],
            agxLog[2] >= 0 ? Math.pow(agxLog[2], 1.0912) : agxLog[2],
        ];
    } else if (look === "Greyscale") {
        const y = vec3Dot(ocioLg2Inv(agxLog), kW2012Rec2020);
        const yLg = ocioLg2FwdScalar(y);
        agxLog = [yLg, yLg, yLg];
    } else {
        const [contrast, sat] = kContrastLookParams[look]!;
        const vc: Vec3 = [
            (agxLog[0] - 0.4) * contrast + 0.4,
            (agxLog[1] - 0.4) * contrast + 0.4,
            (agxLog[2] - 0.4) * contrast + 0.4,
        ];
        const yl = vec3Dot(vc, kLuma709);
        agxLog = [
            yl + sat * (vc[0] - yl),
            yl + sat * (vc[1] - yl),
            yl + sat * (vc[2] - yl),
        ];
    }
    const egOut = mat3Vec(kMatInset2020ToEGamut, ocioLg2Inv(agxLog));
    const enc = sampleTetrahedralCpu(base57, kAgXBaseLutSize, ocioLg2Fwd(egOut));
    return [
        Math.pow(Math.max(0, enc[0]), 2.4),
        Math.pow(Math.max(0, enc[1]), 2.4),
        Math.pow(Math.max(0, enc[2]), 2.4),
    ];
}
