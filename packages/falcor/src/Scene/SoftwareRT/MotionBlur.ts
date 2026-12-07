/**
 * Cycles-aligned shutter window, TRS transform decomposition/slerp, and swept rigid AABB helpers
 * shared between `Scene` (motion BVH) and `PathTracer` (A409 / G63).
 *
 * Matches Blender/Cycles semantics:
 *  - `shutterTime` in [0, 1] (default 0.5 = 180-degree shutter)
 *  - `shutterPosition`: "Center" (default), "Start", or "End"
 *  - `motionSteps`: odd integer in [3, 65] (default 3 so the middle key lands on frame time)
 *  - Rigid transform interpolation via TRS decomposition (translation lerp, rotation slerp, scale lerp)
 *  - Rigid swept bounds sampled at 128 steps across [0, 1] (Cycles `Object::compute_bounds`).
 */

import type { FrameClockState } from "../../RenderGraph/FrameClockState.js";

export type MotionBlurShutterPosition = "Center" | "Start" | "End";

export const kMotionBlurShutterPositions = ["Center", "Start", "End"] as const;
export const kDefaultShutterTime = 0.5;
export const kDefaultShutterPosition: MotionBlurShutterPosition = "Center";
export const kDefaultMotionSteps = 3;
export const kMinMotionSteps = 3;
export const kMaxMotionSteps = 65;
/** Cycles Object::compute_bounds sweeps 128 transform samples across the shutter. */
export const kCyclesMotionBoundsSweepSteps = 128;

export interface ShutterWindow {
    readonly open: number;
    readonly close: number;
}

/** Validates odd motionSteps >= 3 (Cycles convention so one key falls on the frame). */
export function validateMotionSteps(steps: number): number {
    if (!Number.isInteger(steps) || steps < kMinMotionSteps || steps > kMaxMotionSteps || (steps & 1) === 0) {
        throw new Error(`motionSteps must be an odd integer in [${kMinMotionSteps}, ${kMaxMotionSteps}], got ${steps}`);
    }
    return steps;
}

/**
 * Computes the open shutter interval [open, close] around `frameTime` in seconds,
 * following Blender/Cycles `motion_blur_shutter` and `motion_blur_position`.
 */
export function computeCyclesShutterWindow(
    frameTime: number,
    frameDuration: number,
    shutterTime: number = kDefaultShutterTime,
    position: MotionBlurShutterPosition = kDefaultShutterPosition,
): ShutterWindow {
    if (!Number.isFinite(frameTime)) throw new Error(`computeCyclesShutterWindow: frameTime must be finite, got ${frameTime}`);
    if (!Number.isFinite(frameDuration) || frameDuration <= 0) {
        throw new Error(`computeCyclesShutterWindow: frameDuration must be > 0, got ${frameDuration}`);
    }
    if (!Number.isFinite(shutterTime) || shutterTime < 0 || shutterTime > 1) {
        throw new Error(`computeCyclesShutterWindow: shutterTime must be in [0, 1], got ${shutterTime}`);
    }
    const span = shutterTime * frameDuration;
    switch (position) {
        case "Center":
            return { open: frameTime - 0.5 * span, close: frameTime + 0.5 * span };
        case "Start":
            return { open: frameTime, close: frameTime + span };
        case "End":
            return { open: frameTime - span, close: frameTime };
    }
}

/** Evenly spaced sample times in [open, close] for odd `motionSteps` >= 3. */
export function sampleShutterStepTimes(open: number, close: number, motionSteps: number): number[] {
    validateMotionSteps(motionSteps);
    const out: number[] = [];
    const denom = motionSteps - 1;
    for (let i = 0; i < motionSteps; i++) {
        out.push(open + (close - open) * (i / denom));
    }
    return out;
}

export interface ResolvedMotionShutterWindow {
    readonly openTime: number;
    readonly closeTime: number;
    readonly frameTime: number;
    readonly frameTimeNormalized: number;
    readonly frameDuration: number;
    /** Optional non-affine presentation-to-source sampler for `u in [0, 1]` across the shutter. */
    readonly sampleSourceTime?: (u: number) => number;
}

/**
 * Resolves the source-time shutter window `[openTime, closeTime]`, frame time, normalized frame key position,
 * and source frame duration from an optional wired `FrameClockState` (`FrameClock`, `HitStopClock`,
 * `MultiClockShutter`). Uses explicit rate-aware conversion (including zero rate during HitStop holds
 * and negative rate during reverse playback) so a frozen source collapses to `[sourceTime, sourceTime]`.
 */
export function resolveMotionBlurShutterWindow(
    clock: FrameClockState | undefined,
    shutterTime: number = kDefaultShutterTime,
    shutterPosition: MotionBlurShutterPosition = kDefaultShutterPosition,
): ResolvedMotionShutterWindow {
    const defaultNorm = shutterPosition === "Center" ? 0.5 : shutterPosition === "Start" ? 0.0 : 1.0;
    if (!clock) {
        const frameDuration = 1 / 24;
        const w = computeCyclesShutterWindow(0, frameDuration, shutterTime, shutterPosition);
        return { openTime: w.open, closeTime: w.close, frameTime: 0, frameTimeNormalized: defaultNorm, frameDuration };
    }
    if (clock.resetMotion) {
        return {
            openTime: clock.sourceTime,
            closeTime: clock.sourceTime,
            frameTime: clock.sourceTime,
            frameTimeNormalized: 0.5,
            frameDuration: 0,
        };
    }
    const dPres = clock.presentationTime - clock.previousPresentationTime;
    const dSrc = clock.sourceTime - clock.previousSourceTime;
    const rate = Math.abs(dPres) > 1e-12 ? dSrc / dPres : (clock.frameIndex > 0 ? 0 : 1);
    const frameDuration = rate / clock.frameRate;

    if (clock.shutterOpenSourceTime !== undefined && clock.shutterCloseSourceTime !== undefined) {
        const openTime = clock.shutterOpenSourceTime;
        const closeTime = clock.shutterCloseSourceTime;
        const sampleSourceTime = clock.sampleShutterSourceTime;
        let frameTimeNormalized = 0.5;
        if (sampleSourceTime && clock.shutterOpenTime !== undefined && clock.shutterCloseTime !== undefined) {
            // For non-affine curves (e.g. 0 -> 1 -> 0 turnaround), anchor frameTimeNormalized in presentation space.
            const presSpan = clock.shutterCloseTime - clock.shutterOpenTime;
            frameTimeNormalized = Math.abs(presSpan) > 1e-12
                ? Math.min(1, Math.max(0, (clock.presentationTime - clock.shutterOpenTime) / presSpan))
                : 0.5;
        } else {
            const span = closeTime - openTime;
            frameTimeNormalized = Math.abs(span) > 1e-12
                ? Math.min(1, Math.max(0, (clock.sourceTime - openTime) / span))
                : 0.5;
        }
        return {
            openTime,
            closeTime,
            frameTime: clock.sourceTime,
            frameTimeNormalized,
            frameDuration,
            ...(sampleSourceTime ? { sampleSourceTime } : {}),
        };
    }
    if (clock.shutterOpenTime !== undefined && clock.shutterCloseTime !== undefined) {
        const openTime = clock.sourceTime + (clock.shutterOpenTime - clock.presentationTime) * rate;
        const closeTime = clock.sourceTime + (clock.shutterCloseTime - clock.presentationTime) * rate;
        const span = closeTime - openTime;
        const frameTimeNormalized = Math.abs(span) > 1e-12
            ? Math.min(1, Math.max(0, (clock.sourceTime - openTime) / span))
            : 0.5;
        return { openTime, closeTime, frameTime: clock.sourceTime, frameTimeNormalized, frameDuration };
    }
    if (Math.abs(frameDuration) <= 1e-12) {
        return {
            openTime: clock.sourceTime,
            closeTime: clock.sourceTime,
            frameTime: clock.sourceTime,
            frameTimeNormalized: 0.5,
            frameDuration: 0,
        };
    }
    const span = shutterTime * frameDuration;
    let openTime: number;
    let closeTime: number;
    switch (shutterPosition) {
        case "Center":
            openTime = clock.sourceTime - 0.5 * span;
            closeTime = clock.sourceTime + 0.5 * span;
            break;
        case "Start":
            openTime = clock.sourceTime;
            closeTime = clock.sourceTime + span;
            break;
        case "End":
            openTime = clock.sourceTime - span;
            closeTime = clock.sourceTime;
            break;
    }
    return { openTime, closeTime, frameTime: clock.sourceTime, frameTimeNormalized: defaultNorm, frameDuration };
}

/** Row-major 3x3 scale/shear matrix [s00, s01, s02, s10, s11, s12, s20, s21, s22]. */
export type ScaleShearMatrix3x3 = readonly [
    number, number, number,
    number, number, number,
    number, number, number,
];

/**
 * Cycles-aligned DecomposedTransform (row-major 4x4 with translation in column 3):
 * Polar decomposition A = R * S where R is a unit quaternion rotation (det = +1) and
 * S is a full 3x3 scale/shear matrix (preserving non-uniform parent scale x child rotation shear
 * and reflections, matching Cycles `transform_motion_decompose`).
 */
export interface DecomposedTRS {
    readonly translation: readonly [number, number, number];
    /** Unit quaternion [x, y, z, w]. */
    readonly rotation: readonly [number, number, number, number];
    /** Diagonal entries [s00, s11, s22] of `scaleMatrix`. */
    readonly scale: readonly [number, number, number];
    /** Full 3x3 row-major scale/shear matrix S such that M_3x3 = R(rotation) * S. */
    readonly scaleMatrix?: ScaleShearMatrix3x3;
}

function quatToRotMat3(q: readonly [number, number, number, number]): [
    number, number, number,
    number, number, number,
    number, number, number,
] {
    const [qx, qy, qz, qw] = q;
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;
    return [
        1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy),
        2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy),
    ];
}

function rotMat3ToQuat(
    r00: number, r01: number, r02: number,
    r10: number, r11: number, r12: number,
    r20: number, r21: number, r22: number,
): readonly [number, number, number, number] {
    const trace = r00 + r11 + r22;
    let qx: number, qy: number, qz: number, qw: number;
    if (trace > 0) {
        const s = Math.sqrt(trace + 1.0) * 2;
        qw = 0.25 * s;
        qx = (r21 - r12) / s;
        qy = (r02 - r20) / s;
        qz = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
        const s = Math.sqrt(1.0 + r00 - r11 - r22) * 2;
        qw = (r21 - r12) / s;
        qx = 0.25 * s;
        qy = (r01 + r10) / s;
        qz = (r02 + r20) / s;
    } else if (r11 > r22) {
        const s = Math.sqrt(1.0 + r11 - r00 - r22) * 2;
        qw = (r02 - r20) / s;
        qx = (r01 + r10) / s;
        qy = 0.25 * s;
        qz = (r12 + r21) / s;
    } else {
        const s = Math.sqrt(1.0 + r22 - r00 - r11) * 2;
        qw = (r10 - r01) / s;
        qx = (r02 + r20) / s;
        qy = (r12 + r21) / s;
        qz = 0.25 * s;
    }
    const qLen = Math.hypot(qx, qy, qz, qw) || 1;
    return [qx / qLen, qy / qLen, qz / qLen, qw / qLen];
}

function getScaleMatrix(trs: DecomposedTRS): ScaleShearMatrix3x3 {
    if (trs.scaleMatrix) return trs.scaleMatrix;
    const [sx, sy, sz] = trs.scale;
    return [sx, 0, 0, 0, sy, 0, 0, 0, sz];
}

/**
 * Decomposes a row-major 4x4 affine transform matrix (Falcor convention: translation at m[3], m[7], m[11])
 * via polar decomposition A = R * S (Cycles `transform_motion_decompose`), preserving full 3x3 scale/shear.
 */
export function decomposeRowMajorMatrixTRS(m: ArrayLike<number>): DecomposedTRS {
    const tx = m[3]!;
    const ty = m[7]!;
    const tz = m[11]!;

    const a00 = m[0]!, a01 = m[1]!, a02 = m[2]!;
    const a10 = m[4]!, a11 = m[5]!, a12 = m[6]!;
    const a20 = m[8]!, a21 = m[9]!, a22 = m[10]!;

    const detA =
        a00 * (a11 * a22 - a12 * a21) -
        a01 * (a10 * a22 - a12 * a20) +
        a02 * (a10 * a21 - a11 * a20);

    if (Math.abs(detA) < 1e-12) {
        const scaleMatrix: ScaleShearMatrix3x3 = [a00, a01, a02, a10, a11, a12, a20, a21, a22];
        return {
            translation: [tx, ty, tz],
            rotation: [0, 0, 0, 1],
            scale: [a00, a11, a22],
            scaleMatrix,
        };
    }

    // Polar decomposition via Higham's iteration: R_{k+1} = 0.5 * (R_k + R_k^{-T}).
    // Flip sign when det(A) < 0 so R converges to a proper rotation (det(R) = +1) and S carries the reflection.
    const sign = detA < 0 ? -1 : 1;
    let r00 = a00 * sign, r01 = a01 * sign, r02 = a02 * sign;
    let r10 = a10 * sign, r11 = a11 * sign, r12 = a12 * sign;
    let r20 = a20 * sign, r21 = a21 * sign, r22 = a22 * sign;

    for (let iter = 0; iter < 16; iter++) {
        // Cofactors of R = adj(R)^T = det(R) * R^{-T}.
        const c00 = r11 * r22 - r12 * r21;
        const c01 = -(r10 * r22 - r12 * r20);
        const c02 = r10 * r21 - r11 * r20;
        const c10 = -(r01 * r22 - r02 * r21);
        const c11 = r00 * r22 - r02 * r20;
        const c12 = -(r00 * r21 - r01 * r20);
        const c20 = r01 * r12 - r02 * r11;
        const c21 = -(r00 * r12 - r02 * r10);
        const c22 = r00 * r11 - r01 * r10;
        const detR = r00 * c00 + r01 * c01 + r02 * c02;
        if (Math.abs(detR) < 1e-18) break;
        const invDet = 1 / detR;

        const n00 = 0.5 * (r00 + c00 * invDet), n01 = 0.5 * (r01 + c01 * invDet), n02 = 0.5 * (r02 + c02 * invDet);
        const n10 = 0.5 * (r10 + c10 * invDet), n11 = 0.5 * (r11 + c11 * invDet), n12 = 0.5 * (r12 + c12 * invDet);
        const n20 = 0.5 * (r20 + c20 * invDet), n21 = 0.5 * (r21 + c21 * invDet), n22 = 0.5 * (r22 + c22 * invDet);

        const diff =
            Math.abs(n00 - r00) + Math.abs(n01 - r01) + Math.abs(n02 - r02) +
            Math.abs(n10 - r10) + Math.abs(n11 - r11) + Math.abs(n12 - r12) +
            Math.abs(n20 - r20) + Math.abs(n21 - r21) + Math.abs(n22 - r22);
        r00 = n00; r01 = n01; r02 = n02;
        r10 = n10; r11 = n11; r12 = n12;
        r20 = n20; r21 = n21; r22 = n22;
        if (diff < 1e-7) break;
    }

    const rotation = rotMat3ToQuat(r00, r01, r02, r10, r11, r12, r20, r21, r22);
    // Reconstruct exact orthonormal R from unit quaternion and compute S = R^T * A.
    const rq = quatToRotMat3(rotation);
    const s00 = rq[0] * a00 + rq[3] * a10 + rq[6] * a20;
    const s01 = rq[0] * a01 + rq[3] * a11 + rq[6] * a21;
    const s02 = rq[0] * a02 + rq[3] * a12 + rq[6] * a22;
    const s10 = rq[1] * a00 + rq[4] * a10 + rq[7] * a20;
    const s11 = rq[1] * a01 + rq[4] * a11 + rq[7] * a21;
    const s12 = rq[1] * a02 + rq[4] * a12 + rq[7] * a22;
    const s20 = rq[2] * a00 + rq[5] * a10 + rq[8] * a20;
    const s21 = rq[2] * a01 + rq[5] * a11 + rq[8] * a21;
    const s22 = rq[2] * a02 + rq[5] * a12 + rq[8] * a22;

    return {
        translation: [tx, ty, tz],
        rotation,
        scale: [s00, s11, s22],
        scaleMatrix: [s00, s01, s02, s10, s11, s12, s20, s21, s22],
    };
}

/** Reconstructs a row-major 4x4 affine matrix M = T * R * S from DecomposedTRS (preserving full 3x3 shear). */
export function composeRowMajorMatrixTRS(trs: DecomposedTRS): Float32Array {
    const [tx, ty, tz] = trs.translation;
    const r = quatToRotMat3(trs.rotation);
    const s = getScaleMatrix(trs);

    return new Float32Array([
        r[0] * s[0] + r[1] * s[3] + r[2] * s[6],
        r[0] * s[1] + r[1] * s[4] + r[2] * s[7],
        r[0] * s[2] + r[1] * s[5] + r[2] * s[8],
        tx,
        r[3] * s[0] + r[4] * s[3] + r[5] * s[6],
        r[3] * s[1] + r[4] * s[4] + r[5] * s[7],
        r[3] * s[2] + r[4] * s[5] + r[5] * s[8],
        ty,
        r[6] * s[0] + r[7] * s[3] + r[8] * s[6],
        r[6] * s[1] + r[7] * s[4] + r[8] * s[7],
        r[6] * s[2] + r[7] * s[5] + r[8] * s[8],
        tz,
        0, 0, 0, 1,
    ]);
}

/** Shortest-path spherical linear interpolation between two unit quaternions [x, y, z, w]. */
export function slerpQuat(
    a: readonly [number, number, number, number],
    b: readonly [number, number, number, number],
    t: number,
): readonly [number, number, number, number] {
    let bx = b[0], by = b[1], bz = b[2], bw = b[3];
    let dot = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;
    if (dot < 0) {
        dot = -dot;
        bx = -bx; by = -by; bz = -bz; bw = -bw;
    }
    if (dot > 0.99995) {
        const x = a[0] + (bx - a[0]) * t;
        const y = a[1] + (by - a[1]) * t;
        const z = a[2] + (bz - a[2]) * t;
        const w = a[3] + (bw - a[3]) * t;
        const inv = 1 / (Math.hypot(x, y, z, w) || 1);
        return [x * inv, y * inv, z * inv, w * inv];
    }
    const theta = Math.acos(Math.min(1, Math.max(-1, dot)));
    const sinTheta = Math.sin(theta);
    const w0 = Math.sin((1 - t) * theta) / sinTheta;
    const w1 = Math.sin(t * theta) / sinTheta;
    return [
        a[0] * w0 + bx * w1,
        a[1] * w0 + by * w1,
        a[2] * w0 + bz * w1,
        a[3] * w0 + bw * w1,
    ];
}

/** Interpolates a piecewise TRS key array at normalized shutter time `t` in [0, 1] (Cycles transform_motion_array_interpolate). */
export function interpolateTRSArray(steps: readonly DecomposedTRS[], t: number): DecomposedTRS {
    const n = steps.length;
    if (n === 0) throw new Error("interpolateTRSArray requires at least one step");
    if (n === 1) return steps[0]!;
    const clamped = Math.min(1, Math.max(0, t));
    const scaled = clamped * (n - 1);
    const seg = Math.min(Math.floor(scaled), n - 2);
    const frac = scaled - seg;
    const a = steps[seg]!;
    const b = steps[seg + 1]!;
    const sa = getScaleMatrix(a);
    const sb = getScaleMatrix(b);
    const sm: ScaleShearMatrix3x3 = [
        sa[0] + (sb[0] - sa[0]) * frac, sa[1] + (sb[1] - sa[1]) * frac, sa[2] + (sb[2] - sa[2]) * frac,
        sa[3] + (sb[3] - sa[3]) * frac, sa[4] + (sb[4] - sa[4]) * frac, sa[5] + (sb[5] - sa[5]) * frac,
        sa[6] + (sb[6] - sa[6]) * frac, sa[7] + (sb[7] - sa[7]) * frac, sa[8] + (sb[8] - sa[8]) * frac,
    ];
    return {
        translation: [
            a.translation[0] + (b.translation[0] - a.translation[0]) * frac,
            a.translation[1] + (b.translation[1] - a.translation[1]) * frac,
            a.translation[2] + (b.translation[2] - a.translation[2]) * frac,
        ],
        rotation: slerpQuat(a.rotation, b.rotation, frac),
        scale: [sm[0], sm[4], sm[8]],
        scaleMatrix: sm,
    };
}

/**
 * Computes conservative swept world-space AABB for an object-space point set over a rigid TRS motion array
 * by sampling `sweepSteps` (default 128, matching Cycles `Object::compute_bounds`) across [0, 1].
 */
export function computeSweptRigidBounds(
    localPoints: readonly (readonly [number, number, number])[],
    trsSteps: readonly DecomposedTRS[],
    sweepSteps: number = kCyclesMotionBoundsSweepSteps,
): { min: [number, number, number]; max: [number, number, number] } {
    const min: [number, number, number] = [Infinity, Infinity, Infinity];
    const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    const samples = Math.max(2, sweepSteps);
    for (let s = 0; s < samples; s++) {
        const t = s / (samples - 1);
        const m = composeRowMajorMatrixTRS(interpolateTRSArray(trsSteps, t));
        for (const [lx, ly, lz] of localPoints) {
            const wx = m[0]! * lx + m[1]! * ly + m[2]! * lz + m[3]!;
            const wy = m[4]! * lx + m[5]! * ly + m[6]! * lz + m[7]!;
            const wz = m[8]! * lx + m[9]! * ly + m[10]! * lz + m[11]!;
            if (wx < min[0]) min[0] = wx;
            if (wy < min[1]) min[1] = wy;
            if (wz < min[2]) min[2] = wz;
            if (wx > max[0]) max[0] = wx;
            if (wy > max[1]) max[1] = wy;
            if (wz > max[2]) max[2] = wz;
        }
    }
    return { min, max };
}

/** Interpolates two row-major 4x4 matrices via Cycles polar decomposition (T lerp, R slerp, 3x3 S lerp). */
export function interpolateRowMajorMatrixTRS(a: ArrayLike<number>, b: ArrayLike<number>, t: number): Float32Array {
    return composeRowMajorMatrixTRS(interpolateTRSArray([decomposeRowMajorMatrixTRS(a), decomposeRowMajorMatrixTRS(b)], t));
}
