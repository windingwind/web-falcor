/**
 * Cycles-aligned shutter window and TRS transform interpolation helpers for
 * PathTracer object motion blur (A409 / G63).
 *
 * Matches Blender/Cycles semantics:
 *  - `shutterTime` in [0, 1] (default 0.5 = 180-degree shutter)
 *  - `shutterPosition`: "Center" (default), "Start", or "End"
 *  - `motionSteps`: integer in [2, 65] (2 = linear [open, close]; odd >= 3 for curved motion)
 *  - Rigid transform interpolation via TRS decomposition (translation lerp, rotation slerp, scale lerp)
 *    matching Cycles `DecomposedTransform` and pbrt-v4 `AnimatedTransform`.
 */

export type MotionBlurShutterPosition = "Center" | "Start" | "End";

export const kMotionBlurShutterPositions = ["Center", "Start", "End"] as const;
export const kDefaultShutterTime = 0.5;
export const kDefaultShutterPosition: MotionBlurShutterPosition = "Center";
export const kDefaultMotionSteps = 3;
export const kMinMotionSteps = 3;
export const kMaxMotionSteps = 65;
/** Cycles Object::compute_bounds sweeps 128 transform samples across the shutter. */
export const kCyclesMotionBoundsSweepSteps = 128;

/** Validates odd motionSteps >= 3 (Cycles convention so one key falls on the frame). */
export function validateMotionSteps(steps: number): number {
    if (!Number.isInteger(steps) || steps < kMinMotionSteps || steps > kMaxMotionSteps || (steps & 1) === 0) {
        throw new Error(`motionSteps must be an odd integer in [${kMinMotionSteps}, ${kMaxMotionSteps}], got ${steps}`);
    }
    return steps;
}

export interface ShutterWindow {
    readonly open: number;
    readonly close: number;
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

/** Decomposed rigid+scale transform (column-major or row-major 4x4 with translation in column 3). */
export interface DecomposedTRS {
    readonly translation: readonly [number, number, number];
    /** Unit quaternion [x, y, z, w]. */
    readonly rotation: readonly [number, number, number, number];
    readonly scale: readonly [number, number, number];
}

/**
 * Decomposes a row-major 4x4 affine transform matrix (Falcor convention: translation at m[3], m[7], m[11])
 * into translation, unit quaternion rotation, and signed scale.
 */
export function decomposeRowMajorMatrixTRS(m: ArrayLike<number>): DecomposedTRS {
    const tx = m[3]!;
    const ty = m[7]!;
    const tz = m[11]!;

    // Columns of the upper-left 3x3 basis.
    let c0x = m[0]!, c0y = m[4]!, c0z = m[8]!;
    let c1x = m[1]!, c1y = m[5]!, c1z = m[9]!;
    let c2x = m[2]!, c2y = m[6]!, c2z = m[10]!;

    let sx = Math.hypot(c0x, c0y, c0z);
    let sy = Math.hypot(c1x, c1y, c1z);
    let sz = Math.hypot(c2x, c2y, c2z);

    // Check determinant sign for reflection; fold negative sign into sx so rotation stays proper (det = +1).
    const det =
        c0x * (c1y * c2z - c1z * c2y) -
        c1x * (c0y * c2z - c0z * c2y) +
        c2x * (c0y * c1z - c0z * c1y);
    if (det < 0) sx = -sx;

    const invSx = Math.abs(sx) > 1e-12 ? 1 / sx : 0;
    const invSy = Math.abs(sy) > 1e-12 ? 1 / sy : 0;
    const invSz = Math.abs(sz) > 1e-12 ? 1 / sz : 0;

    const r00 = c0x * invSx, r01 = c1x * invSy, r02 = c2x * invSz;
    const r10 = c0y * invSx, r11 = c1y * invSy, r12 = c2y * invSz;
    const r20 = c0z * invSx, r21 = c1z * invSy, r22 = c2z * invSz;

    // Convert proper 3x3 rotation matrix to unit quaternion [x, y, z, w].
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
    return {
        translation: [tx, ty, tz],
        rotation: [qx / qLen, qy / qLen, qz / qLen, qw / qLen],
        scale: [sx, sy, sz],
    };
}

/** Reconstructs a row-major 4x4 affine matrix from TRS. */
export function composeRowMajorMatrixTRS(trs: DecomposedTRS): Float32Array {
    const [tx, ty, tz] = trs.translation;
    const [qx, qy, qz, qw] = trs.rotation;
    const [sx, sy, sz] = trs.scale;

    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;

    const r00 = 1 - 2 * (yy + zz), r01 = 2 * (xy - wz),     r02 = 2 * (xz + wy);
    const r10 = 2 * (xy + wz),     r11 = 1 - 2 * (xx + zz), r12 = 2 * (yz - wx);
    const r20 = 2 * (xz - wy),     r21 = 2 * (yz + wx),     r22 = 1 - 2 * (xx + yy);

    return new Float32Array([
        r00 * sx, r01 * sy, r02 * sz, tx,
        r10 * sx, r11 * sy, r12 * sz, ty,
        r20 * sx, r21 * sy, r22 * sz, tz,
        0,        0,        0,        1,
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
    return {
        translation: [
            a.translation[0] + (b.translation[0] - a.translation[0]) * frac,
            a.translation[1] + (b.translation[1] - a.translation[1]) * frac,
            a.translation[2] + (b.translation[2] - a.translation[2]) * frac,
        ],
        rotation: slerpQuat(a.rotation, b.rotation, frac),
        scale: [
            a.scale[0] + (b.scale[0] - a.scale[0]) * frac,
            a.scale[1] + (b.scale[1] - a.scale[1]) * frac,
            a.scale[2] + (b.scale[2] - a.scale[2]) * frac,
        ],
    };
}

/**
 * Computes conservative swept world-space AABB for an object-space point set (e.g. a triangle's 3 vertices
 * or an object's 8 local AABB corners) over a rigid TRS motion array by sampling `sweepSteps` (default 128,
 * matching Cycles `Object::compute_bounds`) across [0, 1].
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

/** Interpolates two row-major 4x4 matrices via TRS decomposition (T lerp, R slerp, S lerp). */
export function interpolateRowMajorMatrixTRS(a: ArrayLike<number>, b: ArrayLike<number>, t: number): Float32Array {
    const da = decomposeRowMajorMatrixTRS(a);
    const db = decomposeRowMajorMatrixTRS(b);
    return composeRowMajorMatrixTRS({
        translation: [
            da.translation[0] + (db.translation[0] - da.translation[0]) * t,
            da.translation[1] + (db.translation[1] - da.translation[1]) * t,
            da.translation[2] + (db.translation[2] - da.translation[2]) * t,
        ],
        rotation: slerpQuat(da.rotation, db.rotation, t),
        scale: [
            da.scale[0] + (db.scale[0] - da.scale[0]) * t,
            da.scale[1] + (db.scale[1] - da.scale[1]) * t,
            da.scale[2] + (db.scale[2] - da.scale[2]) * t,
        ],
    });
}
