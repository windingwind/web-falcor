/**
 * Immutable, time-addressable animation curves for authored camera and scene
 * controls. These complement the imported TRS tracks in SceneAnimation: callers
 * can sample a curve in any order without changing a scene or advancing a clock.
 */

import { float3 } from "../../Utils/Math/Vector.js";

/** Interpolation used between authored keys; values outside the keys clamp. */
export enum CurveInterpolation {
    Step,
    Linear,
    CubicHermite,
}

/** A scalar key. Hermite tangents are derivatives per second, not per segment. */
export interface ScalarCurveKey {
    readonly time: number;
    readonly value: number;
    readonly inTangent?: number;
    readonly outTangent?: number;
}

/** A three-component key with component-wise derivatives per second. */
export interface Vector3CurveKey {
    readonly time: number;
    readonly value: float3;
    readonly inTangent?: float3;
    readonly outTangent?: float3;
}

/** Immutable scalar curve with strict key validation and clamped endpoints. */
export class ScalarCurve {
    private readonly mKeys: readonly ScalarCurveKey[];
    private readonly mInterpolation: CurveInterpolation;

    constructor(keys: readonly ScalarCurveKey[], interpolation = CurveInterpolation.Linear) {
        if (keys.length === 0) throw new Error("ScalarCurve requires at least one key");
        if (![CurveInterpolation.Step, CurveInterpolation.Linear, CurveInterpolation.CubicHermite].includes(interpolation)) {
            throw new Error("ScalarCurve interpolation must be a CurveInterpolation value");
        }
        for (let index = 0; index < keys.length; index++) {
            const key = keys[index]!;
            if (!Number.isFinite(key.time) || !Number.isFinite(key.value)) {
                throw new Error(`ScalarCurve key ${index} must have finite time and value`);
            }
            if (index > 0 && key.time <= keys[index - 1]!.time) {
                throw new Error("ScalarCurve key times must be strictly increasing");
            }
            if (index > 0 && !Number.isFinite(key.time - keys[index - 1]!.time)) {
                throw new Error("ScalarCurve segment durations must be finite");
            }
            if (key.inTangent !== undefined && !Number.isFinite(key.inTangent)) {
                throw new Error(`ScalarCurve key ${index} has a non-finite inTangent`);
            }
            if (key.outTangent !== undefined && !Number.isFinite(key.outTangent)) {
                throw new Error(`ScalarCurve key ${index} has a non-finite outTangent`);
            }
        }
        // Own the keys: an editor changing its source array must not change a shot
        // which has already been validated or is being replayed for capture.
        this.mKeys = keys.map((key) => Object.freeze({ ...key }));
        this.mInterpolation = interpolation;
    }

    /** Evaluate at a time in seconds; no state is retained between samples. */
    sample(time: number): number {
        if (!Number.isFinite(time)) throw new Error("ScalarCurve sample time must be finite");
        const first = this.mKeys[0]!;
        const last = this.mKeys[this.mKeys.length - 1]!;
        if (time <= first.time) return first.value;
        if (time >= last.time) return last.value;

        // Binary search keeps long authored tracks cheap without a cached cursor
        // that would make reverse playback and random access behave differently.
        let lower = 0;
        let upper = this.mKeys.length - 1;
        while (upper - lower > 1) {
            const middle = Math.floor((lower + upper) / 2);
            if (this.mKeys[middle]!.time <= time) lower = middle;
            else upper = middle;
        }
        const start = this.mKeys[lower]!;
        const end = this.mKeys[upper]!;
        if (this.mInterpolation === CurveInterpolation.Step) return start.value;
        const duration = end.time - start.time;
        const fraction = (time - start.time) / duration;
        if (this.mInterpolation === CurveInterpolation.Linear) {
            return start.value + (end.value - start.value) * fraction;
        }

        // Cubic Hermite basis. Multiplying derivatives by segment duration makes
        // the artist's tangent independent of the spacing between keyframes.
        const squared = fraction * fraction;
        const cubed = squared * fraction;
        const startWeight = 2 * cubed - 3 * squared + 1;
        const endWeight = -2 * cubed + 3 * squared;
        const startTangentWeight = cubed - 2 * squared + fraction;
        const endTangentWeight = cubed - squared;
        return (
            startWeight * start.value +
            endWeight * end.value +
            startTangentWeight * duration * (start.outTangent ?? 0) +
            endTangentWeight * duration * (end.inTangent ?? 0)
        );
    }
}

/** Immutable, component-wise three-dimensional curve for positions and targets. */
export class Vector3Curve {
    private readonly mXCurve: ScalarCurve;
    private readonly mYCurve: ScalarCurve;
    private readonly mZCurve: ScalarCurve;

    constructor(keys: readonly Vector3CurveKey[], interpolation = CurveInterpolation.Linear) {
        const componentKeys = (component: "x" | "y" | "z"): ScalarCurveKey[] =>
            keys.map((key) => ({
                time: key.time,
                value: key.value[component],
                inTangent: key.inTangent?.[component],
                outTangent: key.outTangent?.[component],
            }));
        this.mXCurve = new ScalarCurve(componentKeys("x"), interpolation);
        this.mYCurve = new ScalarCurve(componentKeys("y"), interpolation);
        this.mZCurve = new ScalarCurve(componentKeys("z"), interpolation);
    }

    /** Return a new vector, so callers may edit it without altering the curve. */
    sample(time: number): float3 {
        return new float3(this.mXCurve.sample(time), this.mYCurve.sample(time), this.mZCurve.sample(time));
    }
}
