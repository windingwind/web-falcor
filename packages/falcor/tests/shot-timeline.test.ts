/** Authored time/curve tests: replay and cut behavior are part of the public API. */
import { describe, expect, it } from "vitest";
import { CurveInterpolation, ScalarCurve, Vector3Curve } from "../src/Scene/Animation/AnimationCurve.js";
import { ShotDiscontinuity, ShotPlayback, ShotTimeline } from "../src/Utils/Timing/ShotTimeline.js";
import { float3 } from "../src/Utils/Math/Vector.js";

describe("authored animation curves", () => {
    it("clamps endpoints and holds step keys including exact boundaries", () => {
        const curve = new ScalarCurve(
            [
                { time: 2, value: 10 },
                { time: 4, value: 20 },
                { time: 7, value: 30 },
            ],
            CurveInterpolation.Step,
        );
        expect([-1, 2, 3, 4, 6, 7, 9].map((time) => curve.sample(time))).toEqual([10, 10, 10, 20, 20, 30, 30]);
    });

    it("scales Hermite derivatives by nonuniform segment duration", () => {
        // Both endpoint derivatives are one unit/second: the exact curve is y=t.
        const curve = new ScalarCurve(
            [
                { time: 0, value: 0, outTangent: 1 },
                { time: 4, value: 4, inTangent: 1, outTangent: 1 },
                { time: 5, value: 5, inTangent: 1 },
            ],
            CurveInterpolation.CubicHermite,
        );
        for (const time of [0, 0.5, 1, 3.5, 4, 4.25, 5]) expect(curve.sample(time)).toBeCloseTo(time, 12);
    });

    it("owns scalar/vector input values and returns independent vector samples", () => {
        const key = { time: 1, value: new float3(2, 4, 6) };
        const curve = new Vector3Curve([{ time: 0, value: new float3(0) }, key]);
        key.value.x = 100;
        const sample = curve.sample(0.5);
        expect([sample.x, sample.y, sample.z]).toEqual([1, 2, 3]);
        sample.x = -10;
        expect(curve.sample(0.5).x).toBe(1);
    });

    it("rejects ambiguous keys and non-finite samples", () => {
        expect(() => new ScalarCurve([])).toThrow("at least one key");
        expect(
            () =>
                new ScalarCurve([
                    { time: 1, value: 0 },
                    { time: 1, value: 1 },
                ]),
        ).toThrow("strictly increasing");
        expect(() => new ScalarCurve([{ time: 0, value: NaN }])).toThrow("finite");
        expect(() => new ScalarCurve([{ time: 0, value: 1, outTangent: Infinity }])).toThrow("outTangent");
        expect(() => new ScalarCurve([{ time: 0, value: 1 }]).sample(NaN)).toThrow("finite");
    });
});

describe("ShotTimeline", () => {
    it("replays identical samples in forward, reverse and shuffled order", () => {
        const timeline = new ShotTimeline({ frameRate: 30000 / 1001, seed: 0xffffffff, cutFrames: [0, 24, 60] });
        const indices = [0, 1, 23, 24, 25, 59, 60, 90];
        const reference = new Map(indices.map((frame) => [frame, timeline.sample(frame)]));
        for (const frame of [90, 24, 1, 60, 23, 25, 0, 59]) expect(timeline.sample(frame)).toEqual(reference.get(frame));
        expect(timeline.sample(24)).toMatchObject({ isCut: true, cutIndex: 1, shotFrameIndex: 0, sourceDeltaTime: 0 });
        expect(timeline.sample(25).sourceDeltaTime).toBeCloseTo(1001 / 30000, 12);
    });

    it("samples source-time curves independently of presentation time", () => {
        const sourceTime = new ScalarCurve([
            { time: 0, value: 2 },
            { time: 1, value: 0 },
        ]);
        const timeline = new ShotTimeline({ frameRate: 24, sourceTime });
        expect(timeline.sample(12)).toMatchObject({ presentationTime: 0.5, sourceTime: 1, seed: 0 });
        expect(timeline.sample(12).sourceDeltaTime).toBeCloseTo(-2 / 24, 12);
    });

    it("maps sub-frame presentation times through the same source curve as frames", () => {
        const sourceTime = new ScalarCurve([
            { time: 0, value: 0 },
            { time: 1, value: 0.25 },
        ]);
        const timeline = new ShotTimeline({ frameRate: 24, sourceTime });
        expect(timeline.sourceTimeAt(12 / 24)).toBe(timeline.sample(12).sourceTime);
        expect(timeline.sourceTimeAt(0.3)).toBeCloseTo(0.075, 14);
        expect(new ShotTimeline({ frameRate: 24 }).sourceTimeAt(-0.01)).toBe(-0.01);
        expect(() => timeline.sourceTimeAt(NaN)).toThrow("finite");
    });

    it("separates authored cuts and playback seeks from pure frame values", () => {
        const timeline = new ShotTimeline({ frameRate: 24, cutFrames: [0, 3] });
        const playback = new ShotPlayback(timeline);
        expect(playback.sample(0).discontinuity).toBe(ShotDiscontinuity.Fresh);
        expect(playback.sample(1).discontinuity).toBe(ShotDiscontinuity.None);
        expect(playback.sample(3).discontinuity).toBe(ShotDiscontinuity.Cut);
        expect(playback.sample(8).discontinuity).toBe(ShotDiscontinuity.Seek);
        expect(playback.sample(8).discontinuity).toBe(ShotDiscontinuity.Seek);
        playback.reset();
        expect(playback.sample(8).discontinuity).toBe(ShotDiscontinuity.Fresh);
    });

    it("rejects invalid rates, seeds, cuts and inexact frame indices", () => {
        for (const frameRate of [0, -1, NaN, Infinity]) expect(() => new ShotTimeline({ frameRate })).toThrow("frameRate");
        expect(() => new ShotTimeline({ frameRate: 24, seed: -1 })).toThrow("seed");
        expect(() => new ShotTimeline({ frameRate: 24, cutFrames: [] })).toThrow("frame zero");
        expect(() => new ShotTimeline({ frameRate: 24, cutFrames: [0, 2, 2] })).toThrow("strictly increasing");
        expect(() => new ShotTimeline({ frameRate: 24 }).sample(Number.MAX_SAFE_INTEGER + 1)).toThrow("safe integer");
    });
});
