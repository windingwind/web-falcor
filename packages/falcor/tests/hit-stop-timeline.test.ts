/** Hit-stop changes the source clock while presentation time keeps advancing. */
import { describe, expect, it } from "vitest";
import { HitStopTimeline } from "../src/Utils/Timing/HitStopTimeline.js";
import { ShotPlayback, ShotDiscontinuity } from "../src/Utils/Timing/ShotTimeline.js";

describe("HitStopTimeline", () => {
    it("holds the impact pose, then resumes without skipping scene time", () => {
        const timeline = new HitStopTimeline({
            frameRate: 30,
            frameCount: 30,
            events: [
                { frame: 6, holdFrames: 3 },
                { frame: 15, holdFrames: 2 },
            ],
        });
        for (const frame of [9, 7, 6, 8]) expect(timeline.sample(frame).sourceTime).toBe(6 / 30);
        expect(timeline.sample(10).sourceTime).toBeCloseTo(7 / 30, 14);
        expect(timeline.sample(17).sourceTime).toBeCloseTo(12 / 30, 14);
        expect(timeline.sample(18).sourceTime).toBeCloseTo(13 / 30, 14);
        expect(timeline.sample(8).presentationTime).toBe(8 / 30);
        expect(timeline.sample(8).sourceDeltaTime).toBe(0);
    });
    it("uses the existing cut and seek protocol", () => {
        const timeline = new HitStopTimeline({
            frameRate: 24,
            frameCount: 24,
            events: [{ frame: 0, holdFrames: 2 }],
            cutFrames: [0, 12],
            seed: 17,
        });
        const playback = new ShotPlayback(timeline);
        expect(playback.sample(0).discontinuity).toBe(ShotDiscontinuity.Fresh);
        expect(playback.sample(1).discontinuity).toBe(ShotDiscontinuity.None);
        expect(playback.sample(12).discontinuity).toBe(ShotDiscontinuity.Cut);
        expect(playback.sample(8).discontinuity).toBe(ShotDiscontinuity.Seek);
        expect(timeline.sample(3).sourceTime).toBeCloseTo(1 / 24, 14);
    });
    it("rejects overlapping and out-of-shot events", () => {
        expect(() => new HitStopTimeline({ frameRate: 30, frameCount: 10, events: [{ frame: 8, holdFrames: 2 }] })).toThrow("contained");
        expect(
            () =>
                new HitStopTimeline({
                    frameRate: 30,
                    frameCount: 10,
                    events: [
                        { frame: 2, holdFrames: 3 },
                        { frame: 4, holdFrames: 1 },
                    ],
                }),
        ).toThrow("disjoint");
        const timeline = new HitStopTimeline({ frameRate: 30, frameCount: 1, events: [] });
        expect(timeline.sample(0).sourceTime).toBe(0);
        expect(() => timeline.sample(1)).toThrow("outside");
    });
});
