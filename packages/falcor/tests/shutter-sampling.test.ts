/** Multi-clock shutter tests: sub-sample times, previous-time chaining, replay and solver steps are public API. */
import { describe, expect, it } from "vitest";
import { CurveInterpolation, ScalarCurve } from "../src/Scene/Animation/AnimationCurve.js";
import type { Scene } from "../src/Scene/Scene.js";
import { HitStopTimeline } from "../src/Utils/Timing/HitStopTimeline.js";
import { ShotDiscontinuity, ShotTimeline } from "../src/Utils/Timing/ShotTimeline.js";
import { applyShutterSubSample } from "../src/Utils/Timing/ShutterSceneDriver.js";
import {
    MultiClockShutter,
    ShutterClockKind,
    ShutterDistribution,
    ShutterPlayback,
    ShutterPosition,
    type MultiClockShutterOptions,
    type ShutterFrame,
    type ShutterPlaybackFrame,
} from "../src/Utils/Timing/ShutterSampling.js";

// Speed ramp used by several tests: full speed until 1 s, a linear slow-down to
// quarter speed by 2 s, then 4x slow motion. Source time is the integral of the
// speed; Hermite keys with the speeds as tangents reproduce the quadratic exactly.
const kRampCurve = new ScalarCurve(
    [
        { time: 0, value: 0, outTangent: 1 },
        { time: 1, value: 1, inTangent: 1, outTangent: 1 },
        { time: 2, value: 1.625, inTangent: 0.25, outTangent: 0.25 },
        { time: 4, value: 2.125, inTangent: 0.25 },
    ],
    CurveInterpolation.CubicHermite,
);

function rampSpeed(time: number): number {
    if (time < 1) return 1;
    if (time < 2) return 1 - 0.75 * (time - 1);
    return 0.25;
}

/** Composite Simpson rule; independent of the curve under test. */
function integrate(f: (x: number) => number, from: number, to: number, intervals = 2000): number {
    const h = (to - from) / intervals;
    let sum = f(from) + f(to);
    for (let index = 1; index < intervals; index++) sum += f(from + index * h) * (index % 2 === 1 ? 4 : 2);
    return (sum * h) / 3;
}

/** A deterministic, order-sensitive solver state, so missing or repeated steps change it. */
function advanceSolver(state: number, begin: number, end: number): number {
    let next = state;
    for (let step = begin; step < end; step++) next = (Math.imul(next, 31) + step + 1) >>> 0;
    return next;
}

/** Every clock of every sub-sample chains to the sub-sample before it. */
function expectChained(previous: ShutterFrame | null, frame: ShutterFrame): void {
    frame.subSamples.forEach((subSample, index) => {
        const before = index > 0 ? frame.subSamples[index - 1]! : previous?.subSamples[previous.subSamples.length - 1];
        expect(subSample.previousPresentationTime).toBe(before ? before.presentationTime : subSample.presentationTime);
        for (const [name, clock] of Object.entries(subSample.clocks)) {
            const beforeClock = before?.clocks[name];
            expect(clock.previousTime).toBe(beforeClock ? beforeClock.time : clock.time);
            expect(clock.deltaTime).toBe(clock.time - clock.previousTime);
            if (clock.steps) expect(clock.steps.begin).toBe(beforeClock ? beforeClock.steps!.end : clock.steps.end);
        }
    });
}

function makeRampShutter(cutFrames: readonly number[] = [0]) {
    return new MultiClockShutter({
        timeline: new ShotTimeline({ frameRate: 24, cutFrames, sourceTime: kRampCurve }),
        shutterAngleDegrees: 180,
        subSampleCount: 5,
        clocks: {
            camera: { kind: ShutterClockKind.Presentation },
            scene: { kind: ShutterClockKind.Source },
            particles: {
                kind: ShutterClockKind.Curve,
                curve: new ScalarCurve([
                    { time: 0, value: 0 },
                    { time: 10, value: 20 },
                ]),
            },
            cloth: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 60, drivenBy: "scene" },
        },
    });
}

describe("MultiClockShutter sub-samples", () => {
    it("splits the open shutter into box-weighted samples whose weights sum to one", () => {
        for (const subSampleCount of [1, 3, 10, 256]) {
            for (const distribution of [ShutterDistribution.Uniform, ShutterDistribution.Stratified]) {
                const shutter = new MultiClockShutter({
                    timeline: new ShotTimeline({ frameRate: 30 }),
                    shutterAngleDegrees: 270,
                    subSampleCount,
                    distribution,
                    jitterSeed: distribution === ShutterDistribution.Stratified ? 9 : undefined,
                    clocks: { scene: { kind: ShutterClockKind.Source } },
                });
                const frame = shutter.sample(7);
                expect(frame.subSamples).toHaveLength(subSampleCount);
                expect(frame.subSamples.reduce((sum, subSample) => sum + subSample.weight, 0)).toBeCloseTo(1, 12);
                expect(frame.shutterCloseTime - frame.shutterOpenTime).toBeCloseTo(0.75 / 30, 15);
                for (const subSample of frame.subSamples) {
                    expect(subSample.presentationTime).toBeGreaterThanOrEqual(frame.shutterOpenTime);
                    expect(subSample.presentationTime).toBeLessThan(frame.shutterCloseTime);
                }
            }
        }
    });

    it("renders a 0-degree shutter as one sample at the frame time", () => {
        const shutter = new MultiClockShutter({
            timeline: new ShotTimeline({ frameRate: 24, sourceTime: kRampCurve }),
            shutterAngleDegrees: 0,
            subSampleCount: 8,
            clocks: { scene: { kind: ShutterClockKind.Source } },
        });
        const frame = shutter.sample(36);
        expect(shutter.subSampleCount).toBe(1);
        expect(frame.subSamples).toHaveLength(1);
        expect(frame.subSamples[0]).toMatchObject({ weight: 1, presentationTime: 1.5 });
        expect(frame.subSamples[0]!.clocks.scene.time).toBe(frame.shot.sourceTime);
        expect(frame.subSamples[0]!.clocks.scene.previousTime).toBe(frame.shot.previousSourceTime);
        expect(frame.clocks.scene).toMatchObject({ open: frame.shot.sourceTime, close: frame.shot.sourceTime, span: 0 });
    });

    it("places the open interval at the start, centre or end of the frame", () => {
        const intervalOf = (position: ShutterPosition) => {
            const shutter = new MultiClockShutter({
                timeline: new ShotTimeline({ frameRate: 10 }),
                shutterAngleDegrees: 180,
                position,
                subSampleCount: 2,
                clocks: { camera: { kind: ShutterClockKind.Presentation } },
            });
            const frame = shutter.sample(4);
            return [frame.shutterOpenTime, frame.shutterCloseTime, ...frame.subSamples.map((subSample) => subSample.presentationTime)];
        };
        const expected = {
            [ShutterPosition.Start]: [0.4, 0.45, 0.4125, 0.4375],
            [ShutterPosition.Center]: [0.375, 0.425, 0.3875, 0.4125],
            [ShutterPosition.End]: [0.35, 0.4, 0.3625, 0.3875],
        };
        for (const position of [ShutterPosition.Start, ShutterPosition.Center, ShutterPosition.End]) {
            intervalOf(position).forEach((time, index) => expect(time).toBeCloseTo(expected[position][index]!, 14));
        }
    });

    it("keeps seeded stratified jitter inside its stratum and reproducible", () => {
        const makeShutter = (jitterSeed: number) =>
            new MultiClockShutter({
                timeline: new ShotTimeline({ frameRate: 24 }),
                shutterAngleDegrees: 360,
                subSampleCount: 4,
                distribution: ShutterDistribution.Stratified,
                jitterSeed,
                clocks: { camera: { kind: ShutterClockKind.Presentation } },
            });
        // Position of each sample within its own stratum, in [0, 1).
        const stratumOffsets = (frame: ShutterFrame) => {
            const stratumWidth = (frame.shutterCloseTime - frame.shutterOpenTime) / frame.subSamples.length;
            return frame.subSamples.map(
                (subSample) => (subSample.presentationTime - frame.shutterOpenTime) / stratumWidth - subSample.index,
            );
        };
        const frame = makeShutter(17).sample(12);
        for (const offset of stratumOffsets(frame)) {
            expect(offset).toBeGreaterThanOrEqual(0);
            expect(offset).toBeLessThan(1);
        }
        expect(makeShutter(17).sample(12)).toEqual(frame);
        expect(stratumOffsets(makeShutter(18).sample(12))).not.toEqual(stratumOffsets(frame));
        expect(stratumOffsets(makeShutter(17).sample(13))).not.toEqual(stratumOffsets(frame));
    });
});

describe("MultiClockShutter clocks", () => {
    it("chains previous times within and across frames for every clock", () => {
        const shutter = makeRampShutter();
        let previous: ShutterFrame | null = null;
        for (let frameIndex = 0; frameIndex < 72; frameIndex++) {
            const frame = shutter.sample(frameIndex);
            expectChained(previous, frame);
            previous = frame;
        }
    });

    it("restarts every clock at a cut, including the fresh start at frame zero", () => {
        const shutter = makeRampShutter([0, 30]);
        for (const cut of [0, 30]) {
            const first = shutter.sample(cut).subSamples[0]!;
            expect(first.previousPresentationTime).toBe(first.presentationTime);
            for (const clock of Object.values(first.clocks)) {
                expect(clock.previousTime).toBe(clock.time);
                expect(clock.deltaTime).toBe(0);
            }
            // Solvers reset at the cut: step zero is the cut frame's first sub-sample.
            expect(first.clocks.cloth.steps).toEqual({ begin: 0, end: 0 });
            expect(shutter.sample(cut).clocks.cloth.fixedStep!.replayFromCut).toEqual({ begin: 0, end: 0 });
        }
        expectChained(shutter.sample(30), shutter.sample(31));
    });

    it("samples every clock identically in any order", () => {
        const shutter = makeRampShutter([0, 20, 45]);
        const frames = [0, 5, 19, 20, 21, 44, 45, 70];
        const inOrder = new Map(frames.map((frameIndex) => [frameIndex, shutter.sample(frameIndex)]));
        for (const frameIndex of [70, 20, 0, 45, 19, 5, 44, 21]) expect(shutter.sample(frameIndex)).toEqual(inOrder.get(frameIndex));
    });

    it("integrates a speed ramp over the open shutter", () => {
        const shutter = makeRampShutter();
        for (let frameIndex = 20; frameIndex < 52; frameIndex++) {
            const frame = shutter.sample(frameIndex);
            const expectedSpan = integrate(rampSpeed, frame.shutterOpenTime, frame.shutterCloseTime);
            expect(frame.clocks.scene.span).toBeCloseTo(expectedSpan, 9);
            expect(frame.clocks.camera.span).toBeCloseTo(0.5 / 24, 14);
            // The in-frame sub-sample motion is the same integral between the first and last sample.
            const inFrameMotion = frame.subSamples.slice(1).reduce((sum, subSample) => sum + subSample.clocks.scene.deltaTime, 0);
            const first = frame.subSamples[0]!.presentationTime;
            const last = frame.subSamples[frame.subSamples.length - 1]!.presentationTime;
            expect(inFrameMotion).toBeCloseTo(integrate(rampSpeed, first, last), 9);
        }
        // In the 4x slow-motion section a frame integrates a quarter of the presentation span.
        const slow = shutter.sample(72);
        expect(slow.clocks.scene.span).toBeCloseTo(slow.clocks.camera.span / 4, 14);
    });

    it("holds the scene clock during hit-stop while presentation clocks keep their span", () => {
        const shutter = new MultiClockShutter({
            timeline: new HitStopTimeline({ frameRate: 24, frameCount: 48, events: [{ frame: 12, holdFrames: 6 }] }),
            shutterAngleDegrees: 180,
            subSampleCount: 16,
            clocks: {
                character: { kind: ShutterClockKind.Source },
                camera: { kind: ShutterClockKind.Presentation },
                cloth: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 240, drivenBy: "character" },
                sparks: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 240, drivenBy: "camera" },
            },
        });
        // A centred 180-degree shutter of frames 13..17 lies entirely inside the 12..18 hold.
        for (let frameIndex = 13; frameIndex <= 17; frameIndex++) {
            const frame = shutter.sample(frameIndex);
            expect(frame.clocks.character.span).toBe(0);
            expect(frame.clocks.camera.span).toBeCloseTo(0.5 / 24, 14);
            expect(frame.subSamples.every((subSample) => subSample.clocks.character.deltaTime === 0)).toBe(true);
            const cloth = frame.clocks.cloth.fixedStep!.advance;
            const sparks = frame.clocks.sparks.fixedStep!.advance;
            expect(cloth.end - cloth.begin).toBe(0);
            expect(sparks.end - sparks.begin).toBe(10);
        }
        // Frames straddling the hold edges blur partially; after the hold the source clock moves again.
        expect(shutter.sample(12).clocks.character.span).toBeCloseTo(0.25 / 24, 14);
        expect(shutter.sample(20).clocks.character.span).toBeCloseTo(0.5 / 24, 14);
    });
});

describe("MultiClockShutter fixed-step solvers", () => {
    it("covers the elapsed solver time with whole steps and no drift over long shots", () => {
        const shutter = new MultiClockShutter({
            timeline: new ShotTimeline({ frameRate: 24 }),
            shutterAngleDegrees: 180,
            subSampleCount: 4,
            clocks: {
                camera: { kind: ShutterClockKind.Presentation },
                solver: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 120, drivenBy: "camera" },
            },
        });
        // Sub-sample i of frame f is (f + i/8)/24 s after the origin: 5f + 5i/8 solver steps.
        const kExpectedStepsInFrame = [0, 0, 1, 1];
        // Collect mismatches instead of asserting 200k times; the test should stay fast.
        const mismatches: string[] = [];
        let previousEnd = 0;
        for (let frameIndex = 0; frameIndex <= 50000; frameIndex++) {
            const frame = shutter.sample(frameIndex);
            const solver = frame.clocks.solver.fixedStep!;
            if (solver.advance.begin !== previousEnd) mismatches.push(`frame ${frameIndex} begins at ${solver.advance.begin}`);
            previousEnd = solver.advance.end;
            frame.subSamples.forEach((subSample, index) => {
                const { steps, time, interpolation } = subSample.clocks.solver;
                const lag = subSample.clocks.camera.time - time;
                if (steps!.end !== 5 * frameIndex + kExpectedStepsInFrame[index]!) {
                    mismatches.push(`frame ${frameIndex}.${index} ends at ${steps!.end}`);
                }
                if (time !== solver.originTime + steps!.end / 120) mismatches.push(`frame ${frameIndex}.${index} solver time ${time}`);
                if (!(interpolation >= 0 && interpolation < 1) || Math.abs(lag - interpolation / 120) > 1e-9) {
                    mismatches.push(`frame ${frameIndex}.${index} interpolation ${interpolation} for lag ${lag}`);
                }
            });
        }
        expect(mismatches).toEqual([]);
    });

    it("counts incommensurate frame and step rates exactly", () => {
        const shutter = new MultiClockShutter({
            timeline: new ShotTimeline({ frameRate: 24 }),
            shutterAngleDegrees: 0,
            subSampleCount: 1,
            clocks: {
                camera: { kind: ShutterClockKind.Presentation },
                solver: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 100, drivenBy: "camera" },
            },
        });
        let total = 0;
        for (let frameIndex = 0; frameIndex < 20000; frameIndex++) {
            const { advance } = shutter.sample(frameIndex).clocks.solver.fixedStep!;
            total += advance.end - advance.begin;
            // Integer arithmetic reference: floor(100 f / 24) completed steps.
            expect(advance.end).toBe((100 * frameIndex - ((100 * frameIndex) % 24)) / 24);
            expect(total).toBe(advance.end);
        }
    });

    it("reports the replay from the cut that reproduces in-order solver state after a seek", () => {
        const shutter = makeRampShutter([0, 16]);
        const inOrder = new Map<number, number>();
        const playback = new ShutterPlayback(shutter);
        let state = 0;
        for (let frameIndex = 0; frameIndex < 40; frameIndex++) {
            const frame = playback.sample(frameIndex);
            if (frame.discontinuity !== ShotDiscontinuity.None) state = 0;
            for (const subSample of frame.subSamples) {
                state = advanceSolver(state, subSample.clocks.cloth.steps!.begin, subSample.clocks.cloth.steps!.end);
            }
            inOrder.set(frameIndex, state);
        }

        const renderAfterJump = (frame: ShutterPlaybackFrame<"camera" | "scene" | "particles" | "cloth">): number => {
            expect(frame.discontinuity).not.toBe(ShotDiscontinuity.None);
            const replay = frame.clocks.cloth.fixedStep!.replayFromCut;
            let jumped = advanceSolver(0, replay.begin, replay.end);
            for (const subSample of frame.subSamples) {
                jumped = advanceSolver(jumped, subSample.clocks.cloth.steps!.begin, subSample.clocks.cloth.steps!.end);
            }
            return jumped;
        };
        const seeking = new ShutterPlayback(shutter);
        for (const frameIndex of [33, 9, 20, 16, 5]) {
            const frame = seeking.sample(frameIndex);
            expect(renderAfterJump(frame)).toBe(inOrder.get(frameIndex));
            // Steps count from the reset at the frame's cut, so a cut frame replays nothing.
            const replay = frame.clocks.cloth.fixedStep!.replayFromCut;
            expect(replay.begin).toBe(0);
            if (frame.shot.isCut) expect(replay.end).toBe(0);
        }
    });

    it("refuses to run a solver backwards", () => {
        const reverse = new MultiClockShutter({
            timeline: new ShotTimeline({
                frameRate: 24,
                sourceTime: new ScalarCurve([
                    { time: 0, value: 2 },
                    { time: 2, value: 0 },
                ]),
            }),
            subSampleCount: 2,
            clocks: {
                scene: { kind: ShutterClockKind.Source },
                solver: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 60, drivenBy: "scene" },
            },
        });
        expect(() => reverse.sample(10)).toThrow("non-decreasing");
    });
});

describe("ShutterPlayback", () => {
    it("restarts the first sub-sample on fresh starts and seeks, and leaves continuous frames pure", () => {
        const shutter = makeRampShutter([0, 30]);
        const playback = new ShutterPlayback(shutter);
        const fresh = playback.sample(12);
        expect(fresh.discontinuity).toBe(ShotDiscontinuity.Fresh);
        const continuous = playback.sample(13);
        expect(continuous.discontinuity).toBe(ShotDiscontinuity.None);
        expect({ ...continuous, discontinuity: undefined }).toEqual({ ...shutter.sample(13), discontinuity: undefined });
        expect(playback.sample(30).discontinuity).toBe(ShotDiscontinuity.Cut);
        const seek = playback.sample(25);
        expect(seek.discontinuity).toBe(ShotDiscontinuity.Seek);

        for (const frame of [fresh, seek]) {
            const pure = shutter.sample(frame.shot.frameIndex);
            const first = frame.subSamples[0]!;
            expect(first.previousPresentationTime).toBe(first.presentationTime);
            for (const name of shutter.clockNames) {
                expect(first.clocks[name].time).toBe(pure.subSamples[0]!.clocks[name].time);
                expect(first.clocks[name].previousTime).toBe(first.clocks[name].time);
            }
            // The solver reaches the first sub-sample by replay instead of a step range from an unrendered frame.
            expect(first.clocks.cloth.steps).toEqual({
                begin: pure.subSamples[0]!.clocks.cloth.steps!.end,
                end: pure.subSamples[0]!.clocks.cloth.steps!.end,
            });
            expect(frame.clocks.cloth.fixedStep!.replayFromCut.end).toBe(first.clocks.cloth.steps!.end);
            expect(frame.subSamples.slice(1)).toEqual(pure.subSamples.slice(1));
        }
    });

    it("drives a scene's previous pose consistently through applyShutterSubSample", () => {
        const calls: string[] = [];
        const scene = {
            animate: (time: number) => calls.push(`animate ${time.toFixed(5)}`),
            camera: { resetHistory: () => calls.push("resetHistory") },
        } as unknown as Scene;
        const cameraControl = { apply: (_camera: unknown, time: number) => calls.push(`camera ${time.toFixed(5)}`) };
        const shutter = new MultiClockShutter({
            timeline: new ShotTimeline({
                frameRate: 10,
                sourceTime: new ScalarCurve([
                    { time: 0, value: 0 },
                    { time: 10, value: 5 },
                ]),
            }),
            shutterAngleDegrees: 180,
            subSampleCount: 2,
            clocks: { scene: { kind: ShutterClockKind.Source }, camera: { kind: ShutterClockKind.Presentation } },
        });
        const playback = new ShutterPlayback(shutter);
        const binding = { sceneClock: "scene", camera: { clock: "camera", control: cameraControl } } as const;
        for (const frameIndex of [4, 5]) {
            const frame = playback.sample(frameIndex);
            frame.subSamples.forEach((_subSample, index) => applyShutterSubSample(scene, frame, index, binding));
        }
        expect(calls).toEqual([
            // Fresh start: reset camera history and pose the scene twice so its previous pose is the current one.
            "resetHistory",
            "animate 0.19375",
            "animate 0.19375",
            "camera 0.38750",
            "animate 0.20625",
            "camera 0.41250",
            // Continuous frame: one pose per sub-sample; the previous pose is the last sub-sample's.
            "animate 0.24375",
            "camera 0.48750",
            "animate 0.25625",
            "camera 0.51250",
        ]);
        expect(() => applyShutterSubSample(scene, playback.sample(6), 2, binding)).toThrow("outside");
    });
});

describe("MultiClockShutter validation", () => {
    it("rejects invalid options with clear errors", () => {
        const timeline = new ShotTimeline({ frameRate: 24 });
        const clocks = { scene: { kind: ShutterClockKind.Source } };
        const make = (overrides: Record<string, unknown>) =>
            new MultiClockShutter({ timeline, subSampleCount: 4, clocks, ...overrides } as unknown as MultiClockShutterOptions);
        expect(() => make({ timeline: {} })).toThrow("ShotTimeline");
        for (const shutterAngleDegrees of [-1, 361, NaN]) expect(() => make({ shutterAngleDegrees })).toThrow("[0, 360]");
        expect(() => make({ position: 3 })).toThrow("ShutterPosition");
        for (const subSampleCount of [0, 1.5, 257, Infinity]) expect(() => make({ subSampleCount })).toThrow("subSampleCount");
        expect(() => make({ distribution: 5 })).toThrow("ShutterDistribution");
        expect(() => make({ distribution: ShutterDistribution.Stratified })).toThrow("jitterSeed");
        expect(() => make({ distribution: ShutterDistribution.Stratified, jitterSeed: -1 })).toThrow("jitterSeed");
        expect(() => make({ jitterSeed: 3 })).toThrow("only applies to Stratified");
        expect(() => make({ clocks: {} })).toThrow("at least one clock");
        expect(() => make({ clocks: { "": { kind: ShutterClockKind.Source } } })).toThrow("non-empty");
        expect(() => make({ clocks: { scene: { kind: 9 } } })).toThrow("ShutterClockKind");
        expect(() => make({ clocks: { scene: { kind: ShutterClockKind.Curve, curve: (time: number) => time } } })).toThrow("ScalarCurve");
        const solver = (stepsPerSecond: number, drivenBy: string) => ({ kind: ShutterClockKind.FixedStep, stepsPerSecond, drivenBy });
        expect(() => make({ clocks: { scene: clocks.scene, solver: solver(0, "scene") } })).toThrow("stepsPerSecond");
        expect(() => make({ clocks: { scene: clocks.scene, solver: solver(60, "camera") } })).toThrow("driven by");
        expect(() => make({ clocks: { scene: clocks.scene, solver: solver(60, "toString") } })).toThrow("driven by");
        expect(() => make({ clocks: { a: solver(60, "b"), b: solver(60, "a") } })).toThrow("driven by");
        const stratified = make({ distribution: ShutterDistribution.Stratified, jitterSeed: 1 });
        expect(() => stratified.sample(2 ** 32)).toThrow("unsigned 32-bit");
    });

    it("owns its clock descriptions", () => {
        const scene: { kind: ShutterClockKind } = { kind: ShutterClockKind.Source };
        const shutter = new MultiClockShutter({
            timeline: new ShotTimeline({ frameRate: 24, sourceTime: kRampCurve }),
            subSampleCount: 1,
            clocks: { scene: scene as { kind: ShutterClockKind.Source } },
        });
        const before = shutter.sample(30);
        scene.kind = ShutterClockKind.Presentation;
        expect(shutter.sample(30)).toEqual(before);
        expect(Object.isFrozen(before.subSamples[0]!.clocks.scene)).toBe(true);
    });
});
