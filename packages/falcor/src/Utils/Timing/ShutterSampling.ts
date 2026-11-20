/**
 * Multi-clock shutter sampling on top of ShotTimeline. One presentation frame
 * drives several named clocks (scene animation, camera or particles, fixed-step
 * solvers) at motion-blur sub-samples whose previous times chain from sample to
 * sample. Like ShotTimeline it is pure and random-access; ShutterPlayback adds
 * ShotPlayback's discontinuity protocol. Nothing here mutates a Scene, Camera or
 * the application Clock; the caller owns rendering and accumulation.
 */

import { ScalarCurve } from "../../Scene/Animation/AnimationCurve.js";
import { seededUniform } from "../Sampling/SeededNoise.js";
import { ShotDiscontinuity, ShotPlayback, ShotTimeline, type ShotFrame } from "./ShotTimeline.js";

// A rotary film shutter's full revolution; 180 degrees exposes half of every frame.
const kFullShutterDegrees = 360;
// The conventional film shutter angle (the "180-degree rule" of cinematography).
const kDefaultShutterAngleDegrees = 180;
// Upper bound chosen for this API: every sub-sample is a full render, and far
// fewer time samples per frame suffice for box-filtered motion blur.
const kMaxSubSamples = 256;
// Step counts absorb this fraction of a step of floating-point error, so exactly
// commensurate rates (e.g. 24 fps driving a 120 Hz solver) never lose a step to
// rounding. One millionth of a step is far above double rounding for realistic
// shot lengths and far below any meaningful solver time.
const kStepBoundaryTolerance = 1e-6;
// Uniform sampling uses the midpoint of each stratum: the midpoint rule of the
// box-filtered exposure integral, so a 360-degree shutter spaces samples evenly
// across frame boundaries too.
const kStratumMidpoint = 0.5;
// SeededNoise indices and seeds are unsigned 32-bit integers.
const kUint32Max = 0xffffffff;

/** Where the open shutter interval sits relative to the frame's presentation time (as Blender's motion-blur position). */
export enum ShutterPosition {
    /** The shutter opens at the frame time: [t, t + open). */
    Start,
    /** The open interval is centred on the frame time: [t - open/2, t + open/2). */
    Center,
    /** The shutter closes at the frame time: [t - open, t). */
    End,
}

/** How sub-sample times are placed in the open shutter interval. */
export enum ShutterDistribution {
    /** Midpoints of equal strata; identical in every frame. */
    Uniform,
    /** One seeded random time per stratum, addressed by frame and sub-sample index. */
    Stratified,
}

/** How a named clock derives its time from presentation time. */
export enum ShutterClockKind {
    /** Presentation time itself, e.g. camera tracks, particles or screen effects that ignore speed ramps. */
    Presentation,
    /** The timeline's source time (speed ramp or hit-stop), e.g. character and scene animation. */
    Source,
    /** An independent ScalarCurve from presentation time to this clock's time. */
    Curve,
    /** A solver that advances in whole steps of another (analytic) clock's time. */
    FixedStep,
}

/** Clock equal to presentation time. */
export interface PresentationClockDesc {
    readonly kind: ShutterClockKind.Presentation;
}

/** Clock following the timeline's source-time mapping. */
export interface SourceClockDesc {
    readonly kind: ShutterClockKind.Source;
}

/** Clock mapped from presentation time by its own curve. */
export interface CurveClockDesc {
    readonly kind: ShutterClockKind.Curve;
    readonly curve: ScalarCurve;
}

/**
 * Fixed-step solver clock. Step zero is the solver state at the first sub-sample
 * of the shot's cut frame; the solver then advances whole steps of 1/stepsPerSecond
 * of the driving clock's time and never runs backwards.
 */
export interface FixedStepClockDesc<Name extends string = string> {
    readonly kind: ShutterClockKind.FixedStep;
    /** Solver rate in steps per second of the driving clock; finite and positive. */
    readonly stepsPerSecond: number;
    /** Name of a Presentation, Source or Curve clock of the same shutter. */
    readonly drivenBy: NoInfer<Name>;
}

/** One named clock of a MultiClockShutter. */
export type ShutterClockDesc<Name extends string = string> =
    PresentationClockDesc | SourceClockDesc | CurveClockDesc | FixedStepClockDesc<Name>;

/** Named clock descriptions; the names key every per-clock result. */
export type ShutterClocks<Name extends string = string> = { readonly [Key in Name]: ShutterClockDesc<Name> };

/** Immutable shutter parameters; validated once by the constructor. */
export interface MultiClockShutterOptions<Name extends string = string> {
    /** Shot timeline (or HitStopTimeline) providing frames, cuts and source time. */
    readonly timeline: ShotTimeline;
    /** Open part of each frame in degrees, [0, 360]; 0 is an instantaneous single sample. Default 180. */
    readonly shutterAngleDegrees?: number;
    /** Placement of the open interval around the frame time. Default Center. */
    readonly position?: ShutterPosition;
    /** Sub-samples per frame, an integer in [1, 256]; a 0-degree shutter always uses one. */
    readonly subSampleCount: number;
    /** Placement of sub-samples within the open interval. Default Uniform. */
    readonly distribution?: ShutterDistribution;
    /** Unsigned 32-bit seed, required by (and only allowed with) Stratified sampling. */
    readonly jitterSeed?: number;
    /** Named clocks, at least one. */
    readonly clocks: ShutterClocks<Name>;
}

/** Half-open range [begin, end) of solver step indices counted from the reset at the shot's cut. */
export interface FixedStepRange {
    readonly begin: number;
    readonly end: number;
}

/** One clock at one sub-sample. */
export interface ShutterClockSample {
    /** This clock's time at the sub-sample; for a fixed-step clock, the time of its last completed step. */
    readonly time: number;
    /** This clock's time at the previous posed sub-sample; equal to `time` at a cut or playback discontinuity. */
    readonly previousTime: number;
    /** time - previousTime. */
    readonly deltaTime: number;
    /** Fixed-step clocks: the steps to run between previousTime and time. Null for analytic clocks. */
    readonly steps: FixedStepRange | null;
    /** Fixed-step clocks: how far the driving clock is past `time`, in steps, [0, 1). Zero for analytic clocks. */
    readonly interpolation: number;
}

/** One time sample of the open shutter, to be rendered and accumulated with its weight. */
export interface ShutterSubSample<Name extends string = string> {
    readonly index: number;
    /** Box-filter weight; the weights of a frame sum to one. */
    readonly weight: number;
    readonly presentationTime: number;
    /** Presentation time of the previous posed sub-sample; equal at a cut or playback discontinuity. */
    readonly previousPresentationTime: number;
    readonly clocks: Readonly<Record<Name, ShutterClockSample>>;
}

/** Solver bookkeeping of one fixed-step clock for a whole frame. */
export interface FixedStepFrame {
    readonly stepsPerSecond: number;
    /** Driving-clock time of step zero: its value at the first sub-sample of the shot's cut frame. */
    readonly originTime: number;
    /** All steps this frame's sub-samples run, from the first sub-sample's begin to the last one's end. */
    readonly advance: FixedStepRange;
    /** Steps that bring a solver reset at the cut to this frame's starting state, [0, advance.begin). */
    readonly replayFromCut: FixedStepRange;
}

/** One clock over a whole frame's open shutter. */
export interface ShutterClockFrame {
    /** Clock time when the shutter opens. */
    readonly open: number;
    /** Clock time when the shutter closes. */
    readonly close: number;
    /** close - open: the clock time a box shutter integrates, which sets the blur length. */
    readonly span: number;
    /** Solver bookkeeping for fixed-step clocks; null for analytic clocks. */
    readonly fixedStep: FixedStepFrame | null;
}

/** Pure shutter sample of one presentation frame. */
export interface ShutterFrame<Name extends string = string> {
    /** The ShotTimeline sample of this frame (cut, seed, frame-time source clock). */
    readonly shot: ShotFrame;
    /** Presentation time at which the shutter opens; equals the frame time for a 0-degree shutter. */
    readonly shutterOpenTime: number;
    /** Presentation time at which the shutter closes. */
    readonly shutterCloseTime: number;
    readonly clocks: Readonly<Record<Name, ShutterClockFrame>>;
    readonly subSamples: readonly ShutterSubSample<Name>[];
}

/** A shutter frame annotated for one consumer's playback order. */
export interface ShutterPlaybackFrame<Name extends string = string> extends ShutterFrame<Name> {
    readonly discontinuity: ShotDiscontinuity;
}

/**
 * Immutable multi-clock shutter. sample(frameIndex) returns the same frame in any
 * call order: the first sub-sample's previous time is the last sub-sample of the
 * previous frame, or its own time on the shot's cut frame.
 */
export class MultiClockShutter<Name extends string = string> {
    private readonly mTimeline: ShotTimeline;
    private readonly mOpenFraction: number;
    private readonly mPosition: ShutterPosition;
    private readonly mSubSampleCount: number;
    private readonly mDistribution: ShutterDistribution;
    private readonly mJitterSeed: number;
    private readonly mClockNames: readonly Name[];
    private readonly mClocks: ReadonlyMap<Name, ShutterClockDesc<Name>>;

    constructor(options: MultiClockShutterOptions<Name>) {
        if (!(options.timeline instanceof ShotTimeline)) throw new Error("MultiClockShutter timeline must be a ShotTimeline");
        const angle = options.shutterAngleDegrees ?? kDefaultShutterAngleDegrees;
        if (!Number.isFinite(angle) || angle < 0 || angle > kFullShutterDegrees) {
            throw new Error("MultiClockShutter shutterAngleDegrees must be within [0, 360]");
        }
        const position = options.position ?? ShutterPosition.Center;
        if (![ShutterPosition.Start, ShutterPosition.Center, ShutterPosition.End].includes(position)) {
            throw new Error("MultiClockShutter position must be a ShutterPosition value");
        }
        const count = options.subSampleCount;
        if (!Number.isSafeInteger(count) || count < 1 || count > kMaxSubSamples) {
            throw new Error(`MultiClockShutter subSampleCount must be an integer within [1, ${kMaxSubSamples}]`);
        }
        const distribution = options.distribution ?? ShutterDistribution.Uniform;
        if (![ShutterDistribution.Uniform, ShutterDistribution.Stratified].includes(distribution)) {
            throw new Error("MultiClockShutter distribution must be a ShutterDistribution value");
        }
        if (distribution === ShutterDistribution.Stratified) {
            const seed = options.jitterSeed;
            if (seed === undefined || !Number.isInteger(seed) || seed < 0 || seed > kUint32Max) {
                throw new Error("MultiClockShutter Stratified sampling needs an unsigned 32-bit jitterSeed");
            }
        } else if (options.jitterSeed !== undefined) {
            // A seed that silently does nothing would hide a configuration mistake.
            throw new Error("MultiClockShutter jitterSeed only applies to Stratified sampling");
        }

        this.mTimeline = options.timeline;
        this.mOpenFraction = angle / kFullShutterDegrees;
        this.mPosition = position;
        // An instantaneous shutter has one distinct time; repeating it would only repeat renders.
        this.mSubSampleCount = angle === 0 ? 1 : count;
        this.mDistribution = distribution;
        this.mJitterSeed = options.jitterSeed ?? 0;
        this.mClocks = validateClocks(options.clocks);
        this.mClockNames = Object.freeze([...this.mClocks.keys()]);
    }

    /** The timeline whose frames, cuts and source mapping this shutter samples. */
    get timeline(): ShotTimeline {
        return this.mTimeline;
    }

    /** Clock names in declaration order. */
    get clockNames(): readonly Name[] {
        return this.mClockNames;
    }

    /** Sub-samples per frame after the 0-degree rule is applied. */
    get subSampleCount(): number {
        return this.mSubSampleCount;
    }

    /** Random-access frame sample; repeating a query produces the same values. */
    sample(frameIndex: number): ShutterFrame<Name> {
        const shot = this.mTimeline.sample(frameIndex);
        const times = this.subSampleTimes(shot);
        // The cut frame has no posed predecessor in its shot, so it is its own previous sample.
        const previousTime = shot.isCut ? times[0]! : this.lastSubSampleTime(this.mTimeline.sample(frameIndex - 1));
        const cutShot = shot.isCut ? shot : this.mTimeline.sample(frameIndex - shot.shotFrameIndex);
        const originTime = this.subSampleTimes(cutShot)[0]!;
        const { open, close } = this.openInterval(shot);
        const chain = [previousTime, ...times];

        const clockSamples = new Map<Name, ShutterClockSample[]>();
        const clockFrames = new Map<Name, ShutterClockFrame>();
        for (const name of this.mClockNames) {
            const desc = this.mClocks.get(name)!;
            if (desc.kind === ShutterClockKind.FixedStep) {
                const solver = new FixedStepEvaluator(name, desc, this.analyticClock(desc.drivenBy), originTime, frameIndex);
                clockSamples.set(name, solver.sampleChain(chain));
                clockFrames.set(name, solver.frame(open, close, clockSamples.get(name)!));
            } else {
                const clock = this.analyticClock(name);
                const values = chain.map(clock);
                clockSamples.set(name, analyticChain(values));
                const openTime = clock(open);
                const closeTime = clock(close);
                clockFrames.set(name, Object.freeze({ open: openTime, close: closeTime, span: closeTime - openTime, fixedStep: null }));
            }
        }

        const weight = 1 / times.length;
        const subSamples = times.map((presentationTime, index) =>
            Object.freeze({
                index,
                weight,
                presentationTime,
                previousPresentationTime: chain[index]!,
                clocks: Object.freeze(recordOf(this.mClockNames, (name) => clockSamples.get(name)![index]!)),
            }),
        );
        return Object.freeze({
            shot,
            shutterOpenTime: open,
            shutterCloseTime: close,
            clocks: Object.freeze(recordOf(this.mClockNames, (name) => clockFrames.get(name)!)),
            subSamples: Object.freeze(subSamples),
        });
    }

    /** Presentation-time interval in which the shutter is open. */
    private openInterval(shot: ShotFrame): { open: number; close: number } {
        const length = this.mOpenFraction * shot.frameDuration;
        let open = shot.presentationTime;
        if (this.mPosition === ShutterPosition.Center) open -= length / 2;
        else if (this.mPosition === ShutterPosition.End) open -= length;
        return { open, close: open + length };
    }

    /** Sub-sample presentation times of a frame, increasing within the open interval. */
    private subSampleTimes(shot: ShotFrame): number[] {
        if (this.mOpenFraction === 0) return [shot.presentationTime];
        const { open, close } = this.openInterval(shot);
        const count = this.mSubSampleCount;
        const times: number[] = [];
        for (let index = 0; index < count; index++) {
            const offset = this.mDistribution === ShutterDistribution.Stratified ? this.jitter(shot.frameIndex, index) : kStratumMidpoint;
            times.push(open + ((index + offset) / count) * (close - open));
        }
        return times;
    }

    private lastSubSampleTime(shot: ShotFrame): number {
        const times = this.subSampleTimes(shot);
        return times[times.length - 1]!;
    }

    /** Stratum offset in [0, 1) addressed by absolute frame and sub-sample, so seeking reproduces it. */
    private jitter(frameIndex: number, subSampleIndex: number): number {
        if (frameIndex > kUint32Max) throw new Error("MultiClockShutter Stratified sampling indexes frames as unsigned 32-bit integers");
        return seededUniform(this.mJitterSeed, frameIndex, subSampleIndex);
    }

    /** Presentation-to-clock mapping of an analytic (non-solver) clock. */
    private analyticClock(name: Name): (presentationTime: number) => number {
        const desc = this.mClocks.get(name)!;
        switch (desc.kind) {
            case ShutterClockKind.Presentation:
                return (presentationTime) => presentationTime;
            case ShutterClockKind.Source:
                return (presentationTime) => this.mTimeline.sourceTimeAt(presentationTime);
            case ShutterClockKind.Curve:
                return (presentationTime) => desc.curve.sample(presentationTime);
            case ShutterClockKind.FixedStep:
                // Rejected by validateClocks; kept so the switch stays exhaustive.
                throw new Error(`MultiClockShutter clock '${name}' is not analytic`);
        }
    }
}

/**
 * Playback cursor over a MultiClockShutter for one renderer. It reuses
 * ShotPlayback's Fresh/Cut/Seek detection. A marked frame restarts like a cut:
 * its first sub-sample is its own previous sample for every clock (reset camera
 * and graph history), and fixed-step solvers reset at the cut and run
 * `replayFromCut` before the sub-sample steps. Continuous frames are unchanged.
 */
export class ShutterPlayback<Name extends string = string> {
    private readonly mPlayback: ShotPlayback;

    constructor(private readonly mShutter: MultiClockShutter<Name>) {
        this.mPlayback = new ShotPlayback(mShutter.timeline);
    }

    /** Start a new consumer/capture without changing the shutter's samples. */
    reset(): void {
        this.mPlayback.reset();
    }

    /** Sample and annotate; an invalid frame throws before the cursor moves. */
    sample(frameIndex: number): ShutterPlaybackFrame<Name> {
        const frame = this.mShutter.sample(frameIndex);
        const { discontinuity } = this.mPlayback.sample(frameIndex);
        const posed = discontinuity === ShotDiscontinuity.None ? frame : restartFrame(frame);
        return Object.freeze({ ...posed, discontinuity });
    }
}

/** Whole-step evaluation of one fixed-step clock over one frame's sample chain. */
class FixedStepEvaluator<Name extends string> {
    private readonly mStepsPerSecond: number;
    private readonly mOriginValue: number;

    constructor(
        private readonly mName: Name,
        desc: FixedStepClockDesc<Name>,
        private readonly mDrivingClock: (presentationTime: number) => number,
        private readonly mOriginTime: number,
        private readonly mFrameIndex: number,
    ) {
        this.mStepsPerSecond = desc.stepsPerSecond;
        this.mOriginValue = mDrivingClock(mOriginTime);
    }

    /** Samples for [previous, sub-sample 0, ..., sub-sample N-1]; returns one per sub-sample. */
    sampleChain(chain: readonly number[]): ShutterClockSample[] {
        const positions = chain.map((presentationTime) => this.stepPosition(presentationTime));
        const samples: ShutterClockSample[] = [];
        for (let index = 1; index < positions.length; index++) {
            const previous = positions[index - 1]!;
            const current = positions[index]!;
            if (current.steps < previous.steps) {
                throw new Error(
                    `MultiClockShutter fixed-step clock '${this.mName}' would step backwards at frame ${this.mFrameIndex}; ` +
                        "drive solvers from a non-decreasing clock",
                );
            }
            const time = this.solverTime(current.steps);
            const previousTime = this.solverTime(previous.steps);
            samples.push(
                Object.freeze({
                    time,
                    previousTime,
                    deltaTime: time - previousTime,
                    steps: Object.freeze({ begin: previous.steps, end: current.steps }),
                    interpolation: current.interpolation,
                }),
            );
        }
        return samples;
    }

    /** Frame summary; the open edge of a cut frame may precede step zero and then reads the origin. */
    frame(open: number, close: number, samples: readonly ShutterClockSample[]): ShutterClockFrame {
        const openTime = this.solverTime(this.stepPosition(open).steps);
        const closeTime = this.solverTime(this.stepPosition(close).steps);
        const begin = samples[0]!.steps!.begin;
        const end = samples[samples.length - 1]!.steps!.end;
        const fixedStep: FixedStepFrame = Object.freeze({
            stepsPerSecond: this.mStepsPerSecond,
            originTime: this.mOriginValue,
            advance: Object.freeze({ begin, end }),
            replayFromCut: Object.freeze({ begin: 0, end: begin }),
        });
        return Object.freeze({ open: openTime, close: closeTime, span: closeTime - openTime, fixedStep });
    }

    /**
     * Completed steps at a presentation time, from the absolute elapsed driving
     * time rather than a running sum, so long shots cannot accumulate drift.
     */
    private stepPosition(presentationTime: number): { steps: number; interpolation: number } {
        // The solver does not exist before its shot's first sub-sample.
        if (presentationTime < this.mOriginTime) return { steps: 0, interpolation: 0 };
        const position = (this.mDrivingClock(presentationTime) - this.mOriginValue) * this.mStepsPerSecond;
        const steps = Math.floor(position + kStepBoundaryTolerance);
        if (steps < 0) {
            throw new Error(
                `MultiClockShutter fixed-step clock '${this.mName}' fell before its cut origin at frame ${this.mFrameIndex}; ` +
                    "drive solvers from a non-decreasing clock",
            );
        }
        if (!Number.isSafeInteger(steps)) {
            throw new Error(
                `MultiClockShutter fixed-step clock '${this.mName}' step count is not a safe integer at frame ${this.mFrameIndex}`,
            );
        }
        // The tolerance can put position a hair below steps; the solver is then exactly on its step.
        return { steps, interpolation: Math.max(position - steps, 0) };
    }

    private solverTime(steps: number): number {
        return this.mOriginValue + steps / this.mStepsPerSecond;
    }
}

/** Analytic clock samples from values at [previous, sub-sample 0, ..., sub-sample N-1]. */
function analyticChain(values: readonly number[]): ShutterClockSample[] {
    const samples: ShutterClockSample[] = [];
    for (let index = 1; index < values.length; index++) {
        const time = values[index]!;
        const previousTime = values[index - 1]!;
        samples.push(Object.freeze({ time, previousTime, deltaTime: time - previousTime, steps: null, interpolation: 0 }));
    }
    return samples;
}

/**
 * The same frame as rendered right after a reset: the first sub-sample is its
 * own previous sample, and solvers reach its state by replay from the cut.
 */
function restartFrame<Name extends string>(frame: ShutterFrame<Name>): ShutterFrame<Name> {
    const first = frame.subSamples[0]!;
    const names = Object.keys(first.clocks) as Name[];
    const restartedClocks = recordOf(names, (name) => {
        const clock = first.clocks[name];
        const steps = clock.steps && Object.freeze({ begin: clock.steps.end, end: clock.steps.end });
        return Object.freeze({ ...clock, previousTime: clock.time, deltaTime: 0, steps });
    });
    const restartedFirst: ShutterSubSample<Name> = Object.freeze({
        ...first,
        previousPresentationTime: first.presentationTime,
        clocks: Object.freeze(restartedClocks),
    });
    const clockFrames = recordOf(names, (name) => {
        const clockFrame = frame.clocks[name];
        if (!clockFrame.fixedStep) return clockFrame;
        const begin = restartedClocks[name].steps!.begin;
        const fixedStep: FixedStepFrame = Object.freeze({
            ...clockFrame.fixedStep,
            advance: Object.freeze({ begin, end: clockFrame.fixedStep.advance.end }),
            replayFromCut: Object.freeze({ begin: 0, end: begin }),
        });
        return Object.freeze({ ...clockFrame, fixedStep });
    });
    return Object.freeze({
        ...frame,
        clocks: Object.freeze(clockFrames),
        subSamples: Object.freeze([restartedFirst, ...frame.subSamples.slice(1)]),
    });
}

/** Copy and check clock descriptors; solver clocks must name an analytic clock. */
function validateClocks<Name extends string>(clocks: ShutterClocks<Name>): ReadonlyMap<Name, ShutterClockDesc<Name>> {
    if (clocks === null || typeof clocks !== "object") throw new Error("MultiClockShutter clocks must be an object of named clocks");
    const entries = Object.entries(clocks) as [Name, ShutterClockDesc<Name>][];
    if (entries.length === 0) throw new Error("MultiClockShutter needs at least one clock");
    const result = new Map<Name, ShutterClockDesc<Name>>();
    for (const [name, desc] of entries) {
        if (name.length === 0) throw new Error("MultiClockShutter clock names must be non-empty");
        if (desc === null || typeof desc !== "object") throw new Error(`MultiClockShutter clock '${name}' must be a clock description`);
        switch (desc.kind) {
            case ShutterClockKind.Presentation:
            case ShutterClockKind.Source:
                break;
            case ShutterClockKind.Curve:
                if (!(desc.curve instanceof ScalarCurve)) throw new Error(`MultiClockShutter curve clock '${name}' needs a ScalarCurve`);
                break;
            case ShutterClockKind.FixedStep: {
                if (!Number.isFinite(desc.stepsPerSecond) || desc.stepsPerSecond <= 0) {
                    throw new Error(`MultiClockShutter fixed-step clock '${name}' stepsPerSecond must be finite and positive`);
                }
                // hasOwn first: a name such as "toString" must not resolve through the prototype.
                const driver = Object.hasOwn(clocks, desc.drivenBy) ? clocks[desc.drivenBy] : undefined;
                if (driver === undefined || driver.kind === ShutterClockKind.FixedStep) {
                    throw new Error(`MultiClockShutter fixed-step clock '${name}' must be driven by a Presentation, Source or Curve clock`);
                }
                break;
            }
            default:
                throw new Error(`MultiClockShutter clock '${name}' kind must be a ShutterClockKind value`);
        }
        // Own the description: editing the caller's object must not change a validated shutter.
        result.set(name, Object.freeze({ ...desc }));
    }
    return result;
}

/** Build a record with one value per clock name, in declaration order. */
function recordOf<Name extends string, Value>(names: readonly Name[], valueOf: (name: Name) => Value): Record<Name, Value> {
    const record = {} as Record<Name, Value>;
    for (const name of names) record[name] = valueOf(name);
    return record;
}
