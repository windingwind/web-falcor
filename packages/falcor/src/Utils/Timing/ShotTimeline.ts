/**
 * Fixed-frame shot sampling, separate from the application's wall-clock Clock.
 * A frame always has the same authored time and seed, including after seeking.
 * ShotPlayback adds discontinuity detection for consumers of temporal state.
 */

import type { ScalarCurve } from "../../Scene/Animation/AnimationCurve.js";

// GPU-side seed parameters use unsigned 32-bit integers.
const kUint32Max = 0xffffffff;

/** Parameters of an immutable shot timeline; all times are in seconds. */
export interface ShotTimelineOptions {
    readonly frameRate: number;
    readonly seed?: number;
    /** Strictly increasing cut frames. Frame zero is always the first cut. */
    readonly cutFrames?: readonly number[];
    /** Optional mapping from presentation time to scene animation time. */
    readonly sourceTime?: ScalarCurve;
}

/** Pure sample shared by camera, animation, particles and event controllers. */
export interface ShotFrame {
    readonly frameIndex: number;
    readonly shotFrameIndex: number;
    readonly cutIndex: number;
    readonly isCut: boolean;
    readonly presentationTime: number;
    readonly sourceTime: number;
    readonly previousSourceTime: number;
    readonly sourceDeltaTime: number;
    readonly frameDuration: number;
    readonly seed: number;
}

/** Why a playback consumer must discard state before rendering this sample. */
export enum ShotDiscontinuity {
    None,
    Fresh,
    Cut,
    Seek,
}

/** A shot sample annotated for one consumer's playback order. */
export interface ShotPlaybackFrame extends ShotFrame {
    readonly discontinuity: ShotDiscontinuity;
}

/** Immutable timeline; does not mutate a Scene, Camera or the global Clock. */
export class ShotTimeline {
    private readonly mFrameRate: number;
    private readonly mSeed: number;
    private readonly mCuts: readonly number[];
    private readonly mSourceTime: ScalarCurve | undefined;

    constructor(options: ShotTimelineOptions) {
        if (!Number.isFinite(options.frameRate) || options.frameRate <= 0) {
            throw new Error("ShotTimeline frameRate must be finite and positive");
        }
        const seed = options.seed ?? 0;
        if (!Number.isInteger(seed) || seed < 0 || seed > kUint32Max) {
            throw new Error("ShotTimeline seed must be an unsigned 32-bit integer");
        }
        const cuts = [...(options.cutFrames ?? [0])];
        if (cuts[0] !== 0) throw new Error("ShotTimeline cutFrames must start at frame zero");
        for (let index = 0; index < cuts.length; index++) {
            validateFrameIndex(cuts[index]!);
            if (index > 0 && cuts[index]! <= cuts[index - 1]!) {
                throw new Error("ShotTimeline cutFrames must be strictly increasing");
            }
        }
        this.mFrameRate = options.frameRate;
        this.mSeed = seed;
        this.mCuts = Object.freeze(cuts);
        this.mSourceTime = options.sourceTime;
    }

    /** Random-access frame sample. Repeating a query produces the same values. */
    sample(frameIndex: number): ShotFrame {
        validateFrameIndex(frameIndex);
        let lower = 0;
        let upper = this.mCuts.length;
        while (upper - lower > 1) {
            const middle = Math.floor((lower + upper) / 2);
            if (this.mCuts[middle]! <= frameIndex) lower = middle;
            else upper = middle;
        }
        const cutFrame = this.mCuts[lower]!;
        const isCut = frameIndex === cutFrame;
        const presentationTime = frameIndex / this.mFrameRate;
        if (!Number.isFinite(presentationTime) || !Number.isFinite(1 / this.mFrameRate)) {
            throw new Error("ShotTimeline frame rate and index must produce finite times");
        }
        const previousTime = isCut ? presentationTime : (frameIndex - 1) / this.mFrameRate;
        const sourceTime = this.sourceTimeAt(presentationTime);
        const previousSourceTime = this.sourceTimeAt(previousTime);
        return Object.freeze({
            frameIndex,
            shotFrameIndex: frameIndex - cutFrame,
            cutIndex: lower,
            isCut,
            presentationTime,
            sourceTime,
            previousSourceTime,
            sourceDeltaTime: sourceTime - previousSourceTime,
            frameDuration: 1 / this.mFrameRate,
            seed: this.mSeed,
        });
    }

    /**
     * Source time at any presentation time, including between frames (e.g. a
     * shutter sub-sample). Frame samples use the same mapping, so sub-frame
     * consumers cannot drift from sample(); identity without a source curve.
     */
    sourceTimeAt(presentationTime: number): number {
        if (!Number.isFinite(presentationTime)) throw new Error("ShotTimeline presentation time must be finite");
        return this.mSourceTime?.sample(presentationTime) ?? presentationTime;
    }
}

/** Playback cursor for a renderer; nonconsecutive or repeated frames need replay. */
export class ShotPlayback {
    private mLastFrame: number | null = null;

    constructor(private readonly mTimeline: ShotTimeline) {}

    /** Start a new consumer/capture without changing the timeline's samples. */
    reset(): void {
        this.mLastFrame = null;
    }

    /**
     * Sample and mark a discontinuity. The caller resets graph/camera history
     * before rendering a marked frame. Simulations must replay from the cut when
     * seeking: a timestamp alone cannot reconstruct their accumulated state.
     */
    sample(frameIndex: number): ShotPlaybackFrame {
        const frame = this.mTimeline.sample(frameIndex);
        let discontinuity = ShotDiscontinuity.None;
        if (this.mLastFrame === null) discontinuity = ShotDiscontinuity.Fresh;
        else if (frame.isCut) discontinuity = ShotDiscontinuity.Cut;
        else if (frameIndex !== this.mLastFrame + 1) discontinuity = ShotDiscontinuity.Seek;
        this.mLastFrame = frameIndex;
        return Object.freeze({ ...frame, discontinuity });
    }
}

/** Frame indices must stay exact in JavaScript's integer representation. */
function validateFrameIndex(frameIndex: number): void {
    if (!Number.isSafeInteger(frameIndex) || frameIndex < 0) {
        throw new Error("ShotTimeline frame index must be a nonnegative safe integer");
    }
}
