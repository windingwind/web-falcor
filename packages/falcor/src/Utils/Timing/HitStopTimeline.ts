/**
 * Presentation-frame hit-stop built on ShotTimeline and immutable time curves.
 * Scene source time holds while presentation-time camera/effect controls advance.
 */

import { ScalarCurve, type ScalarCurveKey } from "../../Scene/Animation/AnimationCurve.js";
import { ShotTimeline, type ShotFrame } from "./ShotTimeline.js";

/** Freeze the impact pose for this many additional presentation frames. */
export interface HitStopEvent {
    readonly frame: number;
    readonly holdFrames: number;
}

/** A bounded capture shot; event ranges must be ordered and disjoint. */
export interface HitStopTimelineOptions {
    readonly frameRate: number;
    readonly frameCount: number;
    readonly events: readonly HitStopEvent[];
    readonly seed?: number;
    readonly cutFrames?: readonly number[];
}

/**
 * Frame F holds its source pose through F+holdFrames, then advances normally.
 * This changes the source clock, not a rendered-image cache. Use presentation
 * time for camera/flash/lines and source time for character animation. Stateful
 * solvers must be replayed by the caller; a zero delta skips their advance.
 */
export class HitStopTimeline extends ShotTimeline {
    private readonly mFrameCount: number;

    constructor(options: HitStopTimelineOptions) {
        super({ frameRate: options.frameRate, seed: options.seed, cutFrames: options.cutFrames, sourceTime: buildSourceCurve(options) });
        this.mFrameCount = options.frameCount;
    }

    /** Random-access sampling is bounded to the authored shot extent. */
    override sample(frameIndex: number): ShotFrame {
        if (frameIndex >= this.mFrameCount) throw new Error("HitStopTimeline frame is outside the authored shot");
        return super.sample(frameIndex);
    }
}

/** Build an exact piecewise-linear clock; no accumulated floating timestep. */
function buildSourceCurve(options: HitStopTimelineOptions): ScalarCurve {
    if (
        !Number.isFinite(options.frameRate) ||
        options.frameRate <= 0 ||
        !Number.isSafeInteger(options.frameCount) ||
        options.frameCount <= 0
    ) {
        throw new Error("HitStopTimeline needs a positive frame rate and integer frame count");
    }
    const keys: ScalarCurveKey[] = [{ time: 0, value: 0 }];
    let heldFrames = 0;
    let previousEnd = -1;
    for (const event of options.events) {
        const end = event.frame + event.holdFrames;
        if (
            !Number.isSafeInteger(event.frame) ||
            event.frame < 0 ||
            !Number.isSafeInteger(event.holdFrames) ||
            event.holdFrames <= 0 ||
            !Number.isSafeInteger(end) ||
            event.frame <= previousEnd ||
            end >= options.frameCount
        ) {
            throw new Error("HitStopTimeline events must be disjoint, ordered and contained in the shot");
        }
        const sourceTime = (event.frame - heldFrames) / options.frameRate;
        if (event.frame !== 0) keys.push({ time: event.frame / options.frameRate, value: sourceTime });
        keys.push({ time: end / options.frameRate, value: sourceTime });
        heldFrames += event.holdFrames;
        previousEnd = end;
    }
    const lastFrame = options.frameCount - 1;
    if (lastFrame > previousEnd && lastFrame > 0) {
        keys.push({ time: lastFrame / options.frameRate, value: (lastFrame - heldFrames) / options.frameRate });
    }
    return new ScalarCurve(keys);
}
