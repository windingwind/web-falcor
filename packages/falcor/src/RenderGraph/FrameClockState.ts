/**
 * Per-execution clock provenance for explicit graph clock nodes (`FrameClock`, `HitStopClock`,
 * `MultiClockShutter`; A418 / D146).
 *
 * Clock state is stored inside `renderData.executionDictionary` (fresh per `RenderGraph.execute()`)
 * keyed by the `clock` output Texture object, so:
 *  - downstream nodes validate provenance strictly per execution (no stale cross-frame state);
 *  - graphs without a wired `clock` input fall back to their own `time` / `frameIndex` properties
 *    for frozen v1 replay parity.
 */
import type { Texture } from "../Core/API/Texture.js";
import type { RenderData } from "./RenderPass.js";

/** Key in `renderData.executionDictionary` holding the per-execution Texture -> FrameClockState map. */
export const kFrameClockExecutionKey = "__falcor_frame_clock__";

/** Read-only clock state published by a `FrameClock`, `HitStopClock`, or `MultiClockShutter` node. */
export interface FrameClockState {
    /** Presentation time in seconds (advances continuously even during hit-stop holds). */
    readonly presentationTime: number;
    /** Scene/source time in seconds (remapped by hit-stop or speed ramps). */
    readonly sourceTime: number;
    /** Previous frame's source time in seconds (equals `sourceTime` on cuts / `resetMotion`). */
    readonly previousSourceTime: number;
    /** Previous frame's presentation time in seconds (equals `presentationTime` on cuts / `resetMotion`). */
    readonly previousPresentationTime: number;
    /** Presentation frame index (uint32 >= 0). */
    readonly frameIndex: number;
    /** Presentation frame rate in frames per second (> 0). */
    readonly frameRate: number;
    /** True on shot cuts or when motion/history should be reset. */
    readonly resetMotion: boolean;
    /** Optional open shutter metadata when produced or annotated by `MultiClockShutter`. */
    readonly shutterAngleDegrees?: number;
    readonly shutterOpenTime?: number;
    readonly shutterCloseTime?: number;
    /** Optional source-time shutter endpoints mapped by `MultiClockShutter` (rate-aware, including zero/reverse). */
    readonly shutterOpenSourceTime?: number;
    readonly shutterCloseSourceTime?: number;
    /**
     * Optional presentation-to-source sampler across the open shutter `u in [0, 1]`
     * (`u = 0` at `shutterOpenTime`, `u = 1` at `shutterCloseTime`), preserving non-affine
     * piecewise `sourceTimeKeys` (speed ramps, turnarounds) for multi-step motion blur.
     */
    readonly sampleShutterSourceTime?: (u: number) => number;
    readonly shutterSubSampleIndex?: number;
    readonly shutterSubSampleCount?: number;
    readonly shutterWeight?: number;
    /** Name of the node that published this clock state in the current execution. */
    readonly producerPass: string;
}

/** Publishes `state` for `texture` in the current execution's `renderData.executionDictionary`. */
export function writeFrameClockState(renderData: RenderData, texture: Texture, state: FrameClockState): void {
    let table = renderData.executionDictionary.get(kFrameClockExecutionKey) as WeakMap<Texture, FrameClockState> | undefined;
    if (!table) {
        table = new WeakMap<Texture, FrameClockState>();
        renderData.executionDictionary.set(kFrameClockExecutionKey, table);
    }
    table.set(texture, Object.freeze({ ...state }));
}

/**
 * Reads and validates the `FrameClockState` attached to `inputName` (default `"clock"`).
 * - Returns `undefined` when `inputName` is not wired (`renderData.getTexture(inputName)` is null/undefined).
 * - Throws if `inputName` IS wired to a texture that has no valid clock provenance in the current execution
 *   (rejecting forged or stale textures).
 */
export function readFrameClockState(renderData: RenderData, inputName = "clock", consumerPass = "RenderPass"): FrameClockState | undefined {
    const tex = renderData.getTexture(inputName);
    if (!tex) return undefined;
    const table = renderData.executionDictionary.get(kFrameClockExecutionKey) as WeakMap<Texture, FrameClockState> | undefined;
    const state = table?.get(tex);
    if (!state) {
        throw new Error(
            `${consumerPass}: input '${inputName}' is connected to a texture with no FrameClock provenance in this execution; connect FrameClock.clock, HitStopClock.clock, or MultiClockShutter.clock.`,
        );
    }
    return state;
}
