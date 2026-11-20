/**
 * EventCamera model: the settings of the EventCamera pass, their validation, and a CPU reference of the per-pixel
 * kernel in EventCamera.cs.slang (same formulas in float64), used by the tests and by anyone who needs to predict events.
 *
 * The pass models a dynamic vision sensor (DVS) in the way the event-camera literature describes it (Lichtsteiner,
 * Posch and Delbruck, "A 128x128 120 dB 15 us latency asynchronous temporal contrast vision sensor", IEEE JSSC 2008;
 * Gallego et al., "Event-based Vision: A Survey", IEEE TPAMI 2022). Per pixel and rendered frame:
 *  1. log intensity  L = ln(logEpsilon + Y), Y = Rec. 709 luminance of the linear input colour, clamped to
 *                    [0, kMaximumLuminance]; logEpsilon keeps black finite and sets the dark-noise floor of the log;
 *  2. thresholds     C_on = contrastOn * m_on, C_off = contrastOff * m_off with the fixed per-pixel mismatch
 *                    m = max(1 + thresholdMismatch * n, kMinimumThresholdFactor), n a standard normal from a Box-Muller
 *                    transform of two H09 seeded uniforms addressed by (seed, pixel) - the ON and OFF thresholds use the
 *                    cosine and sine branch of the same pair, so they are independent. The thresholds do not depend on
 *                    time or frame: a pixel keeps its own sensitivity for the whole shot, as a manufactured sensor does;
 *  3. events         against the pixel's reference level L_ref (the log intensity at its last event), with
 *                    dL = L - L_ref: dL >= C_on emits n = floor(dL / C_on) ON events, dL <= -C_off emits
 *                    n = floor(-dL / C_off) OFF events, and L_ref moves by exactly the emitted n * C towards L (the rest
 *                    of the change stays pending, as in a real pixel that resets its comparator after each event);
 *  4. refractory     a pixel whose last event lies less than refractoryPeriod seconds before the current frame time
 *                    ignores crossings this frame and keeps its L_ref, so the change fires once the period has passed;
 *  5. time stamps    all events of a frame carry the frame time `time` (no sub-frame interpolation). The pass keeps the
 *                    polarity and time of each pixel's most recent event.
 * The first frame after creation or a history reset (camera cut, scene or camera change, resize, logEpsilon change,
 * resetHistory(), time going backwards) only sets L_ref = L and emits no events: a sensor has no prior level to compare
 * with. Time is the explicit `time` property (or setTime()), never the wall clock.
 *
 * Leak events and shot-noise events are deliberately not modelled: image-sensor noise stays in the items stack's
 * SensorNoise, and the threshold mismatch is the only sensor-specific noise here.
 */

import { seededUniform, type PropertyValue } from "@web-falcor/falcor";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** Background of the visualisation output. Values mirror kBackground* in EventCamera.cs.slang. */
export enum EventVisualBackground {
    /** Black background: events show as coloured dots, the usual look of event-stream viewers. */
    Black = 0,
    /** Mid-grey background (0.5), as DVS frame renderers draw it. */
    Grey = 1,
}

/** Settings of the EventCamera pass (the pass properties). */
export interface EventCameraSettings {
    /** Frame time in seconds; frames must not go back in time without a reset (a backwards step resets the history). */
    readonly time: number;
    /** Nominal ON contrast threshold C_on in log-intensity units (ln of a ratio). */
    readonly contrastOn: number;
    /** Nominal OFF contrast threshold C_off in log-intensity units. */
    readonly contrastOff: number;
    /** Standard deviation sigma of the relative per-pixel threshold mismatch; 0 gives every pixel the nominal thresholds. */
    readonly thresholdMismatch: number;
    /** Seconds after an event during which the pixel ignores threshold crossings; 0 disables the refractory period. */
    readonly refractoryPeriod: number;
    /** Offset eps in L = ln(eps + Y); larger values compress the dark tones and suppress events in shadows. */
    readonly logEpsilon: number;
    /** Seed of the per-pixel threshold mismatch (uint32). */
    readonly seed: number;
    readonly visualBackground: EventVisualBackground;
}

/**
 * Defaults: thresholds of 0.2 (about a 22% brightness change) and a 3% threshold mismatch are the defaults of the v2e
 * DVS simulator (Hu, Liu and Delbruck, "v2e: From Video Frames to Realistic DVS Events", CVPR Workshops 2021) and lie in
 * the 0.1 - 0.5 range reported for DAVIS sensors. The refractory period is off by default because at video frame
 * rates the real sensor's ~1 ms period is shorter than a frame. logEpsilon = 1e-3 keeps black finite while leaving
 * every tone above 1% luminance close to a pure log response.
 */
export const kDefaultEventCamera: EventCameraSettings = Object.freeze({
    time: 0,
    contrastOn: 0.2,
    contrastOff: 0.2,
    thresholdMismatch: 0.03,
    refractoryPeriod: 0,
    logEpsilon: 1e-3,
    seed: 0,
    visualBackground: EventVisualBackground.Black,
});

// ---- property ranges ----

// One day: the shader receives float32 seconds, whose spacing is about 8 ms at 86400 s, already too coarse for
// sub-frame refractory periods. Longer shots should restart their time at a cut.
const kMaximumTime = 86400;
// 0.01 is a 1% change, below the ~5% floor of real sensors; 5 is a 150x change, effectively a disabled polarity.
const kMinimumContrast = 0.01;
const kMaximumContrast = 5;
// A 50% relative mismatch already makes the threshold distribution span an order of magnitude.
const kMaximumThresholdMismatch = 0.5;
// Ten seconds: anything longer is a frozen pixel rather than a refractory period.
const kMaximumRefractoryPeriod = 10;
// eps must stay positive so ln(eps + 0) is finite; 1 turns the log response almost linear on [0, 1] inputs.
const kMinimumLogEpsilon = 1e-6;
const kMaximumLogEpsilon = 1;
const kMaximumSeed = 0xffffffff;

// ---- shared model constants (mirrored in EventCamera.cs.slang) ----

/** Rec. 709 luminance weights on linear RGB, as GradientMap and CharcoalErasure. */
export const kEventLuminanceWeights: readonly [number, number, number] = [0.2126, 0.7152, 0.0722];
/** Largest luminance before the log: the largest half-float value, so HDR inputs stay finite. */
export const kMaximumLuminance = 65504;
/**
 * Smallest per-pixel threshold factor m. A normal sample can exceed 5 sigma; without the floor a large mismatch would
 * give a zero or negative threshold, i.e. a pixel that fires on any change.
 */
export const kMinimumThresholdFactor = 0.1;
/** lastEventTime of a pixel without an event since the last reset (time is never negative). */
export const kNoEventTime = -1;
// H09 streams of the two uniforms of the Box-Muller pair; mirrors kMismatch*Stream in EventCamera.cs.slang.
const kMismatchRadiusStream = 0;
const kMismatchAngleStream = 1;
// The mismatch is addressed by x + y * 65536, which stays unique for frames up to 65536 pixels wide.
const kMismatchRowStride = 65536;

/** Reads every EventCamera property present in `reader`; the caller assigns the result only if all are valid. */
export function readEventCameraSettings(reader: PropertyReader, current: EventCameraSettings): EventCameraSettings {
    return {
        time: reader.number("time", current.time, 0, kMaximumTime),
        contrastOn: reader.number("contrastOn", current.contrastOn, kMinimumContrast, kMaximumContrast),
        contrastOff: reader.number("contrastOff", current.contrastOff, kMinimumContrast, kMaximumContrast),
        thresholdMismatch: reader.number("thresholdMismatch", current.thresholdMismatch, 0, kMaximumThresholdMismatch),
        refractoryPeriod: reader.number("refractoryPeriod", current.refractoryPeriod, 0, kMaximumRefractoryPeriod),
        logEpsilon: reader.number("logEpsilon", current.logEpsilon, kMinimumLogEpsilon, kMaximumLogEpsilon),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        visualBackground: reader.enumeration("visualBackground", current.visualBackground, EventVisualBackground),
    };
}

/** The settings as pass properties (enums by name); reading them back is a no-op. */
export function eventCameraProperties(settings: EventCameraSettings): Record<string, PropertyValue> {
    return {
        time: settings.time,
        contrastOn: settings.contrastOn,
        contrastOff: settings.contrastOff,
        thresholdMismatch: settings.thresholdMismatch,
        refractoryPeriod: settings.refractoryPeriod,
        logEpsilon: settings.logEpsilon,
        seed: settings.seed,
        visualBackground: EventVisualBackground[settings.visualBackground]!,
    };
}

/** L = ln(logEpsilon + Y) of a linear colour, Y its Rec. 709 luminance clamped to [0, kMaximumLuminance]. */
export function eventLogIntensity(red: number, green: number, blue: number, logEpsilon: number): number {
    const luminance = kEventLuminanceWeights[0] * red + kEventLuminanceWeights[1] * green + kEventLuminanceWeights[2] * blue;
    // The negated comparison also maps NaN to black.
    const clamped = !(luminance > 0) ? 0 : Math.min(luminance, kMaximumLuminance);
    return Math.log(logEpsilon + clamped);
}

/** Per-pixel ON and OFF contrast thresholds (log units) after mismatch. */
export interface EventThresholds {
    readonly on: number;
    readonly off: number;
}

/**
 * The standard-normal pair (n_on, n_off) of pixel (x, y): Box-Muller on two H09 uniforms. 1 - u keeps the logarithm's
 * argument in (0, 1], so |n| stays below about 5.8.
 */
export function thresholdMismatchNormals(seed: number, x: number, y: number): readonly [number, number] {
    const index = (x + y * kMismatchRowStride) >>> 0;
    const radius = Math.sqrt(-2 * Math.log(1 - seededUniform(seed, index, kMismatchRadiusStream)));
    const angle = 2 * Math.PI * seededUniform(seed, index, kMismatchAngleStream);
    return [radius * Math.cos(angle), radius * Math.sin(angle)];
}

/** The thresholds of pixel (x, y) under `settings` (time-independent). */
export function eventThresholds(settings: EventCameraSettings, x: number, y: number): EventThresholds {
    if (settings.thresholdMismatch === 0) return { on: settings.contrastOn, off: settings.contrastOff };
    const [normalOn, normalOff] = thresholdMismatchNormals(settings.seed, x, y);
    const factor = (normal: number): number => Math.max(1 + settings.thresholdMismatch * normal, kMinimumThresholdFactor);
    return { on: settings.contrastOn * factor(normalOn), off: settings.contrastOff * factor(normalOff) };
}

/** What a pixel remembers between frames (the pass's history-ring attachments). */
export interface EventPixelState {
    /** L_ref: the log intensity at the pixel's last event (or at initialisation). */
    readonly reference: number;
    /** +1 or -1: polarity of the most recent event; 0 when there was none since the last reset. */
    readonly polarity: number;
    /** Frame time of the most recent event, kNoEventTime when there was none. */
    readonly lastEventTime: number;
}

/** One pixel's events of one frame and its state afterwards. */
export interface EventPixelStep {
    readonly onCount: number;
    readonly offCount: number;
    readonly state: EventPixelState;
}

/**
 * One frame of one pixel (the CPU reference of EventCamera.cs.slang). `previous` is null on the first frame after a
 * reset, which initialises L_ref and emits no events.
 */
export function stepEventPixel(
    previous: EventPixelState | null,
    logIntensity: number,
    time: number,
    thresholds: EventThresholds,
    refractoryPeriod: number,
): EventPixelStep {
    if (previous === null) {
        return { onCount: 0, offCount: 0, state: { reference: logIntensity, polarity: 0, lastEventTime: kNoEventTime } };
    }
    const inRefractoryPeriod = previous.polarity !== 0 && time - previous.lastEventTime < refractoryPeriod;
    if (inRefractoryPeriod) return { onCount: 0, offCount: 0, state: previous };
    const change = logIntensity - previous.reference;
    if (change >= thresholds.on) {
        const count = Math.max(Math.floor(change / thresholds.on), 1);
        const state = { reference: previous.reference + count * thresholds.on, polarity: 1, lastEventTime: time };
        return { onCount: count, offCount: 0, state };
    }
    if (change <= -thresholds.off) {
        const count = Math.max(Math.floor(-change / thresholds.off), 1);
        const state = { reference: previous.reference - count * thresholds.off, polarity: -1, lastEventTime: time };
        return { onCount: 0, offCount: count, state };
    }
    return { onCount: 0, offCount: 0, state: previous };
}
