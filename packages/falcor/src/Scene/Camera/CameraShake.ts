/**
 * Event-driven camera shake: six-degree-of-freedom pose offsets (camera-local translation and yaw/pitch/roll) from an
 * explicit table of impacts, sampled at random access on the presentation clock. The shake is layered on top of a base
 * pose (a static camera, a CameraAnimation sample or a DollyZoom) instead of being accumulated into the camera, so the
 * staged camera keeps moving while it shakes. The source-clock half of catalogue entry T07 is HitStopTimeline.
 */

import { CameraAnimation, type CameraAnimationSample } from "./CameraAnimation.js";
import { Camera } from "./Camera.js";
import { seededHash, seededValueNoise1D } from "../../Utils/Sampling/SeededNoise.js";
import { add3, cross, length3, mul3, sub3, type float3 } from "../../Utils/Math/Vector.js";

// Rotation defaults and limits are stated in degrees, the unit camera operators use.
const kRadiansPerDegree = Math.PI / 180;
// Envelope fraction at which an event ends. The envelope is shifted down by this fraction so that it reaches exactly
// zero, continuously, at decaySeconds * ln(1 / kEnvelopeCutoff) (about 4.6 time constants). The clipped tail is at most
// 1 % of the maxima, i.e. 0.3 mm and 0.015 degrees at the defaults.
const kEnvelopeCutoff = 0.01;
// Impact shakes in the Vlambeer "Art of Screenshake" demo settle within a few hundred milliseconds; a 0.1 s time
// constant ends the event after about 0.46 s.
const kDefaultDecaySeconds = 0.1;
// A new noise lattice value every 1/15 s (every other frame at 30 fps) reads as a hard but continuous shake instead of
// uncorrelated per-frame jitter.
const kDefaultFrequencyHz = 15;
// Event ages scaled by frequency must stay inside SeededNoise's +/-2^20 coordinate range. These bounds give at most
// 60 s * ln(100) * 240 Hz, about 66 000. Faster noise only aliases into white jitter at any presentation rate we target.
const kMaxDecaySeconds = 60;
const kMaxFrequencyHz = 240;
// Beyond 30 degrees per axis the motion is a camera move, not a shake; the bound also keeps yaw + pitch below 90 degrees.
const kMaxRotationRadians = 30 * kRadiansPerDegree;
// A 25 % focal-length increase is already a pronounced punch-in; larger values change the framing, not the impact.
const kMaxFocalLengthKick = 0.25;
// Same singular look-at threshold as CameraAnimation: the sine of about one microradian between view and up.
const kMinimumAxisSeparation = 1e-6;
// SeededNoise stream used to derive one seed per event from the shake seed. The axis noise of an event then uses the
// derived seed, so its streams 0-5 never collide with this derivation.
const kEventSeedStream = 0;
// Shake seeds are passed to SeededNoise, which takes unsigned 32-bit integers.
const kUint32Max = 0xffffffff;

/** One value per camera-local degree of freedom: world units (metres in the project's scenes) and radians. */
export interface CameraShakeAxes {
    /** Translation along the camera's right axis. */
    readonly right: number;
    /** Translation along the camera's up axis. */
    readonly up: number;
    /** Translation along the view direction. */
    readonly forward: number;
    /** Rotation about the camera's up axis; positive turns the view to the left (right-hand rule). */
    readonly yaw: number;
    /** Rotation about the camera's right axis; positive tilts the view up. */
    readonly pitch: number;
    /** Rotation about the view direction; positive rolls the camera clockwise as seen from behind it. */
    readonly roll: number;
}

/**
 * Default per-axis offsets at full strength, for a human-scale scene in metres seen through a 35 mm-equivalent lens of
 * 40-60 degrees vertical field of view: a full-strength hit moves the frame by a few percent of its height.
 */
export const kDefaultCameraShakeMaxima: CameraShakeAxes = Object.freeze({
    right: 0.03,
    up: 0.03,
    forward: 0.01,
    yaw: 1 * kRadiansPerDegree,
    pitch: 1 * kRadiansPerDegree,
    roll: 1.5 * kRadiansPerDegree,
});

/** One impact in the event table. */
export interface CameraShakeEvent {
    /** Onset on the presentation clock, in seconds. The shake starts at full strength (a kick, not a fade-in). */
    readonly time: number;
    /** Fraction of the configured maxima reached at onset, in (0, 1]. */
    readonly strength: number;
    /** Time constant (1/e time) of the exponential envelope in seconds, in (0, 60]. Default 0.1. */
    readonly decaySeconds?: number;
    /** Noise lattice frequency in Hz, in (0, 240]. Default 15. */
    readonly frequency?: number;
    /** Per-axis multipliers in [0, 1]; omitted axes use 1. Zero disables an axis for this event. */
    readonly axisWeights?: Partial<CameraShakeAxes>;
}

/** Immutable configuration of a CameraShake. */
export interface CameraShakeOptions {
    /** Impacts in any order. An event's index in this list selects its noise, so append events to keep earlier motion. */
    readonly events: readonly CameraShakeEvent[];
    /** Unsigned 32-bit seed, typically the shot seed (ShotFrame.seed). Default 0. */
    readonly seed?: number;
    /** Offsets at full strength, each finite and nonnegative; rotations at most 30 degrees. Omitted axes use the defaults. */
    readonly maxima?: Partial<CameraShakeAxes>;
    /** Relative focal-length increase (punch-in) at full intensity, in [0, 0.25]. Default 0, which leaves the lens alone. */
    readonly focalLengthKick?: number;
}

/** Combined shake at one presentation time. */
export interface CameraShakeSample {
    /** Six-axis offset, clamped per axis to the configured maxima. */
    readonly offset: CameraShakeAxes;
    /** Factor applied to the base focal length; exactly 1 without a kick or outside events. */
    readonly focalLengthScale: number;
    /** Sum of the active event envelopes, clamped to 1; exactly 0 when no event is active. */
    readonly intensity: number;
}

/** The unshaken pose a shake is layered on. CameraAnimationSample satisfies it. Vectors are never retained. */
export interface CameraShakePose {
    readonly position: float3;
    readonly target: float3;
    readonly up: float3;
    /** Focal length in millimetres. */
    readonly focalLength: number;
}

/**
 * Noise stream of each axis. The values are persistent stream IDs: reordering them would change every authored shake,
 * so new axes must be appended.
 */
enum ShakeAxisStream {
    Right = 0,
    Up = 1,
    Forward = 2,
    Yaw = 3,
    Pitch = 4,
    Roll = 5,
}

const kAxisStreams: Readonly<Record<keyof CameraShakeAxes, ShakeAxisStream>> = Object.freeze({
    right: ShakeAxisStream.Right,
    up: ShakeAxisStream.Up,
    forward: ShakeAxisStream.Forward,
    yaw: ShakeAxisStream.Yaw,
    pitch: ShakeAxisStream.Pitch,
    roll: ShakeAxisStream.Roll,
});
const kAxisNames = Object.freeze(Object.keys(kAxisStreams) as (keyof CameraShakeAxes)[]);
const kRotationAxisNames: readonly (keyof CameraShakeAxes)[] = Object.freeze(["yaw", "pitch", "roll"]);

/** An event with defaults filled in and its derived constants. */
interface ResolvedShakeEvent {
    readonly time: number;
    /** First time at which the envelope is zero again. */
    readonly endTime: number;
    readonly strength: number;
    readonly decaySeconds: number;
    readonly frequency: number;
    readonly weights: CameraShakeAxes;
    readonly seed: number;
}

/** Orthonormal camera basis of a base pose, plus the distance to its target. */
interface CameraBasis {
    readonly right: float3;
    readonly up: float3;
    readonly forward: float3;
    readonly targetDistance: number;
}

const kZeroAxes: CameraShakeAxes = Object.freeze({ right: 0, up: 0, forward: 0, yaw: 0, pitch: 0, roll: 0 });
const kUnitAxes: CameraShakeAxes = Object.freeze({ right: 1, up: 1, forward: 1, yaw: 1, pitch: 1, roll: 1 });

/**
 * Deterministic camera shake from an explicit event table.
 *
 * Each event drives every axis with its own smooth seeded value noise (`seededValueNoise1D` of the event age times the
 * event frequency), scaled by an exponentially decaying envelope, the event's axis weight and the axis maximum.
 * Overlapping events superpose: their contributions are summed in list order and each axis is then clamped to its
 * maximum, so an isolated event of strength at most 1 is never clipped and a pile-up saturates at the maxima.
 *
 * Sampling is a pure function of the presentation time: no wall clock, no accumulated state. Use presentation time (not
 * the scene's source time) so the shake keeps moving while a HitStopTimeline holds the source clock.
 */
export class CameraShake {
    private readonly mEvents: readonly ResolvedShakeEvent[];
    private readonly mMaxima: CameraShakeAxes;
    private readonly mFocalLengthKick: number;

    constructor(options: CameraShakeOptions) {
        const seed = options.seed ?? 0;
        if (!Number.isInteger(seed) || seed < 0 || seed > kUint32Max) {
            throw new Error("CameraShake seed must be an unsigned 32-bit integer");
        }
        this.mMaxima = resolveMaxima(options.maxima);
        const focalLengthKick = options.focalLengthKick ?? 0;
        if (!Number.isFinite(focalLengthKick) || focalLengthKick < 0 || focalLengthKick > kMaxFocalLengthKick) {
            throw new Error(`CameraShake focalLengthKick must be within [0, ${kMaxFocalLengthKick}]`);
        }
        this.mFocalLengthKick = focalLengthKick;
        this.mEvents = Object.freeze(options.events.map((event, index) => resolveEvent(event, index, seed)));
    }

    /** First presentation time from which the shake is exactly zero for good; -Infinity without events. */
    getEndTime(): number {
        return this.mEvents.reduce((end, event) => Math.max(end, event.endTime), -Infinity);
    }

    /**
     * Unclamped contribution of one event, exactly zero outside [event.time, end of its envelope). Exposed so tools can
     * plot single events; sample() is the clamped sum of these over all events.
     */
    sampleEvent(eventIndex: number, time: number): CameraShakeAxes {
        validateTime(time);
        const event = this.mEvents[eventIndex];
        if (!Number.isInteger(eventIndex) || event === undefined) {
            throw new Error(`CameraShake event index must be an integer in [0, ${this.mEvents.length})`);
        }
        return eventOffset(event, envelope(event, time), time, this.mMaxima);
    }

    /** Combined offset at a presentation time in seconds. Any query order returns the same values. */
    sample(time: number): CameraShakeSample {
        validateTime(time);
        const sums: Record<keyof CameraShakeAxes, number> = { ...kZeroAxes };
        let envelopeSum = 0;
        for (const event of this.mEvents) {
            const eventEnvelope = envelope(event, time);
            // Skipping inactive events keeps the result exactly zero and keeps noise coordinates within range.
            if (eventEnvelope === 0) continue;
            envelopeSum += eventEnvelope;
            const contribution = eventOffset(event, eventEnvelope, time, this.mMaxima);
            for (const axis of kAxisNames) sums[axis] += contribution[axis];
        }
        if (envelopeSum === 0) return Object.freeze({ offset: kZeroAxes, focalLengthScale: 1, intensity: 0 });

        const offset: Record<keyof CameraShakeAxes, number> = { ...kZeroAxes };
        for (const axis of kAxisNames) {
            const maximum = this.mMaxima[axis];
            offset[axis] = Math.min(Math.max(sums[axis], -maximum), maximum);
        }
        const intensity = Math.min(envelopeSum, 1);
        return Object.freeze({
            offset: Object.freeze(offset),
            focalLengthScale: 1 + this.mFocalLengthKick * intensity,
            intensity,
        });
    }

    /**
     * Base pose plus the shake at `time`, without changing anything. Translation follows the base camera's axes; the
     * rotation is applied about the camera position (yaw, then pitch, then roll, like a pan/tilt head) and the target
     * keeps its distance, so the focus distance stays valid. Outside events the base pose is returned unchanged.
     */
    shakePose(base: CameraShakePose, time: number): CameraShakePose {
        // Validate before the zero shortcut so an invalid base fails at every time, not only during events.
        const basis = cameraBasis(base);
        const shake = this.sample(time);
        if (shake.intensity === 0) {
            return { position: base.position.clone(), target: base.target.clone(), up: base.up.clone(), focalLength: base.focalLength };
        }

        const offset = shake.offset;
        const translation = add3(add3(mul3(basis.right, offset.right), mul3(basis.up, offset.up)), mul3(basis.forward, offset.forward));
        const position = add3(base.position, translation);
        // Each step rotates two axes within the plane perpendicular to the third, so the basis stays orthonormal.
        const [yawedRight, yawedForward] = rotateInPlane(basis.right, basis.forward, offset.yaw);
        const [pitchedForward, pitchedUp] = rotateInPlane(yawedForward, basis.up, offset.pitch);
        const [rolledUp] = rotateInPlane(pitchedUp, yawedRight, offset.roll);
        return {
            position,
            target: add3(position, mul3(pitchedForward, basis.targetDistance)),
            up: rolledUp,
            focalLength: base.focalLength * shake.focalLengthScale,
        };
    }

    /**
     * Set the camera to `base` shaken at `time`. The base is explicit on purpose: the camera holds the previous frame's
     * shaken pose, so reading the base back from it would accumulate the shake. Repeated calls at the same time leave
     * the same pose. Only position, target, up and focal length are written; validation happens before any change.
     */
    apply(camera: Camera, time: number, base: CameraShakePose): void {
        const pose = this.shakePose(base, time);
        camera.setPosition(pose.position);
        camera.setTarget(pose.target);
        camera.setUpVector(pose.up);
        camera.setFocalLength(pose.focalLength);
    }
}

/** Configuration of a ShakenCameraAnimation. */
export interface ShakenCameraAnimationOptions {
    readonly shake: CameraShake;
    /**
     * Camera whose pose and lens are copied once, at construction. Channels the base animation does not author come from
     * this snapshot, never from the live camera, which holds the previous frame's shaken pose.
     */
    readonly baseline: Camera;
    /** Authored base motion, e.g. a CameraAnimation or DollyZoom. Omit it to shake a static camera. */
    readonly base?: CameraAnimation;
}

/**
 * A CameraAnimation (or the baseline camera) with a CameraShake on top, usable with bindCameraAnimation or with
 * apply(camera, presentationTime) in a capture loop. It extends CameraAnimation only so that existing camera ownership
 * code accepts it; it authors no tracks of its own.
 */
export class ShakenCameraAnimation extends CameraAnimation {
    private readonly mShake: CameraShake;
    private readonly mBase: CameraAnimation;
    private readonly mBaseline: Camera;

    constructor(options: ShakenCameraAnimationOptions) {
        super({});
        this.mShake = options.shake;
        this.mBase = options.base ?? new CameraAnimation({});
        this.mBaseline = snapshotCamera(options.baseline);
    }

    /**
     * Base animation sampled against the baseline snapshot, then shaken. The live camera argument is deliberately
     * ignored so that a repeated or reordered sample never sees an earlier shake.
     */
    override sample(_camera: Camera, time: number): CameraAnimationSample {
        const base = this.mBase.sample(this.mBaseline, time);
        const shaken = this.mShake.shakePose(base, time);
        return { ...base, position: shaken.position, target: shaken.target, up: shaken.up, focalLength: shaken.focalLength };
    }
}

/** Fill omitted maxima with the defaults and reject values that would break the pose or the bound. */
function resolveMaxima(maxima: Partial<CameraShakeAxes> | undefined): CameraShakeAxes {
    const resolved = resolveAxes(maxima, kDefaultCameraShakeMaxima);
    for (const axis of kAxisNames) {
        const value = resolved[axis];
        if (!Number.isFinite(value) || value < 0) throw new Error(`CameraShake maximum ${axis} must be finite and nonnegative`);
    }
    for (const axis of kRotationAxisNames) {
        if (resolved[axis] > kMaxRotationRadians) throw new Error(`CameraShake maximum ${axis} must not exceed 30 degrees`);
    }
    return resolved;
}

/** Validate one authored event once and precompute its end time and noise seed. */
function resolveEvent(event: CameraShakeEvent, index: number, seed: number): ResolvedShakeEvent {
    const label = `CameraShake event ${index}`;
    if (!Number.isFinite(event.time)) throw new Error(`${label} time must be finite`);
    if (!Number.isFinite(event.strength) || event.strength <= 0 || event.strength > 1) {
        throw new Error(`${label} strength must be within (0, 1]`);
    }
    const decaySeconds = event.decaySeconds ?? kDefaultDecaySeconds;
    if (!Number.isFinite(decaySeconds) || decaySeconds <= 0 || decaySeconds > kMaxDecaySeconds) {
        throw new Error(`${label} decaySeconds must be within (0, ${kMaxDecaySeconds}]`);
    }
    const frequency = event.frequency ?? kDefaultFrequencyHz;
    if (!Number.isFinite(frequency) || frequency <= 0 || frequency > kMaxFrequencyHz) {
        throw new Error(`${label} frequency must be within (0, ${kMaxFrequencyHz}] Hz`);
    }
    const weights = resolveAxes(event.axisWeights, kUnitAxes);
    for (const axis of kAxisNames) {
        const weight = weights[axis];
        if (!Number.isFinite(weight) || weight < 0 || weight > 1) throw new Error(`${label} axis weight ${axis} must be within [0, 1]`);
    }
    const endTime = event.time + decaySeconds * Math.log(1 / kEnvelopeCutoff);
    if (!Number.isFinite(endTime)) throw new Error(`${label} must end at a finite time`);
    return Object.freeze({
        time: event.time,
        endTime,
        strength: event.strength,
        decaySeconds,
        frequency,
        weights,
        seed: seededHash(seed, index, kEventSeedStream),
    });
}

/** Per-axis values with fallbacks; an axis given as undefined counts as omitted. */
function resolveAxes(values: Partial<CameraShakeAxes> | undefined, fallback: CameraShakeAxes): CameraShakeAxes {
    const resolved: Record<keyof CameraShakeAxes, number> = { ...fallback };
    for (const axis of kAxisNames) resolved[axis] = values?.[axis] ?? fallback[axis];
    return Object.freeze(resolved);
}

/** Strength times a shifted exponential: full strength at onset, decreasing, exactly zero from endTime on. */
function envelope(event: ResolvedShakeEvent, time: number): number {
    if (time < event.time || time >= event.endTime) return 0;
    const decay = Math.exp(-(time - event.time) / event.decaySeconds);
    return event.strength * Math.max(0, (decay - kEnvelopeCutoff) / (1 - kEnvelopeCutoff));
}

/** One event's unclamped offset: envelope x weight x maximum x signed noise in [-1, 1) per axis. */
function eventOffset(event: ResolvedShakeEvent, eventEnvelope: number, time: number, maxima: CameraShakeAxes): CameraShakeAxes {
    if (eventEnvelope === 0) return kZeroAxes;
    // Noise runs on the event's age, so moving an event in time moves its motion unchanged and coordinates stay small.
    const noisePosition = (time - event.time) * event.frequency;
    const offset: Record<keyof CameraShakeAxes, number> = { ...kZeroAxes };
    for (const axis of kAxisNames) {
        const scale = eventEnvelope * event.weights[axis] * maxima[axis];
        // Disabled axes stay exactly +0 instead of a signed zero from the noise.
        if (scale === 0) continue;
        const signedNoise = 2 * seededValueNoise1D(noisePosition, event.seed, kAxisStreams[axis]) - 1;
        offset[axis] = scale * signedNoise;
    }
    return Object.freeze(offset);
}

/** Rotate axis `a` toward axis `b` by `angle` radians within their plane; returns the rotated pair. */
function rotateInPlane(a: float3, b: float3, angle: number): [float3, float3] {
    if (angle === 0) return [a, b];
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    return [add3(mul3(a, cosine), mul3(b, sine)), sub3(mul3(b, cosine), mul3(a, sine))];
}

/** Right/up/forward basis of a look-at pose; rejects poses CameraAnimation would also reject. */
function cameraBasis(base: CameraShakePose): CameraBasis {
    for (const vector of [base.position, base.target, base.up]) {
        if (![vector.x, vector.y, vector.z].every(Number.isFinite)) {
            throw new Error("CameraShake base position, target and up must be finite");
        }
    }
    if (!Number.isFinite(base.focalLength) || base.focalLength <= 0) {
        throw new Error("CameraShake base focalLength must be finite and positive");
    }
    const view = sub3(base.target, base.position);
    const targetDistance = length3(view);
    const upLength = length3(base.up);
    if (!Number.isFinite(targetDistance) || !Number.isFinite(upLength) || targetDistance === 0 || upLength === 0) {
        throw new Error("CameraShake base pose requires nonzero finite view and up directions");
    }
    const forward = mul3(view, 1 / targetDistance);
    const side = cross(forward, mul3(base.up, 1 / upLength));
    const sideLength = length3(side);
    if (sideLength < kMinimumAxisSeparation) throw new Error("CameraShake base view and up must not be parallel");
    const right = mul3(side, 1 / sideLength);
    return { right, up: cross(right, forward), forward, targetDistance };
}

/** Copy every value CameraAnimation reads for omitted channels into a private camera. */
function snapshotCamera(source: Camera): Camera {
    const snapshot = new Camera(`${source.name} (shake baseline)`);
    snapshot.setPosition(source.getPosition());
    snapshot.setTarget(source.getTarget());
    snapshot.setUpVector(source.getUpVector());
    snapshot.setFrameHeight(source.getFrameHeight());
    snapshot.setFocalLength(source.getFocalLength());
    snapshot.setFocalDistance(source.getFocalDistance());
    snapshot.setApertureRadius(source.getApertureRadius());
    return snapshot;
}

/** Times are presentation seconds; NaN or infinity would silently disable every event. */
function validateTime(time: number): void {
    if (!Number.isFinite(time)) throw new Error("CameraShake time must be finite");
}
