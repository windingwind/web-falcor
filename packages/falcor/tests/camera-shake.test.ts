/** Event camera shake: exact zeros outside events, bounded decaying motion, pure random access and drift-free poses. */
import { describe, expect, it } from "vitest";
import { Camera } from "../src/Scene/Camera/Camera.js";
import { CameraAnimation } from "../src/Scene/Camera/CameraAnimation.js";
import {
    CameraShake,
    ShakenCameraAnimation,
    kDefaultCameraShakeMaxima,
    type CameraShakeAxes,
    type CameraShakePose,
} from "../src/Scene/Camera/CameraShake.js";
import { ScalarCurve, Vector3Curve } from "../src/Scene/Animation/AnimationCurve.js";
import { ShotTimeline } from "../src/Utils/Timing/ShotTimeline.js";
import { cross, dot3, float3, length3, sub3 } from "../src/Utils/Math/Vector.js";

const kAxes: readonly (keyof CameraShakeAxes)[] = ["right", "up", "forward", "yaw", "pitch", "roll"];
// Two overlapping hits at 30 fps: a heavy one at frame 15 and a lighter, faster one at frame 21.
const kHeavyHit = { time: 0.5, strength: 1, decaySeconds: 0.12, frequency: 12 };
const kLightHit = { time: 0.7, strength: 0.6, decaySeconds: 0.08, frequency: 20 };
const kBasePose: CameraShakePose = {
    position: new float3(0, 1.5, 4),
    target: new float3(0, 1, 0),
    up: new float3(0, 1, 0),
    focalLength: 35,
};

/** Times from start to end (exclusive) in uniform steps. */
function timesBetween(start: number, end: number, step: number): number[] {
    const times: number[] = [];
    for (let index = 0; start + index * step < end; index++) times.push(start + index * step);
    return times;
}

/** Pose values as plain numbers, for bitwise comparisons with toEqual. */
function poseNumbers(camera: Camera): number[] {
    return [...camera.getPosition().toArray(), ...camera.getTarget().toArray(), ...camera.getUpVector().toArray(), camera.getFocalLength()];
}

function unit(vector: float3): float3 {
    const length = length3(vector);
    return new float3(vector.x / length, vector.y / length, vector.z / length);
}

describe("CameraShake", () => {
    it("is exactly zero before the first event and from the end of the envelope on", () => {
        const shake = new CameraShake({ events: [kHeavyHit, kLightHit], seed: 17 });
        // ln(100) time constants after the last onset, the 1 % cutoff of the light hit.
        expect(shake.getEndTime()).toBeCloseTo(0.7 + 0.08 * Math.log(100), 12);
        for (const time of [-3, 0, 0.4999, shake.getEndTime(), shake.getEndTime() + 0.001, 60]) {
            const sample = shake.sample(time);
            expect(sample.intensity).toBe(0);
            expect(sample.focalLengthScale).toBe(1);
            for (const axis of kAxes) expect(Object.is(sample.offset[axis], 0)).toBe(true);
            const pose = shake.shakePose(kBasePose, time);
            expect(pose).toEqual(kBasePose);
            expect(pose.position).not.toBe(kBasePose.position);
        }
        expect(shake.sample(0.5).intensity).toBe(1);
        expect(new CameraShake({ events: [] }).getEndTime()).toBe(-Infinity);
    });

    it("starts at full strength and decays monotonically within the envelope times the maxima", () => {
        const shake = new CameraShake({ events: [{ ...kHeavyHit, strength: 0.8 }], seed: 3 });
        let previousIntensity = Infinity;
        let largestRoll = 0;
        for (const time of timesBetween(0.5, shake.getEndTime() + 0.05, 0.002)) {
            const sample = shake.sample(time);
            if (time === 0.5) expect(sample.intensity).toBe(0.8);
            expect(sample.intensity).toBeLessThanOrEqual(previousIntensity);
            for (const axis of kAxes) {
                expect(Math.abs(sample.offset[axis])).toBeLessThanOrEqual(sample.intensity * kDefaultCameraShakeMaxima[axis]);
            }
            previousIntensity = sample.intensity;
            largestRoll = Math.max(largestRoll, Math.abs(sample.offset.roll));
        }
        expect(previousIntensity).toBe(0);
        // The noise actually uses a good part of the allowed range.
        expect(largestRoll).toBeGreaterThan(0.25 * kDefaultCameraShakeMaxima.roll);
    });

    it("moves continuously between onset and end", () => {
        const shake = new CameraShake({ events: [kHeavyHit], seed: 9 });
        // Signed value-noise slope (at most 3 x frequency per second) plus the envelope slope at onset (the 1 % cutoff
        // shift scales it by 1 / 0.99), over a 1 ms step.
        const step = 0.001;
        const slopeBound = 3 * kHeavyHit.frequency + 1 / (0.99 * kHeavyHit.decaySeconds);
        const translationStepBound = slopeBound * kDefaultCameraShakeMaxima.right * step;
        for (const time of timesBetween(0.5, 0.9, step)) {
            const change = Math.abs(shake.sample(time + step).offset.right - shake.sample(time).offset.right);
            expect(change).toBeLessThanOrEqual(translationStepBound);
        }
    });

    it("never exceeds the configured maxima when events pile up", () => {
        const maxima = { right: 0.05, up: 0.02, forward: 0, yaw: 0.03, pitch: 0.01, roll: 0.02 };
        const pileUp = Array.from({ length: 12 }, () => ({ time: 1, strength: 1, decaySeconds: 0.3 }));
        const shake = new CameraShake({ events: pileUp, maxima });
        let saturatedAxes = 0;
        for (const time of timesBetween(1, 2, 0.01)) {
            const sample = shake.sample(time);
            expect(sample.intensity).toBeLessThanOrEqual(1);
            for (const axis of kAxes) {
                expect(Math.abs(sample.offset[axis])).toBeLessThanOrEqual(maxima[axis]);
                if (maxima[axis] > 0 && Math.abs(sample.offset[axis]) === maxima[axis]) saturatedAxes++;
            }
            expect(Object.is(sample.offset.forward, 0)).toBe(true);
        }
        expect(saturatedAxes).toBeGreaterThan(0);
    });

    it("superposes overlapping events in list order, then clamps each axis", () => {
        const maxima = { right: 0.01, up: 0.01, forward: 0.01, yaw: 0.01, pitch: 0.01, roll: 0.01 };
        // A second full-strength hit while the first is still at 85 %: their sum can exceed the maxima.
        const followUp = { time: 0.52, strength: 1, decaySeconds: 0.2, frequency: 20 };
        const shake = new CameraShake({ events: [kHeavyHit, followUp], seed: 5, maxima, focalLengthKick: 0.1 });
        let clampedSamples = 0;
        for (const time of timesBetween(0.52, 0.8, 0.005)) {
            const sample = shake.sample(time);
            const heavy = shake.sampleEvent(0, time);
            const light = shake.sampleEvent(1, time);
            for (const axis of kAxes) {
                const sum = heavy[axis] + light[axis];
                expect(sample.offset[axis]).toBe(Math.min(Math.max(sum, -maxima[axis]), maxima[axis]));
                if (Math.abs(sum) > maxima[axis]) clampedSamples++;
            }
        }
        expect(clampedSamples).toBeGreaterThan(0);

        // Appending an event leaves the earlier event's motion unchanged.
        const heavyOnly = new CameraShake({ events: [kHeavyHit], seed: 5, maxima });
        for (const time of timesBetween(0.5, 0.52, 0.002)) expect(shake.sample(time).offset).toEqual(heavyOnly.sample(time).offset);
        // Intensity (which drives the focal-length kick) is the clamped envelope sum.
        const both = shake.sample(0.52);
        expect(both.intensity).toBe(1);
        expect(both.focalLengthScale).toBe(1.1);
    });

    it("is random access: shuffled sample times reproduce every value bit for bit", () => {
        const shake = new CameraShake({ events: [kHeavyHit, kLightHit], seed: 42, focalLengthKick: 0.05 });
        const times = timesBetween(0.45, 1.2, 1 / 30);
        const forward = times.map((time) => shake.sample(time));
        const shuffledOrder = times.map((_, index) => (index * 7) % times.length);
        expect(new Set(shuffledOrder).size).toBe(times.length);
        for (const index of shuffledOrder) expect(shake.sample(times[index]!)).toEqual(forward[index]);
    });

    it("reproduces the same motion for the same seed and changes it for another seed", () => {
        const events = [kHeavyHit, kLightHit];
        const first = new CameraShake({ events, seed: 1 });
        const again = new CameraShake({ events, seed: 1 });
        const other = new CameraShake({ events, seed: 2 });
        let differingSamples = 0;
        for (const time of timesBetween(0.5, 1, 0.01)) {
            expect(again.sample(time)).toEqual(first.sample(time));
            if (other.sample(time).offset.yaw !== first.sample(time).offset.yaw) differingSamples++;
        }
        expect(differingSamples).toBeGreaterThan(40);
    });

    it("translates and rotates in the documented camera-local directions", () => {
        const onlyAxis = (axis: keyof CameraShakeAxes): CameraShake => {
            const maxima = { right: 0, up: 0, forward: 0, yaw: 0, pitch: 0, roll: 0, [axis]: 0.02 };
            return new CameraShake({ events: [kHeavyHit], seed: 11, maxima });
        };
        const time = 0.53;
        const forward = unit(sub3(kBasePose.target, kBasePose.position));
        const right = unit(cross(forward, kBasePose.up));
        const up = cross(right, forward);

        const lateral = onlyAxis("right");
        const moved = lateral.shakePose(kBasePose, time);
        expect(dot3(sub3(moved.position, kBasePose.position), right)).toBeCloseTo(lateral.sample(time).offset.right, 12);
        expect(dot3(sub3(moved.position, kBasePose.position), up)).toBeCloseTo(0, 12);

        // Positive yaw turns the view toward -right; positive pitch tilts it toward up.
        const yaw = onlyAxis("yaw");
        const yawed = unit(sub3(yaw.shakePose(kBasePose, time).target, kBasePose.position));
        expect(Math.asin(-dot3(yawed, right))).toBeCloseTo(yaw.sample(time).offset.yaw, 12);
        const pitch = onlyAxis("pitch");
        const pitched = unit(sub3(pitch.shakePose(kBasePose, time).target, kBasePose.position));
        expect(Math.asin(dot3(pitched, up))).toBeCloseTo(pitch.sample(time).offset.pitch, 12);
        // Positive roll moves the camera's up vector toward its right (clockwise as seen from behind).
        const roll = onlyAxis("roll");
        const rolled = roll.shakePose(kBasePose, time);
        expect(Math.asin(dot3(rolled.up, right))).toBeCloseTo(roll.sample(time).offset.roll, 12);
        expect(length3(sub3(rolled.target, kBasePose.target))).toBeLessThan(1e-12);

        // The camera rotates about its own position and keeps the target distance, so focus stays valid.
        const turned = new CameraShake({ events: [kHeavyHit], seed: 11 }).shakePose(kBasePose, time);
        expect(length3(sub3(turned.target, turned.position))).toBeCloseTo(length3(sub3(kBasePose.target, kBasePose.position)), 12);
    });

    it("sets the camera from an explicit base pose without drift", () => {
        const camera = new Camera();
        const shake = new CameraShake({ events: [kHeavyHit], seed: 8, focalLengthKick: 0.1 });
        shake.apply(camera, 0.55, kBasePose);
        const first = poseNumbers(camera);
        expect(first).not.toEqual(poseNumbers(withPose(new Camera(), kBasePose)));
        shake.apply(camera, 0.55, kBasePose);
        expect(poseNumbers(camera)).toEqual(first);
        shake.apply(camera, 0.61, kBasePose);
        shake.apply(camera, 0.55, kBasePose);
        expect(poseNumbers(camera)).toEqual(first);
        // The lens kick multiplies the base focal length; it does not compound across calls.
        expect(camera.getFocalLength()).toBe(35 * shake.sample(0.55).focalLengthScale);
    });

    it("layers on a CameraAnimation and keeps the animated path where the shake is zero", () => {
        const animation = new CameraAnimation({
            position: new Vector3Curve([
                { time: 0, value: new float3(0, 1.5, 6) },
                { time: 2, value: new float3(2, 1.5, 4) },
            ]),
            target: new Vector3Curve([{ time: 0, value: new float3(0, 1, 0) }]),
        });
        const camera = new Camera();
        // Up and focal length are not animated, so they come from this baseline, never from the shaken camera.
        withPose(camera, kBasePose);
        const shake = new CameraShake({ events: [kHeavyHit], seed: 21, focalLengthKick: 0.08 });
        const shaken = new ShakenCameraAnimation({ shake, base: animation, baseline: camera });
        const reference = new Camera();
        withPose(reference, kBasePose);
        const { right, up, forward } = kDefaultCameraShakeMaxima;
        const maximalTranslation = Math.hypot(right, up, forward);

        for (const time of [0, 0.25, 0.5, 0.55, 0.62, 0.7, shake.getEndTime(), 1.5, 0.55]) {
            shaken.apply(camera, time);
            animation.apply(reference, time);
            const active = shake.sample(time).intensity > 0;
            if (active) {
                expect(poseNumbers(camera)).not.toEqual(poseNumbers(reference));
                expect(length3(sub3(camera.getPosition(), reference.getPosition()))).toBeLessThanOrEqual(maximalTranslation);
            } else {
                expect(poseNumbers(camera)).toEqual(poseNumbers(reference));
            }
        }
        // Applying twice at one time in the regular loop gives one pose; the snapshot ignores the live camera.
        shaken.apply(camera, 0.6);
        const once = poseNumbers(camera);
        shaken.apply(camera, 0.6);
        expect(poseNumbers(camera)).toEqual(once);
    });

    it("keeps shaking on the presentation clock while a hit-stop holds the source clock", () => {
        // Source time holds for frames 15-19 (the mechanism HitStopTimeline builds on).
        const timeline = new ShotTimeline({
            frameRate: 30,
            sourceTime: new ScalarCurve([
                { time: 0, value: 0 },
                { time: 0.5, value: 0.5 },
                { time: 19 / 30, value: 0.5 },
                { time: 2, value: 2 - 4 / 30 },
            ]),
        });
        const shake = new CameraShake({ events: [kHeavyHit], seed: 4 });
        const heldFrames = [15, 16, 17, 18, 19].map((index) => timeline.sample(index));
        expect(new Set(heldFrames.map((frame) => frame.sourceTime)).size).toBe(1);
        const shakes = heldFrames.map((frame) => shake.sample(frame.presentationTime).offset.pitch);
        expect(new Set(shakes).size).toBe(heldFrames.length);
    });

    it("rejects invalid inputs with clear errors", () => {
        const withEvent = (event: object): CameraShake => new CameraShake({ events: [{ ...kHeavyHit, ...event }] });
        for (const strength of [0, -0.5, 1.5, NaN]) expect(() => withEvent({ strength })).toThrow("event 0 strength");
        for (const decaySeconds of [0, -1, 61, Infinity]) expect(() => withEvent({ decaySeconds })).toThrow("decaySeconds");
        for (const frequency of [0, 241, NaN]) expect(() => withEvent({ frequency })).toThrow("frequency");
        expect(() => withEvent({ time: Infinity })).toThrow("time must be finite");
        expect(() => withEvent({ axisWeights: { roll: 1.2 } })).toThrow("axis weight roll");
        expect(() => new CameraShake({ events: [], seed: 0.5 })).toThrow("seed");
        expect(() => new CameraShake({ events: [], maxima: { up: -0.01 } })).toThrow("maximum up");
        expect(() => new CameraShake({ events: [], maxima: { yaw: Math.PI / 4 } })).toThrow("30 degrees");
        expect(() => new CameraShake({ events: [], focalLengthKick: 0.5 })).toThrow("focalLengthKick");

        const shake = new CameraShake({ events: [kHeavyHit] });
        expect(() => shake.sample(NaN)).toThrow("time must be finite");
        expect(() => shake.sampleEvent(1, 0.5)).toThrow("event index");
        // An invalid base fails at every time, also outside events, and before the camera changes.
        const camera = new Camera();
        const before = poseNumbers(camera);
        expect(() => shake.apply(camera, 0, { ...kBasePose, target: kBasePose.position })).toThrow("nonzero");
        expect(() => shake.apply(camera, 0.5, { ...kBasePose, up: new float3(0, -0.5, -4) })).toThrow("parallel");
        expect(() => shake.apply(camera, 0.5, { ...kBasePose, focalLength: 0 })).toThrow("focalLength");
        expect(poseNumbers(camera)).toEqual(before);
    });
});

/** Set a camera to a pose, as an application would before handing it to a controller. */
function withPose(camera: Camera, pose: CameraShakePose): Camera {
    camera.setPosition(pose.position);
    camera.setTarget(pose.target);
    camera.setUpVector(pose.up);
    camera.setFocalLength(pose.focalLength);
    return camera;
}
