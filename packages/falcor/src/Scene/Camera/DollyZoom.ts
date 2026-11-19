/**
 * Dolly zoom controller: change focal length in proportion to target distance.
 * Reuses authored pose tracks and Camera setters; no image-space rescaling.
 */

import { CameraAnimation, type CameraAnimationSample } from "./CameraAnimation.js";
import type { Camera } from "./Camera.js";
import type { Vector3Curve } from "../Animation/AnimationCurve.js";

/** Explicit reference lens and authored camera/subject trajectories. */
export interface DollyZoomOptions {
    readonly position: Vector3Curve;
    readonly target: Vector3Curve;
    readonly up?: Vector3Curve;
    /** Lens focal length in millimeters at referenceTime. */
    readonly referenceFocalLength: number;
    readonly referenceTime?: number;
    /** Optional physical lens limits; exceeding either throws before mutation. */
    readonly minimumFocalLength?: number;
    readonly maximumFocalLength?: number;
}

/**
 * Maintains focalLength / targetDistance for a subject plane facing the camera.
 * Arbitrary subject rotation or deformation is not compensated. All externally
 * moving pose channels should be authored for random-access capture.
 */
export class DollyZoom {
    private readonly mPose: CameraAnimation;
    private readonly mReferenceRatio: number;
    private readonly mMinimumFocalLength: number;
    private readonly mMaximumFocalLength: number;

    constructor(options: DollyZoomOptions) {
        const referenceTime = options.referenceTime ?? 0;
        const referencePosition = options.position.sample(referenceTime);
        const referenceTarget = options.target.sample(referenceTime);
        const distance = Math.hypot(
            referenceTarget.x - referencePosition.x,
            referenceTarget.y - referencePosition.y,
            referenceTarget.z - referencePosition.z,
        );
        if (
            !Number.isFinite(distance) ||
            distance <= 0 ||
            !Number.isFinite(options.referenceFocalLength) ||
            options.referenceFocalLength <= 0
        ) {
            throw new Error("DollyZoom requires a positive reference distance and focal length");
        }
        this.mMinimumFocalLength = options.minimumFocalLength ?? Number.MIN_VALUE;
        this.mMaximumFocalLength = options.maximumFocalLength ?? Number.MAX_VALUE;
        if (
            !Number.isFinite(this.mMinimumFocalLength) ||
            this.mMinimumFocalLength <= 0 ||
            !Number.isFinite(this.mMaximumFocalLength) ||
            this.mMaximumFocalLength < this.mMinimumFocalLength
        ) {
            throw new Error("DollyZoom lens limits must be finite, positive and ordered");
        }
        this.mReferenceRatio = options.referenceFocalLength / distance;
        this.mPose = new CameraAnimation({ position: options.position, target: options.target, up: options.up });
    }

    /** Validate a complete pose/lens sample before any camera state is changed. */
    sample(camera: Camera, time: number): CameraAnimationSample {
        const pose = this.mPose.sample(camera, time);
        const distance = Math.hypot(pose.target.x - pose.position.x, pose.target.y - pose.position.y, pose.target.z - pose.position.z);
        const focalLength = this.mReferenceRatio * distance;
        if (!Number.isFinite(focalLength) || focalLength < this.mMinimumFocalLength || focalLength > this.mMaximumFocalLength) {
            throw new Error("DollyZoom sample exceeds the configured lens limits");
        }
        return { ...pose, focalLength, focalDistance: distance };
    }

    /** Apply before rendering; the regular frame loop retains projection history. */
    apply(camera: Camera, time: number): void {
        const sample = this.sample(camera, time);
        camera.setPosition(sample.position);
        camera.setTarget(sample.target);
        camera.setUpVector(sample.up);
        camera.setFocalLength(sample.focalLength);
        camera.setFocalDistance(sample.focalDistance);
        camera.setApertureRadius(sample.apertureRadius);
    }
}
