/**
 * Authored camera pose and lens tracks, evaluated through Camera's existing
 * setters. Scene skin/morph animation and the render loop's beginFrame/history
 * updates remain unchanged. No camera moves unless this controller is used.
 */

import { fovYToFocalLength, type Camera } from "./Camera.js";
import type { ScalarCurve, Vector3Curve } from "../Animation/AnimationCurve.js";
import type { Scene } from "../Scene.js";
import { float3 } from "../../Utils/Math/Vector.js";

// Below this sine of the angle between view and up, the look-at basis becomes
// numerically unstable (approximately one microradian from parallel).
const kMinimumAxisSeparation = 1e-6;

/** Optional authored channels. Omitted channels preserve the camera's value. */
export interface CameraAnimationTracks {
    readonly position?: Vector3Curve;
    readonly target?: Vector3Curve;
    readonly up?: Vector3Curve;
    /** Vertical field of view in radians; mutually exclusive with focalLength. */
    readonly verticalFovRadians?: ScalarCurve;
    /** Physical focal length in millimeters, using the camera's film height. */
    readonly focalLength?: ScalarCurve;
    /** World-space distance to the focus plane. */
    readonly focalDistance?: ScalarCurve;
    /** World-space lens aperture radius, zero for a pinhole. */
    readonly apertureRadius?: ScalarCurve;
}

/** Validated camera sample. Returned vectors belong to the caller. */
export interface CameraAnimationSample {
    readonly position: float3;
    readonly target: float3;
    readonly up: float3;
    readonly focalLength: number;
    readonly focalDistance: number;
    readonly apertureRadius: number;
}

/** Ownership handle returned by bindCameraAnimation; dispose before rebinding. */
export interface CameraAnimationBinding {
    dispose(): void;
}

/** Independent pose/FOV/focus/aperture tracks for authored camera movement. */
export class CameraAnimation {
    private readonly mTracks: Readonly<CameraAnimationTracks>;

    constructor(tracks: CameraAnimationTracks) {
        if (tracks.verticalFovRadians !== undefined && tracks.focalLength !== undefined) {
            throw new Error("CameraAnimation accepts verticalFovRadians or focalLength, not both");
        }
        this.mTracks = Object.freeze({ ...tracks });
    }

    /** Sample every channel and validate the complete pose before any mutation. */
    sample(camera: Camera, time: number): CameraAnimationSample {
        if (!Number.isFinite(time)) throw new Error("CameraAnimation time must be finite");
        const tracks = this.mTracks;
        const position = tracks.position?.sample(time) ?? camera.getPosition().clone();
        const target = tracks.target?.sample(time) ?? camera.getTarget().clone();
        const up = tracks.up?.sample(time) ?? camera.getUpVector().clone();
        validateOrientation(position, target, up);

        let focalLength = tracks.focalLength?.sample(time) ?? camera.getFocalLength();
        if (tracks.verticalFovRadians) {
            const fov = tracks.verticalFovRadians.sample(time);
            if (!Number.isFinite(fov) || fov <= 0 || fov >= Math.PI) {
                throw new Error("CameraAnimation verticalFovRadians must be between zero and pi");
            }
            focalLength = fovYToFocalLength(fov, camera.getFrameHeight());
        }
        const focalDistance = tracks.focalDistance?.sample(time) ?? camera.getFocalDistance();
        const apertureRadius = tracks.apertureRadius?.sample(time) ?? camera.getApertureRadius();
        validatePositive(focalLength, "focalLength");
        validatePositive(focalDistance, "focalDistance");
        if (!Number.isFinite(apertureRadius) || apertureRadius < 0) {
            throw new Error("CameraAnimation apertureRadius must be finite and nonnegative");
        }
        return { position, target, up, focalLength, focalDistance, apertureRadius };
    }

    /**
     * Apply before rendering. Does not call beginFrame(), reset history, disable
     * imported animation, or install a callback; bindCameraAnimation handles
     * temporary scene ownership when the regular app loop is in use.
     */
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

/**
 * Bind to the regular scene update callback, preserving an earlier callback.
 * Imported camera animation and interactive controls are disabled while bound;
 * the character/scene animation remains enabled. Dispose restores ownership.
 */
export function bindCameraAnimation(scene: Scene, animation: CameraAnimation): CameraAnimationBinding {
    const camera = scene.camera;
    const previousCallback = scene.updateCallback;
    const previousAnimated = camera.animated;
    const previousControls = scene.cameraControlsEnabled;
    let disposed = false;

    const dispose = (): void => {
        if (disposed) return;
        disposed = true;
        if (scene.updateCallback === update) scene.updateCallback = previousCallback;
        camera.animated = previousAnimated;
        scene.setCameraControlsEnabled(previousControls);
    };
    const update = (updatedScene: Scene, time: number): void => {
        try {
            previousCallback?.(updatedScene, time);
            if (disposed) return;
            // A camera switch belongs to the application. Release the old binding
            // instead of unexpectedly animating its newly selected camera.
            if (updatedScene.camera !== camera) {
                dispose();
                return;
            }
            animation.apply(camera, time);
        } catch (error) {
            // The scene loop drops failing callbacks. Release controls as well
            // so a rejected camera sample cannot strand interactive ownership.
            dispose();
            throw error;
        }
    };

    camera.animated = false;
    // Use the setter: it clears held keys/gamepad input, so an existing camera
    // controller cannot keep moving the authored camera with stale input.
    scene.setCameraControlsEnabled(false);
    scene.updateCallback = update;
    return Object.freeze({ dispose });
}

/** Reject a singular look-at frame before it reaches projection/motion buffers. */
function validateOrientation(position: float3, target: float3, up: float3): void {
    for (const vector of [position, target, up]) {
        if (![vector.x, vector.y, vector.z].every(Number.isFinite)) {
            throw new Error("CameraAnimation position, target and up must be finite");
        }
    }
    const direction = new float3(target.x - position.x, target.y - position.y, target.z - position.z);
    const directionLength = Math.hypot(direction.x, direction.y, direction.z);
    const upLength = Math.hypot(up.x, up.y, up.z);
    if (!Number.isFinite(directionLength) || !Number.isFinite(upLength) || directionLength === 0 || upLength === 0) {
        throw new Error("CameraAnimation requires nonzero finite view and up directions");
    }
    const forward = new float3(direction.x / directionLength, direction.y / directionLength, direction.z / directionLength);
    const normalizedUp = new float3(up.x / upLength, up.y / upLength, up.z / upLength);
    const crossLength = Math.hypot(
        forward.y * normalizedUp.z - forward.z * normalizedUp.y,
        forward.z * normalizedUp.x - forward.x * normalizedUp.z,
        forward.x * normalizedUp.y - forward.y * normalizedUp.x,
    );
    if (crossLength < kMinimumAxisSeparation) throw new Error("CameraAnimation view and up must not be parallel");
}

/** Lens values must remain valid even when cubic keyframes overshoot. */
function validatePositive(value: number, channel: string): void {
    if (!Number.isFinite(value) || value <= 0) throw new Error(`CameraAnimation ${channel} must be finite and positive`);
}
