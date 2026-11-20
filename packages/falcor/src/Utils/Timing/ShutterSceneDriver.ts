/**
 * Thin Scene adapter for MultiClockShutter: poses scene animation and an
 * optional camera control for one shutter sub-sample. Rendering, accumulation,
 * graph history and solvers stay with the caller.
 */

import type { Camera } from "../../Scene/Camera/Camera.js";
import type { Scene } from "../../Scene/Scene.js";
import { ShotDiscontinuity } from "./ShotTimeline.js";
import type { ShutterPlaybackFrame } from "./ShutterSampling.js";

/** Anything that poses a camera at a time, e.g. CameraAnimation. */
export interface ShutterCameraControl {
    apply(camera: Camera, time: number): void;
}

/** Which shutter clocks drive the scene and the camera. */
export interface ShutterSceneBinding<Name extends string = string> {
    /** Clock passed to scene.animate (keyframe, skin and morph animation). */
    readonly sceneClock: Name;
    /** Optional camera control and the clock it follows, usually a Presentation clock. */
    readonly camera?: {
        readonly clock: Name;
        readonly control: ShutterCameraControl;
    };
}

/**
 * Pose `scene` for sub-sample `subSampleIndex` of a playback frame; render once
 * afterwards. Scene and camera use the pose of their previous update as the
 * previous pose, so posing every sub-sample in order matches the reported
 * previous times. On the first sub-sample of a discontinuity the camera history
 * is reset and the scene is posed twice, making the previous pose the current
 * one, as the restarted frame reports. Call resetGraphHistory(graph) yourself.
 */
export function applyShutterSubSample<Name extends string>(
    scene: Scene,
    frame: ShutterPlaybackFrame<Name>,
    subSampleIndex: number,
    binding: ShutterSceneBinding<NoInfer<Name>>,
): void {
    const subSample = frame.subSamples[subSampleIndex];
    if (!subSample) throw new Error(`applyShutterSubSample index ${subSampleIndex} is outside the frame's sub-samples`);
    const sceneClock = subSample.clocks[binding.sceneClock];
    if (!sceneClock) throw new Error(`applyShutterSubSample has no clock '${binding.sceneClock}'`);
    const cameraClock = binding.camera ? subSample.clocks[binding.camera.clock] : undefined;
    if (binding.camera && !cameraClock) throw new Error(`applyShutterSubSample has no clock '${binding.camera.clock}'`);

    if (subSampleIndex === 0 && frame.discontinuity !== ShotDiscontinuity.None) {
        scene.camera.resetHistory();
        // Scene.animate keeps the last evaluated pose as the previous one; the
        // restarted previous time equals the current time, so this primes it.
        scene.animate(sceneClock.previousTime);
    }
    scene.animate(sceneClock.time);
    if (binding.camera && cameraClock) binding.camera.control.apply(scene.camera, cameraClock.time);
}
