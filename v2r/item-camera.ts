/**
 * Item camera for the V2R driver (stack/3.1): the explicit per-frame camera of an item, its interpolation between
 * explicit keys (shutter sub-samples), and event camera shake layered on top of it.
 * Items always give the camera explicitly (Mitsuba-style origin/target/up and a horizontal fov); nothing here reads an
 * imported camera track. The shake mirrors CameraShake.apply in packages/falcor: the unshaken pose is always passed
 * in, never read back from the camera, so a shake cannot accumulate from frame to frame.
 */
import { CameraShake, float3, fovYToFocalLength, type Camera, type CameraShakeOptions, type CameraShakePose } from "@web-falcor/falcor";

// Degrees in half a turn (pi radians), for the item's fov in degrees.
const kDegreesPerHalfTurn = 180;
// Items without an explicit up vector use +Y, as the Mitsuba scenes they were converted from.
const kDefaultUp: readonly [number, number, number] = [0, 1, 0];

/** One explicit item camera: Mitsuba conventions, `fov` horizontal in degrees (fov_axis x). */
export interface ItemCamera {
    readonly origin: readonly number[];
    readonly target: readonly number[];
    readonly up?: readonly number[];
    readonly fov: number;
}

/** An item camera at a presentation time; shutter sub-samples interpolate between these. */
export interface ItemCameraKey {
    readonly time: number;
    readonly camera: ItemCamera;
}

/** Event camera shake of one frame, in the JSON shape of CameraShakeOptions; events are in presentation seconds. */
export type ItemCameraShake = CameraShakeOptions;

function toFloat3(values: readonly number[], name: string): float3 {
    if (values.length !== 3 || !values.every(Number.isFinite)) {
        throw new Error(`Item camera ${name} must be three finite numbers; got ${JSON.stringify(values)}.`);
    }
    return new float3(values[0]!, values[1]!, values[2]!);
}

/**
 * Set `camera` to an item camera. The fov is horizontal (Mitsuba fov_axis x); Falcor's focal length is defined
 * against the vertical frame height, so the fov is converted with the aspect ratio first.
 */
export function applyItemCamera(camera: Camera, itemCamera: ItemCamera, aspect: number): void {
    camera.setPosition(toFloat3(itemCamera.origin, "origin"));
    camera.setTarget(toFloat3(itemCamera.target, "target"));
    camera.setUpVector(toFloat3(itemCamera.up ?? kDefaultUp, "up"));
    camera.setAspectRatio(aspect);
    // Same operation order as the stack/3 driver's setCamera, so existing items replay bit-identically.
    const fovX = (itemCamera.fov * Math.PI) / kDegreesPerHalfTurn;
    const fovY = 2 * Math.atan(Math.tan(fovX / 2) / aspect);
    camera.setFocalLength(fovYToFocalLength(fovY, camera.getFrameHeight()));
}

function lerp(from: number, to: number, weight: number): number {
    return from + (to - from) * weight;
}

function lerpVector(from: readonly number[], to: readonly number[], weight: number): number[] {
    return from.map((value, index) => lerp(value, to[index]!, weight));
}

/**
 * The item camera at `time`, linear between the two keys around it and clamped outside the keys. Origin, target, up
 * and fov are interpolated component-wise: the keys of an item clip are one frame apart, where a turning pan is
 * indistinguishable from its chord. Keys must be in strictly increasing time order.
 */
export function interpolateItemCamera(keys: readonly ItemCameraKey[], time: number): ItemCamera {
    if (keys.length === 0) throw new Error("A camera track needs at least one key.");
    if (!Number.isFinite(time)) throw new Error("Camera track time must be finite.");
    for (let index = 1; index < keys.length; index++) {
        if (!(keys[index]!.time > keys[index - 1]!.time)) throw new Error("Camera track key times must be strictly increasing.");
    }
    const first = keys[0]!;
    const last = keys[keys.length - 1]!;
    if (time <= first.time) return first.camera;
    if (time >= last.time) return last.camera;
    const upperIndex = keys.findIndex((key) => key.time > time);
    const lower = keys[upperIndex - 1]!;
    const upper = keys[upperIndex]!;
    const weight = (time - lower.time) / (upper.time - lower.time);
    return {
        origin: lerpVector(lower.camera.origin, upper.camera.origin, weight),
        target: lerpVector(lower.camera.target, upper.camera.target, weight),
        up: lerpVector(lower.camera.up ?? kDefaultUp, upper.camera.up ?? kDefaultUp, weight),
        fov: lerp(lower.camera.fov, upper.camera.fov, weight),
    };
}

/** Build the shake of a frame request; CameraShake validates every event and limit. */
export function createCameraShake(request: ItemCameraShake): CameraShake {
    return new CameraShake(request);
}

/** The unshaken pose the camera holds right after applyItemCamera; copied, so later camera changes do not alter it. */
function currentPose(camera: Camera): CameraShakePose {
    return {
        position: camera.getPosition().clone(),
        target: camera.getTarget().clone(),
        up: camera.getUpVector().clone(),
        focalLength: camera.getFocalLength(),
    };
}

/**
 * Set an item camera and layer `shake` on it at presentation time `time`. Outside every shake event the camera is
 * exactly the item camera, so a shake-free frame renders as it did without the hook.
 */
export function applyShakenItemCamera(camera: Camera, itemCamera: ItemCamera, aspect: number, shake: CameraShake, time: number): void {
    applyItemCamera(camera, itemCamera, aspect);
    shake.apply(camera, time, currentPose(camera));
}
