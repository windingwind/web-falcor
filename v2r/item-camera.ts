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
    /** Positive near/far clip distances in scene units. */
    readonly depthRange?: readonly [number, number];
    /** Principal-point offset in normalized device coordinates, positive right/up. */
    readonly projectionShift?: readonly [number, number];
    readonly focalDistance?: number;
    readonly apertureRadius?: number;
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

const kImportedOptics = new WeakMap<Camera, {
    depth: readonly [number, number];
    shift: readonly [number, number];
    focalDistance: number;
    apertureRadius: number;
}>();

function validateOptics(item: ItemCamera, aspect: number): void {
    if (!Number.isFinite(item.fov) || item.fov <= 0 || item.fov >= 180 || !Number.isFinite(aspect) || aspect <= 0) {
        throw new Error("The item camera needs a field of view in (0, 180) and a positive aspect ratio.");
    }
    if (item.depthRange !== undefined) {
        const depth = item.depthRange;
        if (!Array.isArray(depth) || depth.length !== 2 || !depth.every(Number.isFinite) ||
            depth[0] <= 0 || depth[1] <= depth[0]) {
            throw new Error("Item camera depthRange must be [near, far] with 0 < near < far.");
        }
    }
    if (item.projectionShift !== undefined) {
        const shift = item.projectionShift;
        if (!Array.isArray(shift) || shift.length !== 2 || !shift.every(Number.isFinite)) {
            throw new Error("Item camera projectionShift must contain two finite components.");
        }
    }
    for (const [label, value, minimum] of [
        ["focalDistance", item.focalDistance, 1e-6], ["apertureRadius", item.apertureRadius, 0],
    ] as const) {
        if (value !== undefined && (!Number.isFinite(value) || value < minimum)) {
            throw new Error(`Item camera ${label} must be finite and at least ${minimum}.`);
        }
    }
}

/** An explicit vertical field of view (radians) selects perspective projection. */
export function applyPerspectiveFovY(camera: Camera, fovY: number): void {
    camera.setPerspective();
    camera.setFocalLength(fovYToFocalLength(fovY, camera.getFrameHeight()));
}

/**
 * Apply one explicit camera. Omitted optics use the loaded camera's original settings.
 * Convert horizontal field of view to the vertical angle used by Falcor.
 */
export function applyItemCamera(camera: Camera, itemCamera: ItemCamera, aspect: number): void {
    validateOptics(itemCamera, aspect);
    const position = toFloat3(itemCamera.origin, "origin");
    const target = toFloat3(itemCamera.target, "target");
    const up = toFloat3(itemCamera.up ?? kDefaultUp, "up");
    const [dx, dy, dz] = [target.x - position.x, target.y - position.y, target.z - position.z];
    if (Math.hypot(dy * up.z - dz * up.y, dz * up.x - dx * up.z, dx * up.y - dy * up.x) < 1e-9) {
        throw new Error("The item camera target and up must define a nondegenerate viewing frame.");
    }
    let original = kImportedOptics.get(camera);
    if (!original) {
        const shift = camera.getProjectionShift();
        original = {
            depth: [camera.getNearPlane(), camera.getFarPlane()],
            shift: [shift.x, shift.y],
            focalDistance: camera.getFocalDistance(),
            apertureRadius: camera.getApertureRadius(),
        };
        kImportedOptics.set(camera, original);
    }
    camera.setPosition(position);
    camera.setTarget(target);
    camera.setUpVector(up);
    camera.setAspectRatio(aspect);
    const fovX = (itemCamera.fov * Math.PI) / kDegreesPerHalfTurn;
    const fovY = 2 * Math.atan(Math.tan(fovX / 2) / aspect);
    applyPerspectiveFovY(camera, fovY);
    camera.setDepthRange(...(itemCamera.depthRange ?? original.depth));
    camera.setProjectionShift(...(itemCamera.projectionShift ?? original.shift));
    camera.setFocalDistance(itemCamera.focalDistance ?? original.focalDistance);
    camera.setApertureRadius(itemCamera.apertureRadius ?? original.apertureRadius);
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
    // An omitted endpoint inherits the loaded camera. Keep it implicit until the
    // next key when interpolation would require that external value.
    const pair = (from: readonly [number, number] | undefined, to: readonly [number, number] | undefined) =>
        from && to ? [lerp(from[0], to[0], weight), lerp(from[1], to[1], weight)] as const : from;
    const scalar = (from: number | undefined, to: number | undefined) =>
        from !== undefined && to !== undefined ? lerp(from, to, weight) : from;
    const depthRange = pair(lower.camera.depthRange, upper.camera.depthRange);
    const projectionShift = pair(lower.camera.projectionShift, upper.camera.projectionShift);
    const focalDistance = scalar(lower.camera.focalDistance, upper.camera.focalDistance);
    const apertureRadius = scalar(lower.camera.apertureRadius, upper.camera.apertureRadius);
    return {
        origin: lerpVector(lower.camera.origin, upper.camera.origin, weight),
        target: lerpVector(lower.camera.target, upper.camera.target, weight),
        up: lerpVector(lower.camera.up ?? kDefaultUp, upper.camera.up ?? kDefaultUp, weight),
        fov: lerp(lower.camera.fov, upper.camera.fov, weight),
        ...(depthRange !== undefined && { depthRange }),
        ...(projectionShift !== undefined && { projectionShift }),
        ...(focalDistance !== undefined && { focalDistance }),
        ...(apertureRadius !== undefined && { apertureRadius }),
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
