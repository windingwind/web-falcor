/**
 * Derived views: cameras defined relative to a main camera by an orientation, an optional offset and an explicit
 * field of view and aspect ratio, plus the six cube faces around the main camera position. Pure CPU math shared by
 * MultiViewSubgraph, which renders the views, and by passes that map directions onto them (TrueWideAngleProjection).
 *
 * Directions and offsets are given in the main camera's frame, Falcor's right-handed view space: +x right, +y up,
 * -z forward. A view pose is rebuilt from the main camera's position, target and up vector on every frame, so derived
 * views follow camera motion and animation exactly. Web addition; native Falcor has no derived-view helper.
 */

import { fovYToFocalLength, type Camera } from "../Scene/Camera/Camera.js";
import { float3 } from "../Utils/Math/Vector.js";

/** A 3-vector of plain (float64) numbers. */
export type Vector3 = readonly [number, number, number];

/** One camera derived from the main camera. */
export interface DerivedView {
    /** Unique label, used in error messages and as the view's profiler event (must not contain '/'). */
    readonly name: string;
    /** Viewing direction in the main camera's frame (+x right, +y up, -z forward); need not be normalized. */
    readonly forward: Vector3;
    /** Image-up direction in the main camera's frame; must not be parallel to `forward`. */
    readonly up: Vector3;
    /** View origin relative to the main camera position, in the main camera's frame and scene units (default 0). */
    readonly offset?: Vector3;
    /** Vertical field of view in degrees, in (0, 180). */
    readonly fovYDegrees: number;
    /** Width / height of the image plane. */
    readonly aspectRatio: number;
    /** Near plane; defaults to the main camera's. */
    readonly nearZ?: number;
    /** Far plane; defaults to the main camera's. */
    readonly farZ?: number;
    /**
     * Principal-point offset in normalized device coordinates (Camera.setProjectionShift): an off-axis frustum, e.g.
     * a stereo eye whose image planes coincide at the convergence distance. +x moves the image content right. Default 0.
     */
    readonly projectionShift?: readonly [number, number];
}

/** A camera pose as Camera stores it (world space). */
export interface CameraPose {
    readonly position: Vector3;
    readonly target: Vector3;
    readonly up: Vector3;
}

/**
 * Faces of the cube around the main camera position, in the conventional +X, -X, +Y, -Y, +Z, -Z order of the main
 * camera's frame (PositiveX looks right, NegativeZ looks forward). The value is the face's view index, so a
 * MultiViewSubgraph built from createCubeFaceViews() stores face f in array layer f.
 */
export enum CubeFace {
    PositiveX = 0,
    NegativeX = 1,
    PositiveY = 2,
    NegativeY = 3,
    PositiveZ = 4,
    NegativeZ = 5,
}

/** Orthonormal basis of a cube face camera in the main camera's frame; right = forward x up, as Camera builds it. */
export interface CubeFaceBasis {
    readonly forward: Vector3;
    readonly up: Vector3;
    readonly right: Vector3;
}

/**
 * Face bases indexed by CubeFace. Side faces keep the main camera's up; the top face's image up points backwards
 * and the bottom face's forwards, so both rotate with the camera like the side faces.
 */
export const kCubeFaceBases: readonly CubeFaceBasis[] = Object.freeze([
    { forward: [1, 0, 0], up: [0, 1, 0], right: [0, 0, 1] },
    { forward: [-1, 0, 0], up: [0, 1, 0], right: [0, 0, -1] },
    { forward: [0, 1, 0], up: [0, 0, 1], right: [1, 0, 0] },
    { forward: [0, -1, 0], up: [0, 0, -1], right: [1, 0, 0] },
    { forward: [0, 0, 1], up: [0, 1, 0], right: [-1, 0, 0] },
    { forward: [0, 0, -1], up: [0, 1, 0], right: [1, 0, 0] },
] as const satisfies readonly CubeFaceBasis[]);

/** Face names as they appear in errors and profiler events. */
const kCubeFaceNames: readonly string[] = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"];

// The channels of a MultiViewSubgraph are texture arrays with one layer per view: WebGPU's default
// maxTextureArrayLayers is 256.
export const kMaxDerivedViews = 256;
// Below this sine the up vector is numerically parallel to the forward direction and the view's roll is undefined.
const kMinimumUpSine = 1e-6;
const kDegreesToRadians = Math.PI / 180;

/**
 * Tangent of half the field of view of a cube face of `resolution` pixels whose outer `guardBandPixels` on every side
 * lie beyond the 90 degree face. The guard band lets bilinear lookups at a face edge read rendered texels instead of
 * clamped ones; the inner `resolution - 2 * guardBandPixels` pixels cover exactly the 90 degree face.
 */
export function cubeFaceTanHalfFov(resolution: number, guardBandPixels: number): number {
    if (
        !Number.isInteger(resolution) ||
        !Number.isInteger(guardBandPixels) ||
        guardBandPixels < 0 ||
        resolution - 2 * guardBandPixels < 1
    ) {
        throw new Error(
            `cubeFaceTanHalfFov: need integers with resolution > 2 * guardBandPixels >= 0, got ${resolution} and ${guardBandPixels}`,
        );
    }
    return resolution / (resolution - 2 * guardBandPixels);
}

/**
 * The six cube faces around the main camera position (index = CubeFace), square, each with a field of view of
 * 2 * atan(tanHalfFov): 90 degrees by default, wider to add a guard band (cubeFaceTanHalfFov).
 */
export function createCubeFaceViews(tanHalfFov = 1): DerivedView[] {
    if (!Number.isFinite(tanHalfFov) || tanHalfFov < 1) throw new Error(`createCubeFaceViews: tanHalfFov must be >= 1, got ${tanHalfFov}`);
    const fovYDegrees = (2 * Math.atan(tanHalfFov)) / kDegreesToRadians;
    return kCubeFaceBases.map((basis, face) => ({
        name: kCubeFaceNames[face]!,
        forward: basis.forward,
        up: basis.up,
        fovYDegrees,
        aspectRatio: 1,
    }));
}

/** Throws a descriptive Error for the first invalid view; used before anything is allocated. */
export function validateDerivedViews(views: readonly DerivedView[]): void {
    if (!Array.isArray(views) || views.length === 0) throw new Error("Derived views: need at least one view");
    if (views.length > kMaxDerivedViews) throw new Error(`Derived views: at most ${kMaxDerivedViews} views, got ${views.length}`);
    const names = new Set<string>();
    views.forEach((view, index) => {
        const label = `Derived view ${index} ('${String(view.name)}')`;
        if (typeof view.name !== "string" || view.name.length === 0 || view.name.includes("/")) {
            throw new Error(`${label}: name must be a non-empty string without '/'`);
        }
        if (names.has(view.name)) throw new Error(`${label}: duplicate name`);
        names.add(view.name);
        const forward = requireVector(view.forward, `${label}: forward`);
        const up = requireVector(view.up, `${label}: up`);
        if (length(forward) === 0) throw new Error(`${label}: forward must not be zero`);
        if (length(up) === 0) throw new Error(`${label}: up must not be zero`);
        if (length(cross(normalize(forward), normalize(up))) < kMinimumUpSine)
            throw new Error(`${label}: up must not be parallel to forward`);
        if (view.offset !== undefined) requireVector(view.offset, `${label}: offset`);
        if (!(Number.isFinite(view.fovYDegrees) && view.fovYDegrees > 0 && view.fovYDegrees < 180)) {
            throw new Error(`${label}: fovYDegrees must be in (0, 180), got ${view.fovYDegrees}`);
        }
        if (!(Number.isFinite(view.aspectRatio) && view.aspectRatio > 0)) {
            throw new Error(`${label}: aspectRatio must be a positive number, got ${view.aspectRatio}`);
        }
        const shift = view.projectionShift;
        const validShift =
            shift === undefined ||
            (Array.isArray(shift) &&
                shift.length === 2 &&
                shift.every((component) => typeof component === "number" && Number.isFinite(component)));
        if (!validShift) throw new Error(`${label}: projectionShift must be two finite numbers, got ${JSON.stringify(shift)}`);
        const near = view.nearZ;
        const far = view.farZ;
        if (near !== undefined && !(Number.isFinite(near) && near > 0)) throw new Error(`${label}: nearZ must be positive, got ${near}`);
        if (far !== undefined && !(Number.isFinite(far) && far > (near ?? 0)))
            throw new Error(`${label}: farZ must exceed nearZ, got ${far}`);
    });
}

/** The pose `camera` currently has. */
export function cameraPose(camera: Camera): CameraPose {
    const position = camera.getPosition();
    const target = camera.getTarget();
    const up = camera.getUpVector();
    return { position: [position.x, position.y, position.z], target: [target.x, target.y, target.z], up: [up.x, up.y, up.z] };
}

/**
 * World pose of `view` relative to `main`. The main camera's basis is rebuilt like matrixFromLookAt (forward,
 * right = forward x up, true up = right x forward), in float64, and the view's local vectors are mapped through it.
 */
export function deriveViewPose(main: CameraPose, view: DerivedView): CameraPose {
    const forward = normalize(subtract(main.target, main.position));
    const right = normalize(cross(forward, main.up));
    const up = cross(right, forward);
    // Local +z points backwards (view space), so it maps to -forward.
    const toWorld = (local: Vector3): Vector3 => [
        right[0] * local[0] + up[0] * local[1] - forward[0] * local[2],
        right[1] * local[0] + up[1] * local[1] - forward[1] * local[2],
        right[2] * local[0] + up[2] * local[1] - forward[2] * local[2],
    ];
    const position = add(main.position, toWorld(view.offset ?? [0, 0, 0]));
    return {
        position: positiveZeros(position),
        target: positiveZeros(add(position, toWorld(normalize(view.forward)))),
        up: positiveZeros(toWorld(normalize(view.up))),
    };
}

/**
 * Points `camera` along `view` relative to `main`: pose, field of view, aspect ratio, projection shift, depth range,
 * focal distance and exposure. Views are pinhole cameras (aperture 0): a thin-lens focal plane perpendicular to each view's own axis would
 * not match across views. Jitter is left to the passes that render the view (GBuffer passes set it per frame).
 */
export function poseDerivedViewCamera(camera: Camera, main: Camera, view: DerivedView): void {
    const pose = deriveViewPose(cameraPose(main), view);
    camera.setPosition(new float3(...pose.position));
    camera.setTarget(new float3(...pose.target));
    camera.setUpVector(new float3(...pose.up));
    camera.setFocalLength(fovYToFocalLength(view.fovYDegrees * kDegreesToRadians, camera.getFrameHeight()));
    camera.setAspectRatio(view.aspectRatio);
    const shift = view.projectionShift ?? [0, 0];
    camera.setProjectionShift(shift[0], shift[1]);
    camera.setDepthRange(view.nearZ ?? main.getNearPlane(), view.farZ ?? main.getFarPlane());
    camera.setFocalDistance(main.getFocalDistance());
    camera.setApertureRadius(0);
    camera.setShutterSpeed(main.getShutterSpeed());
    camera.setISOSpeed(main.getISOSpeed());
}

function requireVector(value: unknown, label: string): Vector3 {
    const valid =
        Array.isArray(value) &&
        value.length === 3 &&
        value.every((component) => typeof component === "number" && Number.isFinite(component));
    if (!valid) throw new Error(`${label} must be three finite numbers, got ${JSON.stringify(value)}`);
    return value as unknown as Vector3;
}

function add(a: Vector3, b: Vector3): Vector3 {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function subtract(a: Vector3, b: Vector3): Vector3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Vector3, b: Vector3): Vector3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function length(v: Vector3): number {
    return Math.hypot(v[0], v[1], v[2]);
}

function normalize(v: Vector3): Vector3 {
    const l = length(v);
    return [v[0] / l, v[1] / l, v[2] / l];
}

/** -0 + 0 is +0: keeps axis-aligned derived poses bitwise identical to hand-written ones (a camera's matrices keep the zero's sign). */
function positiveZeros(v: Vector3): Vector3 {
    return [v[0] + 0, v[1] + 0, v[2] + 0];
}
