/**
 * Wide-angle lens projections for TrueWideAngleProjection: the angle-to-radius mappings of fisheye and rectilinear
 * lenses, the image circle, pixel <-> ray direction conversion and the cube face lookup. Pure CPU reference; the
 * kernel (WideAngleProjection.slang) mirrors these functions and the tests compare both.
 *
 * Angles are measured from the optical axis (the main camera's forward direction). The image radius is normalized so
 * that 1 is the edge of the field of view: the image circle. Directions are in the main camera's frame (+x right,
 * +y up, -z forward), the frame of kCubeFaceBases.
 */

import { kCubeFaceBases, type Vector3 } from "@web-falcor/falcor";

/** How the angle from the optical axis maps to the image radius (r = image radius, f = focal length). */
export enum LensProjection {
    /** r = f * theta: equal angles take equal radii; the classic measuring fisheye. */
    Equidistant = 0,
    /** r = 2f * tan(theta / 2): conformal, keeps local shapes; stretches the rim. */
    Stereographic = 1,
    /** r = 2f * sin(theta / 2): equal-area; compresses the rim, common in consumer fisheyes. */
    Equisolid = 2,
    /** r = f * tan(theta): a pinhole camera, straight lines stay straight; limited to well below 180 degrees. */
    Rectilinear = 3,
}

/** Which image extent the field of view spans. */
export enum FisheyeFraming {
    /** The shorter image side: the image circle is inscribed and pixels outside it show the outside color. */
    Circular = 0,
    /** The image diagonal: the image circle passes through the corners and the frame is filled. */
    FullFrame = 1,
}

/** Settings that define where a pixel looks. */
export interface WideAngleSettings {
    readonly projection: LensProjection;
    readonly fieldOfViewDegrees: number;
    readonly framing: FisheyeFraming;
}

/** A cube face and the texture coordinate of a direction on it (before the guard band is removed: see cubeFaceLookup). */
export interface CubeFaceSample {
    readonly face: number;
    readonly u: number;
    readonly v: number;
}

const kDegreesToRadians = Math.PI / 180;
// Below one degree the cube faces are magnified far beyond their resolution; nothing useful renders there.
export const kMinFieldOfViewDegrees = 1;

/**
 * Largest field of view of each projection. Equidistant and equisolid lenses reach the whole sphere (360 degrees; the
 * rim maps to the direction straight behind). Stereographic radii diverge at 360 degrees; at 300 the rim is already
 * magnified about 15 times. Rectilinear radii diverge at 180 degrees; at 160 the rim is stretched about 33 times.
 */
const kMaxFieldOfViewDegrees: Readonly<Record<LensProjection, number>> = {
    [LensProjection.Equidistant]: 360,
    [LensProjection.Stereographic]: 300,
    [LensProjection.Equisolid]: 360,
    [LensProjection.Rectilinear]: 160,
};

/** The largest field of view, in degrees, that `projection` supports. */
export function maxFieldOfViewDegrees(projection: LensProjection): number {
    return kMaxFieldOfViewDegrees[projection];
}

/** Normalized image radius (1 at half the field of view) of a ray `theta` radians off the optical axis. */
export function radiusFromAngle(projection: LensProjection, theta: number, halfFieldOfView: number): number {
    switch (projection) {
        case LensProjection.Equidistant:
            return theta / halfFieldOfView;
        case LensProjection.Stereographic:
            return Math.tan(0.5 * theta) / Math.tan(0.5 * halfFieldOfView);
        case LensProjection.Equisolid:
            return Math.sin(0.5 * theta) / Math.sin(0.5 * halfFieldOfView);
        case LensProjection.Rectilinear:
            return Math.tan(theta) / Math.tan(halfFieldOfView);
    }
}

/** Angle off the optical axis of the ray at normalized image radius `radius` in [0, 1]; inverse of radiusFromAngle. */
export function angleFromRadius(projection: LensProjection, radius: number, halfFieldOfView: number): number {
    switch (projection) {
        case LensProjection.Equidistant:
            return radius * halfFieldOfView;
        case LensProjection.Stereographic:
            return 2 * Math.atan(radius * Math.tan(0.5 * halfFieldOfView));
        case LensProjection.Equisolid:
            return 2 * Math.asin(radius * Math.sin(0.5 * halfFieldOfView));
        case LensProjection.Rectilinear:
            return Math.atan(radius * Math.tan(halfFieldOfView));
    }
}

/** Pixels per unit of normalized radius: half the shorter side (Circular) or half the diagonal (FullFrame). */
export function imageCircleRadiusPixels(width: number, height: number, framing: FisheyeFraming): number {
    return framing === FisheyeFraming.Circular ? 0.5 * Math.min(width, height) : 0.5 * Math.hypot(width, height);
}

/**
 * Ray direction through image point (x, y) in pixels (x right, y down; pixel centres at +0.5), or null outside the
 * image circle. Image up is the main camera's up, image right its right.
 */
export function pixelDirection(x: number, y: number, width: number, height: number, settings: WideAngleSettings): Vector3 | null {
    const offsetX = x - 0.5 * width;
    const offsetY = 0.5 * height - y;
    const distance = Math.hypot(offsetX, offsetY);
    const radius = distance / imageCircleRadiusPixels(width, height, settings.framing);
    if (radius > 1) return null;
    const theta = angleFromRadius(settings.projection, radius, 0.5 * settings.fieldOfViewDegrees * kDegreesToRadians);
    if (distance === 0) return [0, 0, -1];
    const sinTheta = Math.sin(theta);
    return [(sinTheta * offsetX) / distance, (sinTheta * offsetY) / distance, -Math.cos(theta)];
}

/** Image point (x, y) in pixels where `direction` appears, or null when it lies outside the field of view. */
export function directionPixel(direction: Vector3, width: number, height: number, settings: WideAngleSettings): [number, number] | null {
    const sideways = Math.hypot(direction[0], direction[1]);
    const theta = Math.atan2(sideways, -direction[2]);
    const halfFieldOfView = 0.5 * settings.fieldOfViewDegrees * kDegreesToRadians;
    if (theta > halfFieldOfView) return null;
    // On the axis: the centre, or (straight behind, in a 360 degree image) the whole rim, which is no single point.
    if (sideways === 0) return theta === 0 ? [0.5 * width, 0.5 * height] : null;
    const distance =
        radiusFromAngle(settings.projection, theta, halfFieldOfView) * imageCircleRadiusPixels(width, height, settings.framing);
    return [0.5 * width + (distance * direction[0]) / sideways, 0.5 * height - (distance * direction[1]) / sideways];
}

/**
 * The cube face (CubeFace order) that sees `direction`, chosen by its largest axis (ties go to x, then y), and the
 * direction's texture coordinate on a face rendered with tan(fov / 2) = tanHalfFov. The 90 degree face spans
 * [0.5 - 0.5 / tanHalfFov, 0.5 + 0.5 / tanHalfFov]; the rest is the guard band.
 */
export function cubeFaceLookup(direction: Vector3, tanHalfFov: number): CubeFaceSample {
    const [ax, ay, az] = direction.map(Math.abs) as [number, number, number];
    const axis = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
    const face = 2 * axis + (direction[axis]! < 0 ? 1 : 0);
    const basis = kCubeFaceBases[face]!;
    const depth = dot(direction, basis.forward);
    const s = dot(direction, basis.right) / depth;
    const t = dot(direction, basis.up) / depth;
    return { face, u: 0.5 + (0.5 * s) / tanHalfFov, v: 0.5 - (0.5 * t) / tanHalfFov };
}

function dot(a: Vector3, b: Vector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
