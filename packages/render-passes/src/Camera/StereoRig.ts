/**
 * Stereo rig: the two eye cameras of a stereoscopic pair, derived from the scene camera, plus the CPU expectations the
 * StereoViews pass and its tests share (per-eye projection shift and the disparity of a point on the rig axis).
 *
 * The rig sits at the scene camera: the eyes are offset by half the interpupillary distance (IPD) to the left and right
 * along the camera's right vector and share its lens (vertical field of view, aspect ratio, depth range). The
 * projection says how the two image planes are made to agree at the convergence distance:
 *  - OffAxis : parallel optical axes with asymmetric frusta (each eye's principal point shifted towards the other eye),
 *              the standard for comfortable stereo (no vertical parallax). Points at the convergence distance land on
 *              the same pixel in both eyes.
 *  - ToeIn   : both eyes rotated towards the convergence point on the rig axis, symmetric frusta. Simpler, but the
 *              rotated image planes add vertical parallax towards the image corners (keystone).
 *  - Parallel: parallel axes, symmetric frusta; everything has crossed (positive) disparity and the zero-parallax
 *              plane is at infinity. The convergence distance is not used.
 * References: P. Bourke, "Calculating stereo pairs" (1999); L. Lipton, "Foundations of the Stereoscopic Cinema" (1982).
 * Web-falcor addition; native Falcor has no stereo rig.
 */

import type { Camera, DerivedView } from "@web-falcor/falcor";

/** How the two eyes converge; see the file comment. */
export enum StereoProjection {
    OffAxis = 0,
    ToeIn = 1,
    Parallel = 2,
}

/** The eyes, in the order the StereoViews pass renders them (array layer = eye). */
export enum StereoEye {
    Left = 0,
    Right = 1,
}

/** Rig parameters, in scene units. */
export interface StereoRigSettings {
    /** Distance between the two eye positions (0 = both eyes at the scene camera). */
    readonly interpupillaryDistance: number;
    /** Distance along the camera axis at which both eyes see the same pixel (OffAxis, ToeIn). */
    readonly convergenceDistance: number;
    readonly projection: StereoProjection;
}

/** The lens both eyes share, read from the scene camera. */
export interface StereoLens {
    /** Vertical field of view in degrees. */
    readonly fovYDegrees: number;
    /** Width / height of each eye's image. */
    readonly aspectRatio: number;
}

/** Eye names as they appear in profiler events and errors. */
const kEyeNames: readonly string[] = ["Left", "Right"];
// Side of the rig axis each eye sits on: the left eye at -IPD/2 along the camera's right vector.
const kEyeSide: readonly number[] = [-1, 1];
const kDegreesToRadians = Math.PI / 180;

/** The lens of `camera` as the eyes copy it. */
export function stereoLensOf(camera: Camera): StereoLens {
    return { fovYDegrees: camera.getFovY() / kDegreesToRadians, aspectRatio: camera.getAspectRatio() };
}

/** Tangent of half the horizontal field of view of `lens`. */
function tanHalfFovX(lens: StereoLens): number {
    return Math.tan(0.5 * lens.fovYDegrees * kDegreesToRadians) * lens.aspectRatio;
}

/**
 * Principal-point shift of `eye` in NDC x (Camera.setProjectionShift). OffAxis: the convergence point straight ahead
 * of the rig, at x = -side * IPD/2 in the eye's frame, must project to NDC 0, so the shift cancels its symmetric
 * projection (IPD/2) / (convergence * tan(fovX/2)). ToeIn and Parallel use symmetric frusta (shift 0).
 */
export function eyeProjectionShift(rig: StereoRigSettings, lens: StereoLens, eye: StereoEye): number {
    if (rig.projection !== StereoProjection.OffAxis || rig.interpupillaryDistance === 0) return 0;
    const halfSeparation = 0.5 * rig.interpupillaryDistance;
    return (kEyeSide[eye]! * halfSeparation) / (rig.convergenceDistance * tanHalfFovX(lens));
}

/**
 * The two eye views (index = StereoEye) relative to the scene camera. At zero IPD both eyes are the scene camera itself
 * (no offset, no rotation, no shift) in every projection.
 */
export function createStereoEyeViews(rig: StereoRigSettings, lens: StereoLens): DerivedView[] {
    return [StereoEye.Left, StereoEye.Right].map((eye) => {
        const side = kEyeSide[eye]!;
        const halfSeparation = 0.5 * rig.interpupillaryDistance;
        // ToeIn aims each eye at the convergence point on the rig axis, (0, 0, -convergence) in the camera frame.
        const toeIn = rig.projection === StereoProjection.ToeIn && halfSeparation > 0;
        const view: DerivedView = {
            name: kEyeNames[eye]!,
            forward: toeIn ? [-side * halfSeparation, 0, -rig.convergenceDistance] : [0, 0, -1],
            up: [0, 1, 0],
            offset: [side * halfSeparation, 0, 0],
            fovYDegrees: lens.fovYDegrees,
            aspectRatio: lens.aspectRatio,
            projectionShift: [eyeProjectionShift(rig, lens, eye), 0],
        };
        return view;
    });
}

/**
 * Horizontal disparity in pixels (left-eye column minus right-eye column) of a point on the rig axis at `depth` in
 * front of the camera, for eye images `imageWidth` pixels wide. Positive = crossed (in front of the screen plane).
 * Each eye sees the point at the angle atan((IPD/2) / depth) towards the rig axis; with f = imageWidth / (2 tan(fovX/2))
 * the focal length in pixels:
 *  - Parallel: f * IPD / depth (the textbook baseline * focal / depth);
 *  - OffAxis : f * IPD * (1 / depth - 1 / convergence), zero at the convergence distance;
 *  - ToeIn   : 2f * tan(atan(IPD / (2 depth)) - atan(IPD / (2 convergence))), also zero at the convergence distance.
 */
export function onAxisDisparityPixels(rig: StereoRigSettings, lens: StereoLens, imageWidth: number, depth: number): number {
    const focalPixels = imageWidth / (2 * tanHalfFovX(lens));
    const halfSeparation = 0.5 * rig.interpupillaryDistance;
    switch (rig.projection) {
        case StereoProjection.Parallel:
            return (focalPixels * rig.interpupillaryDistance) / depth;
        case StereoProjection.OffAxis:
            return focalPixels * rig.interpupillaryDistance * (1 / depth - 1 / rig.convergenceDistance);
        case StereoProjection.ToeIn:
            return 2 * focalPixels * Math.tan(Math.atan(halfSeparation / depth) - Math.atan(halfSeparation / rig.convergenceDistance));
    }
}
