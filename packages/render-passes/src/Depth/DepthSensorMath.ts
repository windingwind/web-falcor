/**
 * Depth-sensor conversions of the DepthSensorMap pass, on the CPU: the float32 reference that DepthSensorMap.cs.slang
 * mirrors, and a usage example of the two metric depth conventions a depth sensor can report.
 *
 *  - View depth: the distance in front of the eye along the camera forward axis, d = -z_view = clip w. This is what
 *    DepthWrite writes to `depthLinear` (see DepthConversion.ts) and what a depth camera (structured light, stereo,
 *    ToF "Z image") reports.
 *  - Ray distance: the Euclidean distance from the eye to the hit, r = |p_view|. This is what a range sensor (LiDAR,
 *    ToF "radial" image) reports. It is the view depth scaled by the length of the pixel's view ray at depth 1.
 *
 * The view ray at depth 1 follows from the camera projection (Matrix.ts perspective(), Camera.ts jitter): with clip w
 * = d, clip x = P00 x + P02 z_view and clip y = P11 y + P12 z_view, the pixel-centre NDC (nx, ny) gives
 * x / d = (nx + P02) / P00 and y / d = (ny + P12) / P11, so r = d * sqrt((x / d)^2 + (y / d)^2 + 1). P02 and P12 carry
 * the camera jitter, so the ray goes through the same point the rasteriser sampled.
 * All arithmetic runs in float32 (Math.fround after every operation) because the shader does; the GPU may fuse the
 * multiply-add and WGSL allows 2.5 ULP for a division and a square root, so GPU and CPU agree within a few ULP.
 */

import type { Camera } from "@web-falcor/falcor";
import { kBackgroundViewDepth } from "./DepthConversion.js";

/** Metric depth of background pixels and of hits beyond `maxRange` ("no return"): +inf, as DepthWrite's depthLinear. */
export const kBackgroundSensorDepth = kBackgroundViewDepth;
/** `maxRange` value that disables the range limit. */
export const kUnlimitedRange = 0;

/** Which metric depth the sensor reports. Values mirror DEPTH_SENSOR_MODE_* in DepthSensorMap.cs.slang. */
export enum DepthSensorMode {
    /** View depth (clip w), bit for bit the `viewDepth` input (DepthWrite `depthLinear`). */
    ViewDepth = 0,
    /** Euclidean distance from the eye to the hit along the pixel-centre ray. */
    RayDistance = 1,
}

/** How the visualisation maps metric depth to grey. Values mirror DEPTH_SENSOR_VIS_* in DepthSensorMap.cs.slang. */
export enum DepthSensorVisualization {
    /** Linear in depth between visNear (white) and visFar (black). */
    Linear = 0,
    /** Linear in log(depth): equal depth ratios get equal grey steps, which keeps near detail at a large far range. */
    Log = 1,
    /** Linear in 1 / depth (disparity-like): 1 at visNear, 0 at visFar. */
    InverseDepth = 2,
}

/** The terms of the camera projection that give the view ray of a pixel (float32 values, as uploaded). */
export interface PixelRayProjection {
    /** projMat[0][0] = 1 / (aspect tan(fovY / 2)). */
    readonly scaleX: number;
    /** projMat[1][1] = 1 / tan(fovY / 2). */
    readonly scaleY: number;
    /** projMat[0][2]: twice the horizontal jitter in NDC units (0 without jitter). */
    readonly offsetX: number;
    /** projMat[1][2]: minus twice the vertical jitter in NDC units (0 without jitter). */
    readonly offsetY: number;
}

/** The view-ray terms of `camera`'s current projection, jitter included. */
export function pixelRayProjectionFromCamera(camera: Camera): PixelRayProjection {
    const projection = camera.getProjMatrix();
    return {
        scaleX: Math.fround(projection.get(0, 0)),
        scaleY: Math.fround(projection.get(1, 1)),
        offsetX: Math.fround(projection.get(0, 2)),
        offsetY: Math.fround(projection.get(1, 2)),
    };
}

/**
 * Ray distance per unit of view depth through the centre of pixel (x, y) of a width x height frame (float32, >= 1).
 * NDC y points up while pixel rows go down, hence the sign flip.
 */
export function rayDistanceFactor(x: number, y: number, width: number, height: number, projection: PixelRayProjection): number {
    const ndcX = Math.fround(Math.fround(Math.fround(2 * Math.fround(x + 0.5)) / width) - 1);
    const ndcY = Math.fround(1 - Math.fround(Math.fround(2 * Math.fround(y + 0.5)) / height));
    const slopeX = Math.fround(Math.fround(ndcX + projection.offsetX) / projection.scaleX);
    const slopeY = Math.fround(Math.fround(ndcY + projection.offsetY) / projection.scaleY);
    const squaredLength = Math.fround(Math.fround(Math.fround(slopeX * slopeX) + Math.fround(slopeY * slopeY)) + 1);
    return Math.fround(Math.sqrt(squaredLength));
}

/**
 * One sensor pixel from the view depth: background (+inf) when the view depth is not finite or not positive (the
 * DepthWrite background rule) or when the reported value exceeds a positive `maxRange`; otherwise the view depth
 * unchanged (ViewDepth) or view depth x `rayFactor` (RayDistance).
 */
export function resolveSensorDepth(viewDepth: number, rayFactor: number, mode: DepthSensorMode, maxRange: number): number {
    if (!Number.isFinite(viewDepth) || !(viewDepth > 0)) return kBackgroundSensorDepth;
    const depth = mode === DepthSensorMode.RayDistance ? Math.fround(viewDepth * rayFactor) : viewDepth;
    // The shader compares against the float32 value of maxRange.
    if (maxRange > kUnlimitedRange && depth > Math.fround(maxRange)) return kBackgroundSensorDepth;
    return depth;
}

/**
 * Grey level in [0, 1] of the visualisation for a finite sensor depth: 1 at `near` and closer, 0 at `far` and beyond.
 * Background has no grey level; the pass writes it as transparent black. Computed in float64: the visualisation is
 * quantised to 8 bits, so the GPU agrees within one step.
 */
export function visualizationLevel(depth: number, mapping: DepthSensorVisualization, near: number, far: number): number {
    let level: number;
    switch (mapping) {
        case DepthSensorVisualization.Linear:
            level = 1 - (depth - near) / (far - near);
            break;
        case DepthSensorVisualization.Log:
            level = 1 - Math.log(depth / near) / Math.log(far / near);
            break;
        case DepthSensorVisualization.InverseDepth:
            level = (1 / depth - 1 / far) / (1 / near - 1 / far);
            break;
    }
    return Math.min(Math.max(level, 0), 1);
}
