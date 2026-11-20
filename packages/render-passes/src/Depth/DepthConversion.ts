/**
 * Depth conversions of the DepthWrite pass, on the CPU: the reference that DepthWrite.cs.slang mirrors line for line,
 * and a usage example of the engine's depth conventions.
 *
 * Conventions (Camera.ts, Matrix.ts perspective(), GBufferRaster.ts):
 *  - view space is right-handed and the camera looks down -z; "view depth" d is the distance in front of the eye
 *    along the forward axis, d = -z_view = clip w (positive in front of the camera);
 *  - the projection is perspective(): NDC depth z = (m23 - m22 d) / d with m22 = far / (near - far) and
 *    m23 = -far near / (far - near), so z = 0 at the near plane and z = 1 at the far plane. This is standard Z, not
 *    reversed Z: nearer is smaller, raster passes test with Less, and depth buffers are cleared to 1;
 *  - the inverse is d = m23 / (z + m22).
 * All arithmetic runs in float32 (Math.fround after every operation) because the shader does; the GPU may fuse the
 * multiply-add and WGSL allows 2.5 ULP for a division, so GPU and CPU agree within a few ULP, not bit for bit.
 */

import type { Camera } from "@web-falcor/falcor";

/** NDC depth of background (miss) pixels: the far plane, the value GBufferRaster clears its depth buffer to. */
export const kBackgroundNdcDepth = 1;
/** View depth of background (miss) pixels: nothing in front of the camera along the ray. */
export const kBackgroundViewDepth = Number.POSITIVE_INFINITY;

/** The terms of the camera projection that map view depth to NDC depth (float32 values, as uploaded). */
export interface DepthProjection {
    /** projMat[2][2] = far / (near - far). */
    readonly depthScale: number;
    /** projMat[2][3] = -far near / (far - near). */
    readonly depthOffset: number;
    /** Near-plane distance; view depth of NDC depth 0. */
    readonly nearZ: number;
}

/** One resolved pixel: NDC depth (written to `depth` and `depthNdc`) and view depth (written to `depthLinear`). */
export interface ResolvedDepth {
    readonly ndcDepth: number;
    readonly viewDepth: number;
}

/** The background pixel: far-plane NDC depth and infinite view depth. */
export const kBackgroundDepth: ResolvedDepth = { ndcDepth: kBackgroundNdcDepth, viewDepth: kBackgroundViewDepth };

/** The projection terms of `camera` as the shader receives them. Jitter only moves x and y, so these ignore it. */
export function depthProjectionFromCamera(camera: Camera): DepthProjection {
    const projection = camera.getProjMatrix();
    return {
        depthScale: projection.get(2, 2),
        depthOffset: projection.get(2, 3),
        nearZ: Math.fround(camera.getNearPlane()),
    };
}

/** NDC depth of view depth `viewDepth` (float32): (m23 - m22 d) / d. */
export function ndcFromViewDepth(viewDepth: number, projection: DepthProjection): number {
    const numerator = Math.fround(projection.depthOffset - Math.fround(projection.depthScale * viewDepth));
    return Math.fround(numerator / viewDepth);
}

/** View depth of NDC depth `ndcDepth` (float32): m23 / (z + m22). */
export function viewDepthFromNdc(ndcDepth: number, projection: DepthProjection): number {
    return Math.fround(projection.depthOffset / Math.fround(ndcDepth + projection.depthScale));
}

/**
 * Fits a candidate into the depth range. NDC depth 1 or more (at or beyond the far plane, where the rasteriser clips)
 * is background. NDC depth below 0 (in front of the near plane) is clamped to the near plane, like a depth-clamping
 * rasteriser: the surface stays an occluder instead of vanishing. Everything else is returned unchanged.
 */
export function fitDepthRange(ndcDepth: number, viewDepth: number, projection: DepthProjection): ResolvedDepth {
    if (!(ndcDepth < kBackgroundNdcDepth)) return kBackgroundDepth;
    if (ndcDepth < 0) return { ndcDepth: 0, viewDepth: projection.nearZ };
    return { ndcDepth, viewDepth };
}

/**
 * Source LinearViewDepth. Values that are not finite or not positive are background; in range, the view depth is
 * passed through unchanged and the NDC depth is ndcFromViewDepth().
 */
export function resolveViewDepth(viewDepth: number, projection: DepthProjection): ResolvedDepth {
    if (!Number.isFinite(viewDepth) || !(viewDepth > 0)) return kBackgroundDepth;
    return fitDepthRange(ndcFromViewDepth(viewDepth, projection), viewDepth, projection);
}

/**
 * Source NdcDepth. Non-finite values are background; in range, the NDC depth is passed through unchanged and the view
 * depth is viewDepthFromNdc().
 */
export function resolveNdcDepth(ndcDepth: number, projection: DepthProjection): ResolvedDepth {
    if (!Number.isFinite(ndcDepth)) return kBackgroundDepth;
    return fitDepthRange(ndcDepth, viewDepthFromNdc(ndcDepth, projection), projection);
}

/**
 * Source VBuffer, after the hit position was projected to clip space: NDC depth = clip z / clip w and view depth =
 * clip w, which is what the rasteriser computes. Points behind the eye (w <= 0) are background.
 */
export function resolveClipPosition(clipZ: number, clipW: number, projection: DepthProjection): ResolvedDepth {
    if (!Number.isFinite(clipZ) || !Number.isFinite(clipW) || !(clipW > 0)) return kBackgroundDepth;
    return fitDepthRange(Math.fround(clipZ / clipW), clipW, projection);
}
