/**
 * Image measurements of the AnimeSky tests (anime-sky.gpu.test.ts), kept free of GPU objects so they read as plain
 * functions of an RGBA32Float frame and the pass's camera rays.
 *
 * Diagnostic frames use a black background and primary tone colours (lit green, shadow blue, rim red), so a pixel's
 * cloud opacity is r + g + b and its tone is the share of each channel.
 */

import { skyPixelDirection, skyPlanePoint, type AnimeSkySettings, type SkyCamera, type Vector2 } from "@web-falcor/render-passes";

/** Linear RGB triple. */
export type Rgb = [number, number, number];

/** Primary tone colours that make the tone of a diagnostic pixel readable from its channels. */
export const kDiagnosticTones = {
    litColour: [0, 1, 0],
    shadowColour: [0, 0, 1],
    rimColour: [1, 0, 0],
    silverLining: 0,
    gradientAmount: 0,
    sunGlow: 0,
} as const;

/** Rgb of pixel (x, y). */
export function rgbAt(frame: Float32Array, width: number, x: number, y: number): Rgb {
    const index = (y * width + x) * 4;
    return [frame[index]!, frame[index + 1]!, frame[index + 2]!];
}

/** Cloud opacity of a diagnostic pixel: its tones are convex blends of primaries over black, so r + g + b. */
export function diagnosticAlpha(frame: Float32Array, width: number, x: number, y: number): number {
    const [r, g, b] = rgbAt(frame, width, x, y);
    return r + g + b;
}

/**
 * The sky-plane footprint of pixel (x, y) as a 2 x 2 matrix: columns are the uv change to the next pixel right and
 * down, i.e. the Jacobian of uv with respect to pixel coordinates.
 */
export function pixelFootprint(settings: AnimeSkySettings, camera: SkyCamera, x: number, y: number, size: number): [Vector2, Vector2] {
    const centre = skyPlanePoint(settings, skyPixelDirection(camera, x, y, size, size));
    const right = skyPlanePoint(settings, skyPixelDirection(camera, x + 1, y, size, size));
    const down = skyPlanePoint(settings, skyPixelDirection(camera, x, y + 1, size, size));
    return [
        [right[0] - centre[0], right[1] - centre[1]],
        [down[0] - centre[0], down[1] - centre[1]],
    ];
}

/** Solves footprint * screen = planeVector for the screen vector (pixels) that moves uv by planeVector. */
export function screenVector(footprint: [Vector2, Vector2], planeVector: Vector2): Vector2 {
    const [[a, c], [b, d]] = footprint; // columns (a, c) and (b, d)
    const determinant = a * d - b * c;
    return [(d * planeVector[0] - b * planeVector[1]) / determinant, (-c * planeVector[0] + a * planeVector[1]) / determinant];
}

/** Edge pixels of a diagnostic frame, by tone, with how much each edge faces a sky-plane direction. */
export interface EdgeFacing {
    /** Cosines between the outward edge normal and the direction, at rim-toned pixels. */
    readonly rim: number[];
    /** The same at shadow-toned pixels on the silhouette edge. */
    readonly shadowEdge: number[];
}

/**
 * For every interior pixel on a cloud edge, the cosine between the outward normal of the opacity field (minus its
 * screen-space gradient) and the screen-space image of `planeDirection` (a sky-plane direction such as the projected
 * sun). By the chain rule, grad_screen(alpha) . J^-1 s = grad_uv(alpha) . s, so the sign is the sky-plane facing.
 */
export function measureEdgeFacing(
    frame: Float32Array,
    settings: AnimeSkySettings,
    camera: SkyCamera,
    size: number,
    planeDirection: Vector2,
): EdgeFacing {
    const rim: number[] = [];
    const shadowEdge: number[] = [];
    for (let y = 1; y < size - 1; y++) {
        for (let x = 1; x < size - 1; x++) {
            const alpha = diagnosticAlpha(frame, size, x, y);
            if (alpha < 0.05 || alpha > 0.95) continue;
            const gradientX = 0.5 * (diagnosticAlpha(frame, size, x + 1, y) - diagnosticAlpha(frame, size, x - 1, y));
            const gradientY = 0.5 * (diagnosticAlpha(frame, size, x, y + 1) - diagnosticAlpha(frame, size, x, y - 1));
            const sun = screenVector(pixelFootprint(settings, camera, x, y, size), planeDirection);
            const lengths = Math.hypot(gradientX, gradientY) * Math.hypot(sun[0], sun[1]);
            if (lengths === 0) continue;
            const facing = -(gradientX * sun[0] + gradientY * sun[1]) / lengths;
            const [red, , blue] = rgbAt(frame, size, x, y);
            if (red > 0.5 * alpha) rim.push(facing);
            else if (blue > 0.5 * alpha) shadowEdge.push(facing);
        }
    }
    return { rim, shadowEdge };
}

/**
 * Mean width of the silhouette transition in pixels: the partially covered pixels (opacity in (0.02, 0.98)) divided
 * by the silhouette length. The length comes from the crossings of the 0.5 level between horizontal or vertical
 * neighbours: a curve of length L crosses L (|cos| + |sin|) grid edges, 4 L / pi on average over directions.
 * `alphaAt` returns the opacity of pixel (x, y).
 */
export function transitionWidth(alphaAt: (x: number, y: number) => number, size: number): number {
    let partial = 0;
    let crossings = 0;
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const alpha = alphaAt(x, y);
            if (alpha > 0.02 && alpha < 0.98) partial++;
            if (x + 1 < size && alpha >= 0.5 !== alphaAt(x + 1, y) >= 0.5) crossings++;
            if (y + 1 < size && alpha >= 0.5 !== alphaAt(x, y + 1) >= 0.5) crossings++;
        }
    }
    const length = (Math.PI / 4) * crossings;
    return partial / Math.max(length, 1);
}

/** Mean of a list (NaN when empty). */
export function mean(values: readonly number[]): number {
    return values.reduce((sum, value) => sum + value, 0) / values.length;
}
