/**
 * Zero-dependency PNG encoder/decoder (Node `node:zlib`) and OWN-output image statistics
 * for D146 project artifacts and the `look` tool.
 *
 * Standing rule (A432): NEVER compute comparison metrics (L1/PSNR/diff) against `refs/`.
 * Stats are strictly single-image summaries of the agent's own output.
 */
export { decodePngToRgba8, encodeRgbaFloatToPng, encodeRgba8ToPng, cropPng } from "./png-codec.mjs";

export interface OwnImageStats {
    readonly width: number;
    readonly height: number;
    readonly finite: boolean;
    readonly nonFiniteCount: number;
    readonly minRgb: readonly [number, number, number];
    readonly maxRgb: readonly [number, number, number];
    readonly meanRgb: readonly [number, number, number];
    readonly meanLuminance: number;
}

/** Computes single-image statistics for OWN rendered output only (never compares to refs/). */
export function computeOwnImageStats(
    rgba: Float32Array | Uint8Array,
    width: number,
    height: number,
): OwnImageStats {
    const scale = rgba instanceof Uint8Array ? 1 / 255 : 1;
    const pixelCount = Math.max(1, width * height);
    let nonFiniteCount = 0;
    let minR = Infinity, minG = Infinity, minB = Infinity;
    let maxR = -Infinity, maxG = -Infinity, maxB = -Infinity;
    let sumR = 0, sumG = 0, sumB = 0;
    let validPixels = 0;

    for (let i = 0; i < rgba.length; i += 4) {
        const r = rgba[i]! * scale;
        const g = rgba[i + 1]! * scale;
        const b = rgba[i + 2]! * scale;
        if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
            nonFiniteCount++;
            continue;
        }
        validPixels++;
        if (r < minR) minR = r;
        if (g < minG) minG = g;
        if (b < minB) minB = b;
        if (r > maxR) maxR = r;
        if (g > maxG) maxG = g;
        if (b > maxB) maxB = b;
        sumR += r;
        sumG += g;
        sumB += b;
    }

    const denom = Math.max(1, validPixels);
    const meanR = sumR / denom;
    const meanG = sumG / denom;
    const meanB = sumB / denom;
    const meanLuminance = 0.2126 * meanR + 0.7152 * meanG + 0.0722 * meanB;

    return {
        width,
        height,
        finite: nonFiniteCount === 0 && validPixels === pixelCount,
        nonFiniteCount,
        minRgb: validPixels > 0 ? [minR, minG, minB] : [0, 0, 0],
        maxRgb: validPixels > 0 ? [maxR, maxG, maxB] : [0, 0, 0],
        meanRgb: [meanR, meanG, meanB],
        meanLuminance,
    };
}
