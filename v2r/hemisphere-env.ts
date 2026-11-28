/** Two-colour hemisphere environment for env:world (color = sky above the horizon, groundColor = below). */

/** Lat-long size: 128 rows keep the bilinear seam at the horizon about 1.4 deg wide; the order-2 SH lighting sees a step. */
export const kHemisphereSize = { width: 8, height: 128 } as const;

/** RGBA32F lat-long image (Falcor's world_to_latlong_map: v < 0.5 is above the horizon, +y up). */
export function hemisphereImage(sky: readonly number[], ground: readonly number[]): { width: number; height: number; data: Float32Array } {
    const { width, height } = kHemisphereSize;
    const data = new Float32Array(width * height * 4);
    for (let row = 0; row < height; row++) {
        const c = row < height / 2 ? sky : ground;
        for (let x = 0; x < width; x++) data.set([c[0]!, c[1]!, c[2]!, 1], (row * width + x) * 4);
    }
    return { width, height, data };
}
