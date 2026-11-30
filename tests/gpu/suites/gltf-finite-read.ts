/**
 * Readback for the glTF importer suites with the "no non-finite pixels" assert (gate audit 2026-11-30, D93): any NaN or
 * infinity in a read output fails the test, so faults like X02's env NaN surface in the suites, not in certification.
 */
import type { Device, Texture } from "@web-falcor/falcor";
import { read as readUnchecked } from "./stylize-helpers.js";

export async function read(device: Device, texture: Texture): Promise<Float32Array> {
    const data = await readUnchecked(device, texture);
    let bad = 0,
        first = -1;
    for (let i = 0; i < data.length; i++)
        if (!Number.isFinite(data[i]!)) {
            if (first < 0) first = i;
            bad++;
        }
    if (bad > 0) throw new Error(`non-finite output in ${(texture as { name?: string }).name ?? "texture"}: ${bad} values, first at float ${first} (pixel ${Math.floor(first / 4)})`);
    return data;
}
