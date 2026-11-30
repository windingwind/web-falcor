/**
 * Readback for the glTF importer suites with the invalid-pixel assert (gate audit 2026-11-30, D93; widened after X02's
 * negative L.specular): every output must be finite, and radiance/colour outputs must also be >= 0. Faults like X02's
 * then fail the suites instead of reaching certification.
 *
 * The split is by graph output channel name (the part after the pass id):
 *  - radiance / colour / albedo, finite and >= 0: {@link kRadianceChannels};
 *  - signed or other data, finite only: everything else (posW, normW, faceNormalW, tangentW, viewW, mvec, depth,
 *    linearZ, specRough, vbuffer, signed AOVs).
 */
import type { Device, RenderGraph, Texture } from "@web-falcor/falcor";
import { read as readUnchecked } from "./stylize-helpers.js";

/** Output channels that carry radiance, colour or albedo. */
export const kRadianceChannels: ReadonlySet<string> = new Set(["color", "diffuse", "specular", "emissive", "emission", "dst", "diffuseOpacity", "visibility"]);

/** Reads a texture and fails on any non-finite value, and on any negative value when `radiance` is set (required, so
 *  no caller skips the radiance check by default). */
export async function read(device: Device, texture: Texture, radiance: boolean): Promise<Float32Array> {
    const data = await readUnchecked(device, texture);
    let nonFinite = 0,
        negative = 0,
        first = -1;
    for (let i = 0; i < data.length; i++) {
        const value = data[i]!;
        const bad = !Number.isFinite(value) ? (nonFinite++, true) : radiance && value < 0 ? (negative++, true) : false;
        if (bad && first < 0) first = i;
    }
    if (nonFinite + negative > 0) {
        const name = (texture as { name?: string }).name ?? "texture";
        throw new Error(`invalid output in ${name}: ${nonFinite} non-finite, ${negative} negative values; first at float ${first} (pixel ${Math.floor(first / 4)})`);
    }
    return data;
}

/** Reads graph output `name` ("Pass.channel") with the radiance or finite-only check its channel calls for. */
export function readOutput(device: Device, graph: RenderGraph, name: string): Promise<Float32Array> {
    const texture = graph.getOutput(name);
    if (!texture) throw new Error(`no output ${name}`);
    return read(device, texture, kRadianceChannels.has(name.slice(name.lastIndexOf(".") + 1)));
}
