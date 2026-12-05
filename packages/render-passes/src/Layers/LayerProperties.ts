/** Property parsing shared by the layer passes (ParticleLayer, RainLayer, VfxLayer, LensFlare), for PropertyReader.structured. */

/** A colour property: linear [r, g, b] or an sRGB "#RRGGBB" / "RRGGBB" string (see parseColour in Stylize/StyleCommon). */
export type ColourValue = number[] | string;

/** Validates a colour property and returns it in the form it was given (array copied); throws a plain Error naming the problem. */
export function parseColourProperty(value: unknown): ColourValue {
    if (typeof value === "string") {
        if (!/^#?[0-9a-fA-F]{6}$/.test(value)) throw new Error(`expected #RRGGBB or [r, g, b], got ${JSON.stringify(value)}`);
        return value;
    }
    if (Array.isArray(value) && value.length === 3 && value.every((c) => typeof c === "number" && Number.isFinite(c))) return [value[0], value[1], value[2]];
    throw new Error(`expected #RRGGBB or three finite numbers [r, g, b], got ${JSON.stringify(value)}`);
}
