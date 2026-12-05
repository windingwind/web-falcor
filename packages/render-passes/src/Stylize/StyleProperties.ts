/**
 * Property-reading helpers of the stylization passes (A221): name-valued enumerations over string lists and validated
 * colour-stop / colour lists, for use with PropertyReader.
 */

import type { NamedEnum, PropertyReader } from "../Utils/PropertyReader.js";
import { parseColour } from "./StyleCommon.js";

/** Magnitude bound for properties that have no natural limit (rejects NaN, infinities and absurd values only). */
export const kUnbounded = 1e6;

/** Name -> index map of an ordered list of names (the shape `PropertyReader.enumeration` expects). */
export function nameEnum(names: readonly string[]): NamedEnum<number> {
    return Object.fromEntries(names.map((name, index) => [name, index]));
}

/** Reads a property whose value is one of `names`, by name; returns the name. */
export function readName(reader: PropertyReader, key: string, current: string, names: readonly string[]): string {
    return names[reader.enumeration(key, names.indexOf(current), nameEnum(names))]!;
}

/** A colour: "#RRGGBB" / "RRGGBB" (sRGB) or an [r, g, b] triple of finite numbers (linear). Throws otherwise. */
export function checkColour(colour: unknown): string | number[] {
    if (Array.isArray(colour)) {
        if (colour.length !== 3 || !colour.every((c) => typeof c === "number" && Number.isFinite(c))) {
            throw new Error(`colour ${JSON.stringify(colour)} must be three finite numbers`);
        }
        return [...(colour as number[])];
    }
    if (typeof colour !== "string") throw new Error(`colour ${JSON.stringify(colour)} must be "#RRGGBB" or [r, g, b]`);
    parseColour(colour);
    return colour;
}

/**
 * Parser for `PropertyReader.structured`: a list of [position, colour] stops with `minCount` to `maxCount` entries
 * and non-decreasing positions. `what` names the position in messages (e.g. "distance").
 */
export function stopListParser(minCount: number, maxCount: number, what: string): (value: unknown) => [number, string | number[]][] {
    return (value) => {
        if (!Array.isArray(value) || value.length < minCount || value.length > maxCount) {
            throw new Error(`expected ${minCount} to ${maxCount} [${what}, colour] stops`);
        }
        const stops = value.map((stop, index): [number, string | number[]] => {
            if (!Array.isArray(stop) || stop.length !== 2 || typeof stop[0] !== "number" || !Number.isFinite(stop[0])) {
                throw new Error(`stop ${index} must be [${what}, colour] with a finite ${what}`);
            }
            return [stop[0], checkColour(stop[1])];
        });
        for (let i = 1; i < stops.length; i++) {
            if (!(stops[i]![0] >= stops[i - 1]![0])) throw new Error(`stop ${what}s must ascend`);
        }
        return stops;
    };
}

/** Parser for `PropertyReader.structured`: `minCount` to `maxCount` colours. */
export function colourListParser(minCount: number, maxCount: number): (value: unknown) => (string | number[])[] {
    return (value) => {
        if (!Array.isArray(value) || value.length < minCount || value.length > maxCount) {
            throw new Error(`expected ${minCount} to ${maxCount} colours`);
        }
        return value.map(checkColour);
    };
}
