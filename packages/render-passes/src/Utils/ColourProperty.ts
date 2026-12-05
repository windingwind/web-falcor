/**
 * Validators for colour-valued and index-or-name properties that are kept in the form they were given (so that
 * getProperties() reports them unchanged). Used with PropertyReader.structured().
 */

/** Largest magnitude accepted for a free numeric property; non-finite values are rejected before this applies. */
export const kFreeNumberLimit = 1e15;

/** "#RRGGBB" / "RRGGBB" (sRGB) or three finite numbers (linear RGB); returns a copy of the value as given. */
export function parseColourProperty(value: unknown): string | number[] {
    if (typeof value === "string") {
        if (!/^#?[0-9a-fA-F]{6}$/.test(value)) throw new Error(`expected "#RRGGBB" or [r, g, b], got ${JSON.stringify(value)}`);
        return value;
    }
    if (Array.isArray(value) && value.length === 3 && value.every((c) => typeof c === "number" && Number.isFinite(c))) return [...(value as number[])];
    throw new Error(`expected "#RRGGBB" or three finite numbers, got ${JSON.stringify(value)}`);
}

/** A member of `names`, given by name or by integer index; returns the value as given. */
export function parseNameOrIndex(value: unknown, names: readonly string[]): string | number {
    if (typeof value === "string" && names.includes(value)) return value;
    if (typeof value === "number" && Number.isInteger(value) && value >= 0 && value < names.length) return value;
    throw new Error(`expected one of ${names.join(", ")} (or its index), got ${JSON.stringify(value)}`);
}
