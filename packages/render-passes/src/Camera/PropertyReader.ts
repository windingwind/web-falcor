/**
 * Validated property reads shared by the camera passes (ApertureBokeh, SpatialFocusField).
 *
 * Every read checks one incoming value against its range and throws an Error naming the pass and the property, so a
 * pass can read and validate a whole update before it assigns anything (atomic updates). Absent properties keep the
 * current value; enums are read by member name so graph scripts stay readable.
 */

import type { Properties } from "@web-falcor/falcor";

/** Reads one Properties update for one pass; see the file comment for the contract. */
export class PropertyReader {
    constructor(
        private readonly mPassName: string,
        private readonly mProperties: Properties,
    ) {}

    /** Throws for names the pass does not know: a misspelt property would otherwise be ignored silently. */
    rejectUnknown(known: readonly string[]): void {
        for (const [name] of this.mProperties.entries()) {
            if (!known.includes(name)) this.fail(`unknown property '${name}' (known: ${known.join(", ")})`);
        }
    }

    /** A finite number in [minimum, maximum]. */
    number(name: string, current: number, minimum: number, maximum: number): number {
        const value = this.mProperties.get(name, current);
        if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
            this.fail(`'${name}' must be a number in [${minimum}, ${maximum}], got ${JSON.stringify(value)}`);
        }
        return value;
    }

    /** An integer in [minimum, maximum]. */
    integer(name: string, current: number, minimum: number, maximum: number): number {
        const value = this.number(name, current, minimum, maximum);
        if (!Number.isInteger(value)) this.fail(`'${name}' must be an integer, got ${value}`);
        return value;
    }

    boolean(name: string, current: boolean): boolean {
        const value = this.mProperties.get(name, current);
        if (typeof value !== "boolean") this.fail(`'${name}' must be true or false, got ${JSON.stringify(value)}`);
        return value;
    }

    /** Two finite numbers, each in [minimum, maximum]. */
    pair(name: string, current: readonly [number, number], minimum: number, maximum: number): [number, number] {
        const value = this.mProperties.get(name, [...current]);
        const valid =
            Array.isArray(value) &&
            value.length === 2 &&
            value.every(
                (component) => typeof component === "number" && Number.isFinite(component) && component >= minimum && component <= maximum,
            );
        if (!valid) this.fail(`'${name}' must be two numbers in [${minimum}, ${maximum}], got ${JSON.stringify(value)}`);
        return [value[0] as number, value[1] as number];
    }

    /** An enum member given by name (`names` is the TypeScript enum object). */
    enumeration<Value extends number>(name: string, names: Record<string, string | number>, current: Value): Value {
        const value = this.mProperties.getOpt(name);
        if (value === undefined) return current;
        const resolved = typeof value === "string" && Object.hasOwn(names, value) ? names[value] : undefined;
        if (typeof resolved !== "number") {
            const members = Object.keys(names).filter((key) => Number.isNaN(Number(key)));
            this.fail(`'${name}' must be one of ${members.join(", ")}, got ${JSON.stringify(value)}`);
        }
        return resolved as Value;
    }

    private fail(message: string): never {
        throw new Error(`${this.mPassName}: ${message}`);
    }
}
