/**
 * Validating reader for render-pass Properties, shared by passes that apply property updates atomically.
 *
 * Every read returns a checked value or throws an Error that names the pass, the property and the accepted range.
 * A pass reads all incoming values into locals first and assigns its members only afterwards, so an invalid update
 * leaves the previous state untouched. Absent properties keep their current value; unknown names are rejected so a
 * misspelt property cannot be silently ignored.
 */

import type { Properties } from "@web-falcor/falcor";

/** Two-component value, e.g. a position in UV units or a per-frame translation. */
export type Vector2 = [number, number];

/** Three-component value, e.g. a linear RGB colour or a direction. */
export type Vector3 = [number, number, number];

/** Numeric TypeScript enum object, e.g. `FeedbackEdge`; values are read and reported by member name. */
export type NamedEnum<Value extends number> = Readonly<Record<string, Value | string>>;

/** Reads and validates one batch of property updates for a pass. */
export class PropertyReader {
    private readonly mRequested = new Set<string>();

    constructor(
        private readonly mPassName: string,
        private readonly mProperties: Properties,
    ) {}

    /** A finite number in [minimum, maximum]. */
    number(name: string, current: number, minimum: number, maximum: number): number {
        const value = this.take(name);
        if (value === undefined) return current;
        if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
            throw this.invalid(name, `a finite number in [${minimum}, ${maximum}]`, value);
        }
        return value;
    }

    /** An integer in [minimum, maximum]. */
    integer(name: string, current: number, minimum: number, maximum: number): number {
        const value = this.take(name);
        if (value === undefined) return current;
        if (typeof value !== "number" || !Number.isInteger(value) || value < minimum || value > maximum) {
            throw this.invalid(name, `an integer in [${minimum}, ${maximum}]`, value);
        }
        return value;
    }

    /**
     * A finite number that is rounded to the nearest integer (Math.round) and must then lie in [minimum, maximum].
     * For `int` parameters that the agent harness (bind_parameters) supplies as floats such as 3.6: the frozen v1 pass cards
     * advertise them and the UI path rounds the same way (slider values are Math.round-ed), so the stored value is the rounded one
     * and getProperties() round-trips it exactly.
     * RULE (A232, follows the card contract, not whether a range is given): count- and budget-like card ints round (bounce budgets, sample counts,
     * sizes, iteration and frame counts); identifier-like ints (an index or an enum code such as lightIndex, sampleGenerator) use integer() because
     * rounding 3.6 would silently select another object. The strict ones are pinned in tests/v1-card-conformance.test.ts (kStrictIntegerIds).
     */
    roundedInteger(name: string, current: number, minimum: number, maximum: number): number {
        const value = this.take(name);
        if (value === undefined) return current;
        const rounded = typeof value === "number" && Number.isFinite(value) ? Math.round(value) : NaN;
        if (!(rounded >= minimum && rounded <= maximum)) {
            throw this.invalid(name, `a finite number that rounds to an integer in [${minimum}, ${maximum}]`, value);
        }
        return rounded === 0 ? 0 : rounded; // Math.round(-0.4) is -0
    }

    /** A boolean. */
    boolean(name: string, current: boolean): boolean {
        const value = this.take(name);
        if (value === undefined) return current;
        if (typeof value !== "boolean") throw this.invalid(name, "true or false", value);
        return value;
    }

    /** Three finite numbers, each in [minimum, maximum], e.g. a linear RGB colour or a direction. */
    vector3(name: string, current: Vector3, minimum: number, maximum: number): Vector3 {
        const value = this.take(name);
        if (value === undefined) return [current[0], current[1], current[2]];
        const valid =
            Array.isArray(value) &&
            value.length === 3 &&
            value.every(
                (component) => typeof component === "number" && Number.isFinite(component) && component >= minimum && component <= maximum,
            );
        if (!valid) throw this.invalid(name, `three finite numbers, each in [${minimum}, ${maximum}]`, value);
        return [value[0] as number, value[1] as number, value[2] as number];
    }

    /** A member of `names`, given by name (numeric values are rejected so scripts stay readable). */
    enumeration<Value extends number>(name: string, current: Value, names: NamedEnum<Value>): Value {
        const value = this.take(name);
        if (value === undefined) return current;
        const resolved = typeof value === "string" && Object.hasOwn(names, value) ? names[value] : undefined;
        if (typeof resolved !== "number") throw this.invalid(name, `one of ${enumNames(names).join(", ")}`, value);
        return resolved;
    }

    /** A pair of finite numbers, each in [minimum, maximum]. */
    vector2(name: string, current: Vector2, minimum: number, maximum: number): Vector2 {
        const value = this.take(name);
        if (value === undefined) return [current[0], current[1]];
        const valid =
            Array.isArray(value) &&
            value.length === 2 &&
            value.every(
                (component) => typeof component === "number" && Number.isFinite(component) && component >= minimum && component <= maximum,
            );
        if (!valid) throw this.invalid(name, `two finite numbers, each in [${minimum}, ${maximum}]`, value);
        return [value[0] as number, value[1] as number];
    }

    /**
     * A structured value (an object or list) checked by `parse`, which returns the parsed value or throws an Error
     * describing what is wrong; the reader prefixes that message with the pass and property name.
     */
    structured<Value>(name: string, current: Value, parse: (value: unknown) => Value): Value {
        const value = this.take(name);
        if (value === undefined) return current;
        try {
            return parse(value);
        } catch (error) {
            const reason = error instanceof Error ? error.message : String(error);
            throw new Error(`${this.mPassName}: property '${name}' is invalid: ${reason}`);
        }
    }

    /** A list of finite numbers, each in [minimum, maximum], with a length in [minimumLength, maximumLength]. */
    numberList(
        name: string,
        current: readonly number[],
        minimum: number,
        maximum: number,
        minimumLength: number,
        maximumLength: number,
    ): number[] {
        const value = this.take(name);
        if (value === undefined) return [...current];
        if (!isNumberList(value, minimum, maximum) || value.length < minimumLength || value.length > maximumLength) {
            throw this.invalid(name, `${minimumLength} to ${maximumLength} finite numbers, each in [${minimum}, ${maximum}]`, value);
        }
        return [...value];
    }

    /** Throws when the update holds a property that none of the reads asked for. */
    rejectUnknown(): void {
        for (const [name] of this.mProperties.entries()) {
            if (!this.mRequested.has(name)) {
                const known = [...this.mRequested].join(", ");
                throw new Error(`${this.mPassName}: unknown property '${name}' (known: ${known})`);
            }
        }
    }

    private take(name: string): unknown {
        this.mRequested.add(name);
        return this.mProperties.getOpt(name);
    }

    private invalid(name: string, expected: string, value: unknown): Error {
        return new Error(`${this.mPassName}: property '${name}' must be ${expected}, got ${JSON.stringify(value)}`);
    }
}

/** True for an array whose elements are all finite numbers in [minimum, maximum]. */
function isNumberList(value: unknown, minimum: number, maximum: number): value is number[] {
    return (
        Array.isArray(value) &&
        value.every((element) => typeof element === "number" && Number.isFinite(element) && element >= minimum && element <= maximum)
    );
}

/** Member names of a numeric enum (its object also maps values back to names). */
export function enumNames<Value extends number>(names: NamedEnum<Value>): string[] {
    return Object.keys(names).filter((key) => Number.isNaN(Number(key)));
}
