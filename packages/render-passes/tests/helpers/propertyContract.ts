/**
 * Shared property contract for render passes (A221, ARCH_CONFORMANCE_AUDIT R3): `describePropertyContract(type, nonDefault)`
 * registers the CPU tests every pass must satisfy. Use it from a pass's test file; it needs no GPU (stub device).
 *   1. unknown property keys are rejected on construction and on setProperties() ("unknown property '<name>'");
 *   2. a failed update leaves the previous state untouched, including when valid values come alongside the bad key;
 *   3. constructing with options equals constructing with defaults then setProperties(options);
 *   4. getProperties() round-trips: createPass(getProperties()) and setProperties(getProperties()) are fixpoints;
 *   5. an invalid value (wrong type) is rejected with the property name and leaves state untouched.
 */

import { describe, expect, it } from "vitest";
import { Properties, createPass, type Device, type PropertyValue } from "@web-falcor/falcor";
import "../../src/index.js";

export const kStubDevice = { createSampler: () => ({}) } as unknown as Device;

type PropertyRecord = Record<string, PropertyValue>;

const json = (pass: ReturnType<typeof createPass>): PropertyRecord => pass.getProperties().toJSON() as PropertyRecord;

export interface PropertyContractOptions {
    /** Properties whose value type is irrelevant to the wrong-type check (e.g. free-form objects). */
    readonly anyTyped?: readonly string[];
    /** Device stub for passes that create GPU objects at construction. */
    readonly device?: Device;
}

export function describePropertyContract(type: string, nonDefault: PropertyRecord, options: PropertyContractOptions = {}): void {
    const device = options.device ?? kStubDevice;
    const make = (props: PropertyRecord = {}) => createPass(device, type, new Properties(props));
    describe(`${type} property contract`, () => {
        it("rejects unknown property keys on construction and setProperties()", () => {
            expect(() => make({ __bogus__: 1 })).toThrow(/unknown property '__bogus__'/i);
            expect(() => make().setProperties(new Properties({ __bogus__: 1 }))).toThrow(/unknown property '__bogus__'/i);
        });

        it("keeps the previous state when an update throws", () => {
            const pass = make(nonDefault);
            const before = json(pass);
            expect(() => pass.setProperties(new Properties({ ...nonDefault, __bogus__: true }))).toThrow(/unknown property '__bogus__'/i);
            expect(json(pass)).toEqual(before);
        });

        it("construction with options equals defaults plus setProperties(options)", () => {
            const constructed = make(nonDefault);
            const updated = make();
            updated.setProperties(new Properties(nonDefault));
            expect(json(updated)).toEqual(json(constructed));
        });

        it("getProperties() round-trips through createPass and setProperties()", () => {
            const first = json(make(nonDefault));
            expect(json(make(first))).toEqual(first);
            const target = make();
            target.setProperties(new Properties(first));
            expect(json(target)).toEqual(first);
        });

        it("rejects a value of the wrong type, naming the property, and keeps state", () => {
            const pass = make(nonDefault);
            const before = json(pass);
            for (const [name, value] of Object.entries(nonDefault)) {
                if (options.anyTyped?.includes(name)) continue;
                const wrong: PropertyValue = typeof value === "string" ? 12345 : typeof value === "boolean" ? "no" : "not-a-number";
                expect(() => pass.setProperties(new Properties({ [name]: wrong })), `${type}.${name}`).toThrow(new RegExp(name));
                expect(json(pass), `${type}.${name} state after a rejected value`).toEqual(before);
            }
        });
    });
}
