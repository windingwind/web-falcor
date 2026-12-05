/** A221 review fix B7: LightCookiePattern size is an exact integer in [1, 4096] and a size change recompiles the graph. */
import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";

const make = (props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, "LightCookiePattern", new Properties(props));
const size = (pass: ReturnType<typeof make>) => (pass.getProperties().toJSON() as Record<string, unknown>).size;

describe("LightCookiePattern size (B7)", () => {
    it("accepts both integer endpoints", () => {
        expect(size(make({ size: 1 }))).toBe(1);
        expect(size(make({ size: 4096 }))).toBe(4096);
    });

    it("rejects 0, 4097, fractions and non-finite values instead of rounding", () => {
        for (const bad of [0, 4097, 64.4, 0.5, 4096.5, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
            expect(() => make({ size: bad }), String(bad)).toThrow(/size/);
        }
    });

    it("a rejected update leaves size unchanged", () => {
        const pass = make({ size: 128 });
        expect(() => pass.setProperties(new Properties({ size: 4097 }))).toThrow(/size/);
        expect(size(pass)).toBe(128);
    });

    it("requests a recompile only when size changes", () => {
        const pass = make({ size: 128 });
        pass.recompileRequested = false;
        pass.setProperties(new Properties({ size: 128, seed: 7 }));
        expect(pass.recompileRequested).toBe(false);
        pass.setProperties(new Properties({ size: 256 }));
        expect(pass.recompileRequested).toBe(true);
        expect(size(pass)).toBe(256);
    });
});
