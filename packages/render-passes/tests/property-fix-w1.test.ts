/**
 * A221 review fix w1: FXAA `iterations` and GaussianBlur `kernelWidth` accept what the frozen v1 agent cards advertise
 * (FXAA int [1, 24], GaussianBlur int incl. fractions that `bind_parameters` supplies), with main's rounding/clamping.
 */

import { describe, expect, it } from "vitest";
import { Properties, createPass } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";
import { fxaaSearchSteps } from "../src/FXAA/FXAA.js";

const make = (type: string, props: Record<string, number> = {}) => createPass(kStubDevice, type, new Properties(props));
const prop = (type: string, name: string, props: Record<string, number>): unknown => make(type, props).getProperties().toJSON()[name];

describe("FXAA iterations (card int [1, 24])", () => {
    it("accepts every integer 1..24 and every fraction in range, on construction and setProperties", () => {
        for (const v of [1, 1.4, 1.6, 12, 12.5, 13, 18, 23.6, 24]) {
            expect(prop("FXAA", "iterations", { iterations: v }), `ctor ${v}`).toBe(v);
            const pass = make("FXAA");
            pass.setProperties(new Properties({ iterations: v }));
            expect(pass.getProperties().toJSON().iterations, `set ${v}`).toBe(v);
        }
    });

    it("round-trips getProperties for fractional and clamped values", () => {
        for (const v of [1.4, 13, 24]) {
            const first = make("FXAA", { iterations: v }).getProperties().toJSON();
            expect(make("FXAA", first as Record<string, number>).getProperties().toJSON()).toEqual(first);
        }
    });

    it("renders with main's clamp: round, then 1..12 (13..24 render as 12)", () => {
        for (let v = 13; v <= 24; v++) expect(fxaaSearchSteps(v)).toBe(12);
        expect(fxaaSearchSteps(12.4)).toBe(12);
        expect(fxaaSearchSteps(1.4)).toBe(1);
        expect(fxaaSearchSteps(1.6)).toBe(2);
        expect(fxaaSearchSteps(23.6)).toBe(12);
        expect(fxaaSearchSteps(2.5)).toBe(3);
        // out-of-card values were clamped (not rejected) on main
        expect(fxaaSearchSteps(0)).toBe(1);
        expect(fxaaSearchSteps(25)).toBe(12);
    });

    it("still rejects non-finite and non-numeric values and keeps state", () => {
        const pass = make("FXAA", { iterations: 6 });
        for (const bad of [NaN, Infinity, -Infinity, "6" as unknown as number]) {
            expect(() => pass.setProperties(new Properties({ iterations: bad }))).toThrow(/iterations/);
        }
        expect(pass.getProperties().toJSON().iterations).toBe(6);
    });
});

describe("GaussianBlur kernelWidth (card int, fractions supplied by bind_parameters)", () => {
    it("rounds fractions like the Python setter (Math.round) and stores the integer", () => {
        const expected: Array<[number, number]> = [[1.4, 1], [1.6, 2], [98.6, 99], [99, 99], [1, 1], [255, 255], [0.5, 1], [4, 4], [2.5, 3]];
        for (const [given, stored] of expected) {
            expect(prop("GaussianBlur", "kernelWidth", { kernelWidth: given }), `ctor ${given}`).toBe(stored);
            const pass = make("GaussianBlur");
            pass.setProperties(new Properties({ kernelWidth: given }));
            expect(pass.getProperties().toJSON().kernelWidth, `set ${given}`).toBe(stored);
        }
    });

    it("round-trips after rounding", () => {
        const first = make("GaussianBlur", { kernelWidth: 98.6, sigma: 3 }).getProperties().toJSON();
        expect(make("GaussianBlur", first as Record<string, number>).getProperties().toJSON()).toEqual(first);
    });

    it("rejects values that do not round into [1, 255], non-finite values, and keeps state", () => {
        const pass = make("GaussianBlur", { kernelWidth: 7 });
        for (const bad of [0, 0.49, 255.5, 256, -3, NaN, Infinity]) {
            expect(() => pass.setProperties(new Properties({ kernelWidth: bad })), `${bad}`).toThrow(/kernelWidth/);
        }
        expect(pass.getProperties().toJSON().kernelWidth).toBe(7);
    });
});
