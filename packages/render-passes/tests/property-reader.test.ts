/** PropertyReader: validated, atomic property updates for render passes (read everything, then assign). */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { PropertyReader, enumNames } from "../src/Utils/PropertyReader.js";

enum Edge {
    Black,
    Clamp,
    Mirror,
}

const kPass = "ExamplePass";

describe("PropertyReader", () => {
    it("returns the current value for absent properties and the incoming value otherwise", () => {
        const reader = new PropertyReader(kPass, new Properties({ amount: 0.25, enabled: false, edge: "Mirror", pivot: [0.2, 0.8] }));
        expect(reader.number("amount", 1, 0, 1)).toBe(0.25);
        expect(reader.number("gain", 0.5, 0, 2)).toBe(0.5);
        expect(reader.integer("count", 3, 1, 8)).toBe(3);
        expect(reader.boolean("enabled", true)).toBe(false);
        expect(reader.enumeration("edge", Edge.Black, Edge)).toBe(Edge.Mirror);
        expect(reader.vector2("pivot", [0.5, 0.5], 0, 1)).toEqual([0.2, 0.8]);
        expect(() => reader.rejectUnknown()).not.toThrow();
    });

    it("reads three-component values such as linear colours and directions", () => {
        const reader = new PropertyReader(kPass, new Properties({ tint: [1, 0.5, 0.25] }));
        expect(reader.vector3("tint", [0, 0, 0], 0, 1)).toEqual([1, 0.5, 0.25]);
        expect(reader.vector3("axis", [0, 1, 0], -1, 1)).toEqual([0, 1, 0]);
        expect(() => new PropertyReader(kPass, new Properties({ tint: [1, 0.5] })).vector3("tint", [0, 0, 0], 0, 1)).toThrow(
            "ExamplePass: property 'tint' must be three finite numbers, each in [0, 1], got [1,0.5]",
        );
        expect(() => new PropertyReader(kPass, new Properties({ tint: [1, 2, 0] })).vector3("tint", [0, 0, 0], 0, 1)).toThrow(
            /three finite numbers/,
        );
    });

    it("names the pass, the property and the accepted range when a value is invalid", () => {
        expect(() => new PropertyReader(kPass, new Properties({ amount: 2 })).number("amount", 1, 0, 1)).toThrow(
            "ExamplePass: property 'amount' must be a finite number in [0, 1], got 2",
        );
        expect(() => new PropertyReader(kPass, new Properties({ count: 2.5 })).integer("count", 1, 1, 8)).toThrow(/an integer in \[1, 8\]/);
        expect(() => new PropertyReader(kPass, new Properties({ enabled: 1 })).boolean("enabled", true)).toThrow(/true or false/);
        expect(() => new PropertyReader(kPass, new Properties({ pivot: [0.5] })).vector2("pivot", [0, 0], 0, 1)).toThrow(
            /two finite numbers/,
        );
    });

    it("reads three-component vectors and bounded number lists", () => {
        const reader = new PropertyReader(kPass, new Properties({ position: [1, 2, 3], angles: [10, 0, -10] }));
        expect(reader.vector3("position", [0, 0, 0], -100, 100)).toEqual([1, 2, 3]);
        expect(reader.vector3("forward", [0, 0, -1], -1, 1)).toEqual([0, 0, -1]);
        expect(reader.numberList("angles", [], -90, 90, 1, 4)).toEqual([10, 0, -10]);
        expect(() => new PropertyReader(kPass, new Properties({ position: [1, 2] })).vector3("position", [0, 0, 0], -1, 1)).toThrow(
            /three finite numbers/,
        );
        expect(() => new PropertyReader(kPass, new Properties({ angles: [] })).numberList("angles", [0], -90, 90, 1, 4)).toThrow(
            /1 to 4 finite numbers, each in \[-90, 90\]/,
        );
        expect(() => new PropertyReader(kPass, new Properties({ angles: [100] })).numberList("angles", [0], -90, 90, 1, 4)).toThrow(
            /got \[100\]/,
        );
    });

    it("reads enums by member name only, so scripts stay readable", () => {
        expect(() => new PropertyReader(kPass, new Properties({ edge: 2 })).enumeration("edge", Edge.Black, Edge)).toThrow(
            /one of Black, Clamp, Mirror/,
        );
        expect(() => new PropertyReader(kPass, new Properties({ edge: "Wrap" })).enumeration("edge", Edge.Black, Edge)).toThrow(
            /got "Wrap"/,
        );
        expect(enumNames(Edge)).toEqual(["Black", "Clamp", "Mirror"]);
    });

    it("rejects properties that no read asked for, so a misspelt name cannot be ignored", () => {
        const reader = new PropertyReader(kPass, new Properties({ amount: 0.5, amonut: 0.7 }));
        reader.number("amount", 1, 0, 1);
        expect(() => reader.rejectUnknown()).toThrow("ExamplePass: unknown property 'amonut' (known: amount)");
    });

    it("parses structured values with a caller-supplied parser and names the property when it throws", () => {
        const parseLabels = (value: unknown): string[] => {
            if (!Array.isArray(value) || !value.every((entry) => typeof entry === "string")) throw new Error("expected a list of strings");
            return value as string[];
        };
        const reader = new PropertyReader(kPass, new Properties({ labels: ["face", "hair"] }));
        expect(reader.structured("labels", [], parseLabels)).toEqual(["face", "hair"]);
        expect(reader.structured("absent", ["kept"], parseLabels)).toEqual(["kept"]);
        expect(() => new PropertyReader(kPass, new Properties({ labels: [1] })).structured("labels", [], parseLabels)).toThrow(
            "ExamplePass: property 'labels' is invalid: expected a list of strings",
        );
    });
});
