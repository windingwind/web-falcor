/**
 * SegmentationMap on the CPU: the ID encoding (0 = background, scene index + 1), the material-to-class lookup, the
 * seeded palette, and atomic property updates.
 */
import { describe, expect, it } from "vitest";
import { Properties, type Device } from "@web-falcor/falcor";
import {
    SegmentationMap,
    SegmentationVisualize,
    classOfMaterial,
    encodeSceneIndex,
    jenkinsHash,
    kBackgroundId,
    kMaxClassId,
    kMinPaletteLevel,
    kUnlabelledClass,
    paletteColour,
} from "../src/index.js";

/** The pass touches the device only in execute(); property handling needs none. */
const kNoDevice = {} as Device;

describe("SegmentationMap encoding", () => {
    it("keeps 0 for background and encodes scene indices as index + 1", () => {
        expect(kBackgroundId).toBe(0);
        expect(encodeSceneIndex(0)).toBe(1);
        expect(encodeSceneIndex(41)).toBe(42);
    });

    it("looks up the class of a material and leaves materials past the list unlabelled", () => {
        const materialClasses = [3, 3, 7];
        expect(classOfMaterial(0, materialClasses)).toBe(3);
        expect(classOfMaterial(2, materialClasses)).toBe(7);
        expect(classOfMaterial(3, materialClasses)).toBe(kUnlabelledClass);
        expect(classOfMaterial(0, [])).toBe(kUnlabelledClass);
        expect(kMaxClassId).toBe(kUnlabelledClass - 1);
    });
});

describe("SegmentationMap palette", () => {
    it("uses Falcor's Jenkins hash", () => {
        // Values of the uint32 formula in tests/gpu/suites/falcortest/utils-math.gpu.test.ts, which
        // FalcorTest.JenkinsHash_CompareToCPU checks against HashUtils.slang on the GPU.
        expect([0, 1, 2, 0xffffffff].map(jenkinsHash)).toEqual([0x6b4ed927, 0xb48681b6, 0xe267b84c, 0xfe64c182]);
    });

    it("draws background transparent black and every object opaque, away from black", () => {
        expect(paletteColour(kBackgroundId, 0)).toEqual([0, 0, 0, 0]);
        for (let id = 1; id <= 256; id++) {
            const [r, g, b, a] = paletteColour(id, 0);
            expect(a).toBe(255);
            for (const channel of [r, g, b]) {
                expect(channel).toBeGreaterThanOrEqual(kMinPaletteLevel);
                expect(channel).toBeLessThanOrEqual(255);
            }
        }
    });

    it("is a fixed function of ID and seed: neighbours differ, the seed changes the colours", () => {
        const colours = Array.from({ length: 64 }, (_, index) => paletteColour(index + 1, 0).join(","));
        expect(new Set(colours).size).toBe(colours.length);
        expect(paletteColour(5, 0)).toEqual(paletteColour(5, 0));
        expect(paletteColour(5, 1)).not.toEqual(paletteColour(5, 0));
    });
});

describe("SegmentationMap properties", () => {
    it("has documented defaults and round-trips every property", () => {
        const pass = new SegmentationMap(kNoDevice, new Properties({}));
        expect(pass.getProperties().toJSON()).toEqual({ materialClasses: [], visualize: "Instance", paletteSeed: 0 });
        const update = { materialClasses: [2, 1, 2], visualize: "Class", paletteSeed: 7 };
        pass.setProperties(new Properties(update));
        expect(pass.getProperties().toJSON()).toEqual(update);
        expect(pass.materialClasses).toEqual([2, 1, 2]);
        pass.setProperties(pass.getProperties());
        expect(pass.getProperties().toJSON()).toEqual(update);
        expect(SegmentationVisualize[SegmentationVisualize.Material]).toBe("Material");
    });

    it("rejects invalid updates atomically", () => {
        const pass = new SegmentationMap(kNoDevice, new Properties({ materialClasses: [4, 5], visualize: "Material" }));
        const before = pass.getProperties().toJSON();
        const invalidUpdates: Record<string, unknown>[] = [
            { materialClasses: [0] },
            { materialClasses: [1.5] },
            { materialClasses: [kUnlabelledClass] },
            { materialClasses: "1,2" },
            { visualize: "Depth" },
            { visualize: 0 },
            { paletteSeed: -1 },
            { paletteSeed: 0.5 },
            // A valid change in the same update must not be applied either.
            { materialClasses: [9], palette: "tab10" },
            { visualize: "Class", materialClasses: [1, -2] },
        ];
        for (const update of invalidUpdates) {
            expect(() => pass.setProperties(new Properties(update as never))).toThrow(/SegmentationMap/);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });
});
