/** env:world two-colour hemisphere (color = sky, groundColor = ground): validation, interplay with hdri, the image. */
import { describe, expect, it } from "vitest";
import { evaluateLighting, LightingInputError, type Light } from "../scene-light-program.js";
import { hemisphereImage, kHemisphereSize } from "../hemisphere-env.js";
import { kHdriPresetIds } from "../hdri-presets.js";

const baseline: Light[] = [
    { id: "env:world", type: "environment", unit: "multiplier", name: "Environment", enabled: true, present: true, intensity: 1, rotationDeg: [0, 0, 0] },
];
const env = (edits: unknown[]) => evaluateLighting(baseline, edits).lights.find((light) => light.id === "env:world")!;
const set = (patch: object) => ({ op: "set_light", light_id: "env:world", patch });
const sky = [0.4, 0.55, 0.9];
const ground = [0.35, 0.28, 0.2];

describe("two-colour hemisphere environment", () => {
    it("is absent unless groundColor is set", () => {
        expect("groundColor" in env([set({ color: sky, intensity: 0.5 })])).toBe(false);
    });

    it("keeps sky and ground and survives later patches", () => {
        const row = env([set({ color: sky, groundColor: ground }), set({ intensity: 2, rotationDeg: [0, 40, 0] })]);
        expect(row).toMatchObject({ color: sky, groundColor: ground, intensity: 2, present: true });
        expect(env([set({ color: sky }), set({ groundColor: ground })]).groundColor).toEqual(ground);
    });

    it("needs a sky colour and excludes hdri", () => {
        expect(() => env([set({ groundColor: ground })])).toThrow(/needs a sky color/);
        expect(() => env([set({ color: sky, groundColor: [2, 0, 0] })])).toThrow(LightingInputError);
        const preset = kHdriPresetIds[0];
        if (preset) {
            expect(() => env([set({ color: sky, groundColor: ground, hdri: preset })])).toThrow(/mutually exclusive/);
            expect(env([set({ color: sky, groundColor: ground }), set({ hdri: preset })]).groundColor).toBeUndefined();
        }
        expect(() => evaluateLighting([...baseline, { id: "scene:0", type: "point", unit: "cd", name: "P", enabled: true, intensity: 1, position: [0, 1, 0], color: [1, 1, 1] }],
            [{ op: "set_light", light_id: "scene:0", patch: { groundColor: ground } }])).toThrow(/unsupported field/);
    });

    it("builds sky rows above the horizon and ground rows below", () => {
        const image = hemisphereImage(sky, ground);
        expect(image).toMatchObject(kHemisphereSize);
        const px = (row: number, x = 0) => Array.from(image.data.slice((row * image.width + x) * 4, (row * image.width + x) * 4 + 4));
        expect(px(0)).toEqual([...sky.map(Math.fround), 1]);
        expect(px(image.height / 2 - 1, image.width - 1)).toEqual([...sky.map(Math.fround), 1]);
        expect(px(image.height / 2)).toEqual([...ground.map(Math.fround), 1]);
        expect(px(image.height - 1)).toEqual([...ground.map(Math.fround), 1]);
    });
});
