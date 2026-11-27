/** env:world hdri presets in the lighting program: validation, exclusivity with color, and no change without the field. */
import { describe, expect, it } from "vitest";
import { evaluateLighting, LightingInputError, type Light } from "../scene-light-program.js";
import { kHdriPresetIds, kHdriPresets } from "../hdri-presets.js";

const baseline: Light[] = [
    { id: "scene:0", type: "sun", unit: "lx", name: "Sun", enabled: true, castShadow: true, intensity: 3, color: [1, 1, 1], direction: [0, -1, 0], angularDiameterDeg: 0.53 },
    { id: "env:world", type: "environment", unit: "multiplier", name: "Environment", enabled: true, present: true, intensity: 1, rotationDeg: [0, 0, 0] },
];
const env = (edits: unknown[]) => evaluateLighting(baseline, edits).lights.find((light) => light.id === "env:world")!;
const set = (patch: object) => ({ op: "set_light", light_id: "env:world", patch });
const preset = kHdriPresetIds[0]!;

describe("hdri presets", () => {
    it("lists unique ids with SHA-256 and CC0 sources", () => {
        expect(kHdriPresets.length).toBeGreaterThan(0);
        expect(new Set(kHdriPresetIds).size).toBe(kHdriPresetIds.length);
        for (const entry of kHdriPresets) {
            expect(entry.sha256).toMatch(/^[0-9a-f]{64}$/);
            expect(entry.file).toMatch(/^[A-Za-z0-9._-]+\.(hdr|exr)$/);
            expect(entry.sourceUrl).toMatch(/^https:\/\/dl\.polyhaven\.org\//);
            expect(entry.licence).toBe("CC0-1.0");
        }
    });

    it("leaves programs without hdri unchanged", () => {
        const row = env([set({ intensity: 0.5, rotationDeg: [0, 30, 0] })]);
        expect(row).toEqual({ ...baseline[1], intensity: 0.5, rotationDeg: [0, 30, 0] });
        expect("hdri" in row).toBe(false);
    });

    it("switches the source and keeps rotation and intensity edits", () => {
        const row = env([set({ hdri: preset, rotationDeg: [0, 90, 0] }), set({ intensity: 2 })]);
        expect(row).toMatchObject({ hdri: preset, present: true, intensity: 2, rotationDeg: [0, 90, 0] });
        expect(row.color).toBeUndefined();
        expect(evaluateLighting(baseline, [set({ hdri: preset })]).edited.get("env:world")).toEqual(new Set(["hdri"]));
    });

    it("makes hdri and color replace each other", () => {
        expect(env([set({ hdri: preset }), set({ color: [0.2, 0.3, 0.4] })])).toMatchObject({ color: [0.2, 0.3, 0.4] });
        expect(env([set({ hdri: preset }), set({ color: [0.2, 0.3, 0.4] })]).hdri).toBeUndefined();
        expect(env([set({ color: [0.2, 0.3, 0.4] }), set({ hdri: preset })]).color).toBeUndefined();
        expect(() => env([set({ color: [0.2, 0.3, 0.4], hdri: preset })])).toThrow(/mutually exclusive/);
    });

    it("enables a sourceless environment", () => {
        const empty = baseline.map((light) => (light.id === "env:world" ? { ...light, enabled: false, present: false } : light));
        const row = evaluateLighting(empty, [set({ hdri: preset }), { op: "enable_light", light_id: "env:world", enabled: true }]).lights.at(-1)!;
        expect(row).toMatchObject({ enabled: true, present: true, hdri: preset });
    });

    it("rejects unknown presets and hdri on other lights", () => {
        expect(() => env([set({ hdri: "no_such_preset" })])).toThrow(LightingInputError);
        expect(() => env([set({ hdri: 3 })])).toThrow(/preset HDRIs/);
        expect(() => evaluateLighting(baseline, [{ op: "set_light", light_id: "scene:0", patch: { hdri: preset } }])).toThrow(/unsupported field/);
    });
});
