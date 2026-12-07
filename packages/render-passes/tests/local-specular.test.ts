/** A385 (D143 Option 1): LocalSpecular render-graph pass property validation and reflection contract. */
import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";

const make = (props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, "LocalSpecular", new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON() as Record<string, unknown>;

describe("LocalSpecular contract (A385)", () => {
    it("exposes expected defaults and round-trips valid updates", () => {
        const pass = make();
        expect(json(pass)).toEqual({
            raysPerPixel: 4,
            minRoughness: 0.1,
            maxRoughness: 1.0,
            resolve: true,
            resolveRadius: 2,
            bounceShading: true,
            analyticLights: true,
            emissive: true,
            requirePrefiltered: false,
            seed: 0,
        });
        pass.setProperties(new Properties({
            raysPerPixel: 8,
            minRoughness: 0.2,
            maxRoughness: 0.85,
            resolve: false,
            resolveRadius: 4,
            bounceShading: false,
            seed: 42,
        }));
        expect(json(pass)).toMatchObject({
            raysPerPixel: 8,
            minRoughness: 0.2,
            maxRoughness: 0.85,
            resolve: false,
            resolveRadius: 4,
            bounceShading: false,
            seed: 42,
        });
    });

    it("rejects unknown or out-of-range properties atomically without mutating state", () => {
        const pass = make({ raysPerPixel: 6, minRoughness: 0.15, maxRoughness: 0.9 });
        const before = json(pass);
        const badUpdates: Record<string, PropertyValue>[] = [
            { unknownKey: 1 },
            { raysPerPixel: 0 },
            { raysPerPixel: 33 },
            { raysPerPixel: 2.5 },
            { minRoughness: -0.1 },
            { maxRoughness: 1.1 },
            { minRoughness: 0.95 }, // > current maxRoughness 0.9
            { minRoughness: 0.8, maxRoughness: 0.2 },
            { resolveRadius: 0 },
            { resolveRadius: 7 },
            { resolve: "yes" as unknown as PropertyValue },
            { bounceShading: 1 as unknown as PropertyValue },
        ];
        for (const bad of badUpdates) {
            expect(() => pass.setProperties(new Properties(bad)), JSON.stringify(bad)).toThrow();
            expect(json(pass)).toEqual(before);
        }
    });

    it("reflects required vbuffer/localSpecular and optional composition edges", () => {
        const pass = make();
        const refl = pass.reflect({ defaultTexDims: [256, 256], defaultTexFormat: 0 });
        expect(refl.getField("vbuffer")).toBeDefined();
        expect(refl.getField("skyBounce")).toBeDefined();
        expect(refl.getField("color")).toBeDefined();
        expect(refl.getField("ssrReflection")).toBeDefined();
        expect(refl.getField("localSpecular")).toBeDefined();
        expect(refl.getField("dst")).toBeDefined();
        expect(refl.getField("reflection")).toBeDefined();
    });
});
