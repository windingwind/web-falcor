/** HairHighlights settings: validated, atomic property updates and the light the highlight reflects. */
import { describe, expect, it } from "vitest";
import { Properties, type PropertyValue } from "@web-falcor/falcor";
import {
    HairBandMode,
    HairLightSource,
    hairHighlightProperties,
    kDefaultHairHighlightSettings,
    readHairHighlightSettings,
    resolveHairLight,
    type HairHighlightSettings,
} from "../src/Stylize/HairHighlightSettings.js";
import { PropertyReader } from "../src/Utils/PropertyReader.js";

const kPass = "HairHighlights";

/** One property update as the pass applies it: read everything, reject unknown names, then return the new settings. */
function update(current: HairHighlightSettings, values: Record<string, PropertyValue>): HairHighlightSettings {
    const reader = new PropertyReader(kPass, new Properties(values));
    const settings = readHairHighlightSettings(reader, current);
    reader.rejectUnknown();
    return settings;
}

describe("HairHighlightSettings", () => {
    it("keeps every default for an empty update, and the property form round-trips", () => {
        expect(update(kDefaultHairHighlightSettings, {})).toEqual(kDefaultHairHighlightSettings);
        const properties = hairHighlightProperties(kDefaultHairHighlightSettings);
        expect(properties["bandMode"]).toBe("Continuous");
        expect(properties["lightSource"]).toBe("SceneKeyLight");
        expect(update(kDefaultHairHighlightSettings, properties)).toEqual(kDefaultHairHighlightSettings);
    });

    it("reads a painted, explicitly lit setup with enums given by name", () => {
        const painted = update(kDefaultHairHighlightSettings, {
            bandMode: "Painted",
            bandThreshold: 0.4,
            bandSoftness: 0,
            lightSource: "Explicit",
            lightDirection: [0, 2, 2],
            lightColor: [1, 0.9, 0.8],
            lightIntensity: 3,
            primaryShift: -0.3,
            secondaryTint: [0.5, 0.3, 0.2],
            seed: 1234,
        });
        expect(painted.bandMode).toBe(HairBandMode.Painted);
        expect(painted.lightSource).toBe(HairLightSource.Explicit);
        expect(painted.lightDirection).toEqual([0, 2, 2]);
        expect(painted.primaryShift).toBe(-0.3);
        // Untouched properties keep their current values.
        expect(painted.primaryExponent).toBe(kDefaultHairHighlightSettings.primaryExponent);
        expect(update(painted, hairHighlightProperties(painted))).toEqual(painted);
    });

    it("rejects out-of-range values, malformed vectors, numeric enums and unknown names", () => {
        const invalid: [Record<string, PropertyValue>, RegExp][] = [
            [{ strength: -1 }, /'strength' must be a finite number in \[0, 16\]/],
            [{ primaryExponent: 0 }, /'primaryExponent' must be a finite number in \[1, 4096\]/],
            [{ secondaryShift: 1.5 }, /'secondaryShift' must be a finite number in \[-1, 1\]/],
            [{ secondaryTint: [1, 2] }, /'secondaryTint' is invalid: must be three finite numbers/],
            [{ lightColor: [255, 0, 0] }, /'lightColor' is invalid: each component must be in \[0, 64\]/],
            [{ lightDirection: [0, 0, 0] }, /'lightDirection' is invalid: must have a non-zero length/],
            [{ seed: 1.5 }, /'seed' must be an integer/],
            [{ bandMode: 1 }, /'bandMode' must be one of Continuous, Painted/],
            [{ lightSource: "Sun" }, /'lightSource' must be one of SceneKeyLight, Explicit/],
            [{ shininess: 3 }, /unknown property 'shininess'/],
        ];
        for (const [values, message] of invalid) expect(() => update(kDefaultHairHighlightSettings, values)).toThrow(message);
    });

    it("applies nothing from an update with one invalid value", () => {
        let settings = kDefaultHairHighlightSettings;
        expect(() => {
            settings = update(settings, { strength: 2, primaryShift: 0.2, primaryExponent: -5 });
        }).toThrow(/primaryExponent/);
        expect(settings).toBe(kDefaultHairHighlightSettings);
    });
});

describe("resolveHairLight", () => {
    it("normalises an explicit direction and scales the colour by the intensity", () => {
        const settings = update(kDefaultHairHighlightSettings, {
            lightSource: "Explicit",
            lightDirection: [0, 3, 4],
            lightColor: [1, 0.5, 0.25],
            lightIntensity: 2,
        });
        const light = resolveHairLight(null, settings);
        expect(light.direction[0]).toBeCloseTo(0, 12);
        expect(light.direction[1]).toBeCloseTo(0.6, 12);
        expect(light.direction[2]).toBeCloseTo(0.8, 12);
        expect(light.radiance).toEqual([2, 1, 0.5]);
    });

    it("falls back to straight up for the scene key light when there is no scene", () => {
        expect(resolveHairLight(null, kDefaultHairHighlightSettings).direction).toEqual([0, 1, 0]);
    });
});
