/**
 * LitDustMotes model on the CPU: lighting settings, the Henyey-Greenstein phase (normalised, forward lobe), the spot
 * cone and inverse-square falloff of a light sample, tumbling glints and the mote radiance formula. Read as usage
 * examples of LitDustMotesModel.ts.
 */

import { Properties } from "@web-falcor/falcor";
import { describe, expect, it } from "vitest";
import {
    DustVisibility,
    PropertyReader,
    dustLightSample,
    dustLightingProperties,
    glintLobe,
    henyeyGreenstein,
    kDefaultDustLighting,
    moteRadiance,
    readDustLightingSettings,
    tumbleNormal,
    type DustLightingSettings,
    type Vector3,
} from "../src/index.js";

function lightingOf(properties: Record<string, unknown>): DustLightingSettings {
    const reader = new PropertyReader("LitDustMotes", new Properties(properties as never));
    const settings = readDustLightingSettings(reader, kDefaultDustLighting);
    reader.rejectUnknown();
    return settings;
}

describe("LitDustMotes settings", () => {
    it("reads visibility modes by name and round-trips through its properties", () => {
        const settings = lightingOf({ visibility: "ShadowMap", anisotropy: -0.3, ambient: [0, 0.1, 0.2] });
        expect(settings.visibility).toBe(DustVisibility.ShadowMap);
        expect(lightingOf(dustLightingProperties(settings))).toEqual(settings);
        expect(() => lightingOf({ visibility: "Shadows" })).toThrow(/one of None, ShadowMap, RayTraced/);
        expect(() => lightingOf({ anisotropy: 0.99 })).toThrow(/'anisotropy'/);
    });
});

describe("LitDustMotes lighting", () => {
    it("uses a normalised Henyey-Greenstein phase that scatters forward for g > 0", () => {
        // Integrate over the sphere: 2 pi * integral of phase(cos) d cos = 1.
        const steps = 20000;
        let integral = 0;
        for (let index = 0; index < steps; index++) {
            const cosine = -1 + (2 * (index + 0.5)) / steps;
            integral += henyeyGreenstein(cosine, 0.6) * (2 / steps);
        }
        expect(2 * Math.PI * integral).toBeCloseTo(1, 4);
        expect(henyeyGreenstein(1, 0.6)).toBeGreaterThan(henyeyGreenstein(-1, 0.6));
        expect(henyeyGreenstein(0.3, 0)).toBeCloseTo(1 / (4 * Math.PI), 12);
    });

    it("lights points inside a spot cone with the inverse-square falloff and nothing outside", () => {
        const spot = {
            kind: "point" as const,
            position: [0, 3, 0] as Vector3,
            direction: [0, -1, 0] as Vector3,
            intensity: [8, 8, 8] as Vector3,
            openingAngle: Math.PI / 6,
        };
        const below = dustLightSample([0, 1, 0], spot);
        expect(below.radiance[0]).toBeCloseTo(8 / 4, 12);
        expect(below.toLight).toEqual([0, 1, 0]);
        expect(dustLightSample([2, 1, 0], spot).radiance).toEqual([0, 0, 0]);
        const sun = dustLightSample([5, 5, 5], { kind: "directional", direction: [0, -2, 0], intensity: [3, 3, 3] });
        expect(sun.toLight).toEqual([-0, 1, -0]);
    });

    it("tumbles flakes over time and glints only when a face mirrors the light to the camera", () => {
        const normal = tumbleNormal(77, 1.5, 0.5);
        expect(Math.hypot(...normal)).toBeCloseTo(1, 12);
        expect(tumbleNormal(77, 1.5, 0.5)).toEqual(normal);
        expect(tumbleNormal(77, 1.9, 0.5)).not.toEqual(normal);
        // Camera looking down -z, light from +x: the mirror normal is the half vector (1, 0, 1) / sqrt(2).
        const view: Vector3 = [0, 0, -1];
        const toLight: Vector3 = [1, 0, 0];
        expect(glintLobe(view, toLight, [Math.SQRT1_2, 0, Math.SQRT1_2], 64)).toBeCloseTo(1, 12);
        expect(glintLobe(view, toLight, [0, 1, 0], 64)).toBe(0);
    });

    it("keeps only the ambient term in shadow", () => {
        const settings = lightingOf({ ambient: [0.1, 0.2, 0.3], albedo: [0.5, 0.5, 0.5], brightness: 2 });
        const light = { toLight: [0, 1, 0] as Vector3, radiance: [4, 4, 4] as Vector3 };
        const shadowed = moteRadiance(settings, 3, 1, [0, 0, -1], light, 0);
        [0.1, 0.2, 0.3].forEach((ambient, channel) => expect(shadowed[channel]).toBeCloseTo(2 * 0.5 * ambient, 12));
        const lit = moteRadiance(settings, 3, 1, [0, 0, -1], light, 1);
        expect(lit[0]).toBeGreaterThan(shadowed[0]);
    });
});
