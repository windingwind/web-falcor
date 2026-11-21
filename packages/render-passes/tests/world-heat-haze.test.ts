/** WorldHeatHaze settings and its host field mirror: validation, the hot region along a ray, and the advected noise. */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { heatHazeEnvelope, heatHazeNoise, heatHazeRegionInterval, integrateHeatHaze } from "../src/WorldDistortion/HeatHazeField.js";
import type { WorldVector3 } from "../src/WorldDistortion/WorldDistortion.js";
import {
    HeatHazeShape,
    kDefaultWorldHeatHazeSettings,
    readWorldHeatHazeSettings,
    worldHeatHazeProperties,
    type WorldHeatHazeSettings,
} from "../src/WorldDistortion/WorldHeatHazeSettings.js";

/** The defaults with some fields replaced, validated like a property update. */
function settingsWith(update: Record<string, unknown>): WorldHeatHazeSettings {
    return readWorldHeatHazeSettings(new Properties(update as never), kDefaultWorldHeatHazeSettings);
}

describe("WorldHeatHaze settings", () => {
    it("round-trips every property, enums by name", () => {
        const settings = settingsWith({ shape: "Ellipsoid", center: [1, 2, 3], flowVelocity: [0.5, 1, 0], stepCount: 24, time: 4.5 });
        const properties = worldHeatHazeProperties(settings);
        expect(properties.get("shape")).toBe("Ellipsoid");
        expect(readWorldHeatHazeSettings(properties, kDefaultWorldHeatHazeSettings)).toEqual(settings);
    });

    it("rejects a whole update when any value is invalid", () => {
        const invalidUpdates: Record<string, unknown>[] = [
            { strength: -1e-3 },
            { octaves: 0 },
            { octaves: 2.5 },
            { shape: "Sphere" },
            { shape: 1 },
            { halfExtent: [1, 0, 1] },
            { center: [0, 0] },
            { flowVelocity: [0, Number.NaN, 0] },
            { edgeSoftness: 0 },
            { stepCount: 0 },
            { maxOffset: 100 },
            { seed: -1 },
            { hazeStrength: 1 },
            // A valid value next to an invalid one is not applied either.
            { strength: 1e-3, verticalFade: 2 },
        ];
        for (const update of invalidUpdates) expect(() => settingsWith(update), JSON.stringify(update)).toThrow(/WorldHeatHaze/);
    });

    it("bounds the noise coordinates the region and the drift reach", () => {
        // 8 cells per unit at the finest octave, rising 1 unit/s x 1.5 (octave speed-up): about 5400 s fit in 2^16 cells.
        const base = { frequency: 4, octaves: 2, flowVelocity: [0, 1, 0] };
        expect(() => settingsWith({ ...base, time: 5000 })).not.toThrow();
        expect(() => settingsWith({ ...base, time: 6000 })).toThrow(/noise reaches coordinate/);
        expect(() => settingsWith({ ...base, flowVelocity: [0, 0, 0], time: 6000 })).not.toThrow();
    });
});

describe("WorldHeatHaze field mirror", () => {
    const field = settingsWith({ octaves: 3, time: 1.25, seed: 9 });

    it("has the analytic gradient of its own noise", () => {
        const kStep = 1e-5;
        for (const position of [
            [0.13, 0.4, -0.27],
            [-0.71, 0.05, 0.66],
            [0.537, 0.9, 0.31], // off the lattice: value noise is only C1 at cell faces
        ] as WorldVector3[]) {
            const { gradient } = heatHazeNoise(field, position);
            for (let axis = 0; axis < 3; axis++) {
                const ahead = [...position] as WorldVector3;
                const behind = [...position] as WorldVector3;
                ahead[axis] += kStep;
                behind[axis] -= kStep;
                const centralDifference = (heatHazeNoise(field, ahead).value - heatHazeNoise(field, behind).value) / (2 * kStep);
                expect(gradient[axis]).toBeCloseTo(centralDifference, 4);
            }
        }
    });

    it("drifts with the flow velocity at explicit time", () => {
        const single = settingsWith({ octaves: 1, flowVelocity: [0.2, 0.8, -0.1] });
        const later = { ...single, time: 2 };
        const position: WorldVector3 = [0.3, 0.6, 0.2];
        const upstream: WorldVector3 = [0.3 - 0.4, 0.6 - 1.6, 0.2 + 0.2];
        expect(heatHazeNoise(later, position).value).toBeCloseTo(heatHazeNoise(single, upstream).value, 12);
    });

    it("has an envelope that is 1 in the core and 0 outside the region", () => {
        const flat = settingsWith({ verticalFade: 0, halfExtent: [2, 1, 2], center: [0, 1, 0] });
        expect(heatHazeEnvelope(flat, [0, 1, 0])).toBe(1);
        expect(heatHazeEnvelope(flat, [2.01, 1, 0])).toBe(0);
        // A box corner is inside the box but outside the inscribed ellipsoid.
        const corner: WorldVector3 = [1.9, 1.9, 1.9];
        expect(heatHazeEnvelope(flat, corner)).toBeGreaterThan(0);
        expect(heatHazeEnvelope({ ...flat, shape: HeatHazeShape.Ellipsoid }, corner)).toBe(0);
        // The vertical fade thins the haze towards the top of the region.
        const faded = { ...flat, verticalFade: 0.75 };
        expect(heatHazeEnvelope(faded, [0, 0.2, 0])).toBeGreaterThan(heatHazeEnvelope(faded, [0, 1.6, 0]));
    });

    it("clips the ray to the region and to the visible surface", () => {
        const sphere = settingsWith({ shape: "Ellipsoid", center: [0, 0, -10], halfExtent: [2, 2, 2] });
        const box = settingsWith({ center: [0, 0, -10], halfExtent: [2, 2, 2] });
        const origin: WorldVector3 = [0, 0, 0];
        const forward: WorldVector3 = [0, 0, -1];
        expect(heatHazeRegionInterval(sphere, origin, forward)).toEqual({ enter: 8, exit: 12 });
        expect(heatHazeRegionInterval(box, origin, forward)).toEqual({ enter: 8, exit: 12 });
        expect(heatHazeRegionInterval(box, origin, [0, 1, 0])).toEqual({ enter: 0, exit: 0 });
        // Something at distance 5 hides the whole region; a surface inside it shortens the visible ray.
        expect(integrateHeatHaze(box, origin, forward, 5).length).toBe(0);
        expect(integrateHeatHaze(box, origin, forward, 9.5).length).toBe(1.5);
    });

    it("deflects the ray only across its direction", () => {
        const direction: WorldVector3 = [0.6, -0.1, -0.8];
        const norm = Math.hypot(...direction);
        const unit = direction.map((value) => value / norm) as WorldVector3;
        const sample = integrateHeatHaze(field, [-3, 0.6, 4], unit, Infinity);
        const along = sample.deflection.reduce((sum, value, axis) => sum + value * unit[axis]!, 0);
        expect(sample.length).toBeGreaterThan(0);
        expect(Math.hypot(...sample.deflection)).toBeGreaterThan(0);
        expect(Math.abs(along)).toBeLessThan(1e-15);
    });
});
