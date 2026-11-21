/**
 * SparkRibbonTrails model on the CPU: trail settings, the exposed interval and its samples, the collision search
 * against an analytic floor, ember cooling and the coverage normalisation of the exposure integral. Read as usage
 * examples of SparkRibbonTrailsModel.ts.
 */

import { Properties } from "@web-falcor/falcor";
import { describe, expect, it } from "vitest";
import {
    PropertyReader,
    emberFade,
    findCollisionAge,
    kDefaultSparkTrail,
    kRefineIterations,
    kTrailProfileDiscArea,
    kTrailProfileStripWidth,
    readSparkTrailSettings,
    sparkTrailProperties,
    trailInterval,
    trailNormalisation,
    trailSampleAges,
    type SparkTrailSettings,
} from "../src/index.js";

function trailOf(properties: Record<string, unknown>): SparkTrailSettings {
    const reader = new PropertyReader("SparkRibbonTrails", new Properties(properties as never));
    const settings = readSparkTrailSettings(reader, kDefaultSparkTrail);
    reader.rejectUnknown();
    return settings;
}

describe("SparkRibbonTrails settings", () => {
    it("round-trips through its properties and rejects out-of-range values", () => {
        const settings = trailOf({ shutter: 0.05, trailSamples: 24, collide: false, emberColour: [1, 0.5, 0] });
        expect(trailOf(sparkTrailProperties(settings))).toEqual(settings);
        expect(() => trailOf({ trailSamples: 1 })).toThrow(/'trailSamples' must be an integer in \[2, 64\]/);
        expect(() => trailOf({ collide: 1 })).toThrow(/'collide' must be true or false/);
        expect(() => trailOf({ shutter: 2 })).toThrow(/'shutter'/);
    });
});

describe("SparkRibbonTrails trail", () => {
    it("exposes [age - shutter, age], clipped at the birth and at the collision", () => {
        expect(trailInterval(1, 0.1, null)).toEqual([0.9, 1]);
        expect(trailInterval(0.04, 0.1, null)).toEqual([0, 0.04]);
        expect(trailInterval(1, 0.1, 0.95)).toEqual([0.9, 0.95]);
        // Collided before the exposure started: only the ember is left.
        expect(trailInterval(1, 0.1, 0.5)).toBeNull();
        // Shutter 0: a still spark at its current age.
        expect(trailInterval(1, 0, null)).toEqual([1, 1]);
        expect(trailSampleAges(0.5, 1, 3)).toEqual([0.5, 0.75, 1]);
    });

    it("spreads exactly a still spark's coverage over a uniform trail", () => {
        // A uniform trail of length L: coverage per unit length x L x normalisation, integrated over the disc caps and
        // the strip of the profile, equals the still disc's pi R^2 / 3.
        const radius = 1.5;
        for (const length of [0, 3, 40]) {
            const normalisation = trailNormalisation(radius, length);
            const deposited = normalisation * (kTrailProfileDiscArea * radius * radius + kTrailProfileStripWidth * radius * length);
            expect(deposited).toBeCloseTo(kTrailProfileDiscArea * radius * radius, 12);
        }
    });
});

describe("SparkRibbonTrails collision", () => {
    it("finds the impact of a falling spark on a floor within the bisection resolution", () => {
        // A spark falling from height 1 at 2 m/s under gravity 9.81: depth behind the floor = -(height).
        const height = (age: number): number => 1 - 2 * age - 0.5 * 9.81 * age * age;
        const exact = (-2 + Math.sqrt(4 + 2 * 9.81)) / 9.81;
        const steps = 32;
        const age = 1;
        const found = findCollisionAge(age, steps, 0.5, (sampleAge) => -height(sampleAge));
        expect(found).not.toBeNull();
        expect(Math.abs(found! - exact)).toBeLessThanOrEqual(age / steps / 2 ** kRefineIterations);
        // Before the impact there is none; a thin thickness skips samples that are already deep behind the floor.
        expect(findCollisionAge(0.2, steps, 0.5, (sampleAge) => -height(sampleAge))).toBeNull();
        expect(findCollisionAge(age, 2, 0.01, (sampleAge) => -height(sampleAge))).toBeNull();
    });

    it("cools embers quadratically and removes them after their lifetime", () => {
        expect(emberFade(0, 0.6)).toBe(1);
        expect(emberFade(0.3, 0.6)).toBeCloseTo(0.25, 12);
        expect(emberFade(0.6, 0.6)).toBe(0);
        expect(emberFade(-0.1, 0.6)).toBe(0);
    });
});
