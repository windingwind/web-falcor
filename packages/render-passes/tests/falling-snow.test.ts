/** FallingSnow model: settings validation and the closed-form flake motion (the CPU reference of the kernel). */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../src/Utils/PropertyReader.js";
import {
    SnowSkyOcclusion,
    fallingSnowProperties,
    flakeCount,
    flakeDisplacement,
    flakeState,
    flakeTraits,
    kDefaultFallingSnow,
    kMaximumFlakeCount,
    kProfileDiscArea,
    kProfileStripWidth,
    peakWeight,
    readFallingSnowSettings,
    snowBasis,
    spriteProfile,
    type FallingSnowSettings,
} from "../src/Layers/FallingSnowModel.js";

/** Reads `properties` on top of the defaults, as the pass does. */
function settingsOf(properties: Record<string, unknown>): FallingSnowSettings {
    const reader = new PropertyReader("FallingSnow", new Properties(properties as never));
    const settings = readFallingSnowSettings(reader, kDefaultFallingSnow);
    reader.rejectUnknown();
    return settings;
}

const kCamera: Vector3 = [1.5, 2, -3];
const kFlakes = 200;

describe("FallingSnow settings", () => {
    it("round-trips every property with the enum by name", () => {
        const settings = settingsOf({ density: 0.5, wind: [1, 0, -2], colour: [1, 0.9, 0.8], skyOcclusion: "RayTraced", seed: 7 });
        expect(settings.skyOcclusion).toBe(SnowSkyOcclusion.RayTraced);
        const properties = fallingSnowProperties(settings);
        expect(properties["skyOcclusion"]).toBe("RayTraced");
        expect(settingsOf(properties)).toEqual(settings);
    });

    it("rejects out-of-range, misspelt and numeric-enum values", () => {
        expect(() => settingsOf({ time: -1 })).toThrow(/time/);
        expect(() => settingsOf({ seed: 1.5 })).toThrow(/seed/);
        expect(() => settingsOf({ opacity: 1.5 })).toThrow(/opacity/);
        expect(() => settingsOf({ wind: [1, 0] })).toThrow(/wind/);
        expect(() => settingsOf({ colour: [1, 0, Number.NaN] })).toThrow(/colour/);
        expect(() => settingsOf({ skyOcclusion: 1 })).toThrow(/skyOcclusion/);
        expect(() => settingsOf({ upAxis: [0, 0, 0] })).toThrow(/upAxis/);
        expect(() => settingsOf({ count: 100 })).toThrow(/unknown property 'count'/);
    });

    it("bounds the flake count through density x volumeSize^3", () => {
        expect(flakeCount(settingsOf({ density: 0.2, volumeSize: 20 }))).toBe(1600);
        expect(flakeCount(settingsOf({ density: 0 }))).toBe(0);
        expect(() => settingsOf({ density: 200, volumeSize: 20 })).toThrow(new RegExp(`at most ${kMaximumFlakeCount}`));
    });
});

describe("FallingSnow flake motion", () => {
    const calm = settingsOf({ wind: [1.5, 0, -0.5], gust: [0, 0, 0], flutterAmplitude: 0, fallSpeedVariation: 0, fallSpeed: 0.8 });
    const basis = snowBasis(calm);

    it("moves every flake by (wind - up x fallSpeed) x dt without gust and flutter", () => {
        for (let index = 0; index < kFlakes; index++) {
            const traits = flakeTraits(calm, index);
            const before = flakeDisplacement(calm, basis, traits, 2);
            const after = flakeDisplacement(calm, basis, traits, 2.75);
            expect(after[0] - before[0]).toBeCloseTo(1.5 * 0.75, 12);
            expect(after[1] - before[1]).toBeCloseTo(-0.8 * 0.75, 12);
            expect(after[2] - before[2]).toBeCloseTo(-0.5 * 0.75, 12);
        }
    });

    it("integrates the gust velocity gust x sin(2 pi f t) in closed form", () => {
        const gusty = settingsOf({ gust: [2, 0, 1], gustFrequency: 0.3, flutterAmplitude: 0, fallSpeed: 0 });
        const traits = flakeTraits(gusty, 3);
        const step = 1e-5;
        for (const time of [0.1, 1.7, 4.2]) {
            const ahead = flakeDisplacement(gusty, basis, traits, time + step);
            const behind = flakeDisplacement(gusty, basis, traits, time - step);
            const velocity = Math.sin(2 * Math.PI * 0.3 * time);
            expect((ahead[0] - behind[0]) / (2 * step)).toBeCloseTo(2 * velocity, 6);
            expect((ahead[2] - behind[2]) / (2 * step)).toBeCloseTo(velocity, 6);
        }
    });

    it("keeps the flutter horizontal and within the per-flake radius", () => {
        const fluttering = settingsOf({ flutterAmplitude: 0.2, fallSpeed: 0 });
        for (let index = 0; index < kFlakes; index++) {
            const traits = flakeTraits(fluttering, index);
            expect(traits.flutterAmplitude).toBeGreaterThanOrEqual(0.1);
            expect(traits.flutterAmplitude).toBeLessThanOrEqual(0.2);
            const offset = flakeDisplacement(fluttering, basis, traits, 0.37 * index);
            expect(offset[1]).toBeCloseTo(0, 12);
            expect(Math.hypot(...offset)).toBeCloseTo(traits.flutterAmplitude, 12);
        }
    });

    it("draws sizes log-uniformly within sizeVariation octaves of flakeSize", () => {
        const sized = settingsOf({ flakeSize: 0.01, sizeVariation: 1.5 });
        let meanOctave = 0;
        for (let index = 0; index < 4000; index++) {
            const octave = Math.log2(flakeTraits(sized, index).diameter / 0.01);
            expect(Math.abs(octave)).toBeLessThanOrEqual(1.5);
            meanOctave += octave / 4000;
        }
        expect(Math.abs(meanOctave)).toBeLessThan(0.05);
    });

    it("wraps flakes into the camera's cube without moving them in world space", () => {
        const edge = calm.volumeSize;
        const moved: Vector3 = [kCamera[0] + 3.3, kCamera[1] - 7.1, kCamera[2] + 12.9];
        for (let index = 0; index < kFlakes; index++) {
            const here = flakeState(calm, basis, kCamera, index).head;
            const there = flakeState(calm, basis, moved, index).head;
            for (let axis = 0; axis < 3; axis++) {
                expect(Math.abs(here[axis]! - kCamera[axis]!)).toBeLessThanOrEqual(0.5 * edge);
                const tiles = (there[axis]! - here[axis]!) / edge;
                expect(tiles).toBeCloseTo(Math.round(tiles), 9);
            }
        }
    });

    it("puts the streak tail where the flake was one shutter interval earlier", () => {
        const blurred = settingsOf({ shutter: 0.05, wind: [3, 0, 0], flutterAmplitude: 0, fallSpeedVariation: 0, fallSpeed: 1 });
        const state = flakeState(blurred, basis, kCamera, 11);
        expect(state.head[0] - state.tail[0]).toBeCloseTo(0.15, 12);
        expect(state.head[1] - state.tail[1]).toBeCloseTo(-0.05, 12);
    });
});

describe("FallingSnow sprite weights", () => {
    it("keeps a flake's coverage when defocus or motion widens its sprite", () => {
        const settings = settingsOf({ opacity: 0.6 });
        expect(peakWeight(settings, 1, 3, 3, 0)).toBeCloseTo(0.6, 12);
        // Coverage = peak x profile area: equal for the sharp disc, a defocused disc and a streak.
        const sharp = peakWeight(settings, 1, 3, 3, 0) * kProfileDiscArea * 9;
        const defocused = peakWeight(settings, 1, 3, 7, 0) * kProfileDiscArea * 49;
        const streak = peakWeight(settings, 1, 3, 3, 20) * (kProfileDiscArea * 9 + kProfileStripWidth * 3 * 20);
        expect(defocused).toBeCloseTo(sharp, 12);
        expect(streak).toBeCloseTo(sharp, 12);
    });

    it("uses the smooth profile (1 - s^2)^2", () => {
        expect(spriteProfile(0)).toBe(1);
        expect(spriteProfile(0.5)).toBeCloseTo(0.5625, 12);
        expect(spriteProfile(1)).toBe(0);
    });
});
