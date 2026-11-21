/** WorldShockwave settings and its shell as a function of explicit time, driven by a ShotTimeline as in a clip. */
import { describe, expect, it } from "vitest";
import { Properties, ShotTimeline } from "@web-falcor/falcor";
import {
    integrateShockwave,
    shellCrossings,
    shockwaveIsVisible,
    shockwaveRadius,
    shockwaveState,
} from "../src/WorldDistortion/ShockwaveShell.js";
import type { WorldVector3 } from "../src/WorldDistortion/WorldDistortion.js";
import {
    kDefaultWorldShockwaveSettings,
    readWorldShockwaveSettings,
    worldShockwaveProperties,
    type WorldShockwaveSettings,
} from "../src/WorldDistortion/WorldShockwaveSettings.js";

function settingsWith(update: Record<string, unknown>): WorldShockwaveSettings {
    return readWorldShockwaveSettings(new Properties(update as never), kDefaultWorldShockwaveSettings);
}

describe("WorldShockwave settings", () => {
    it("round-trips every property", () => {
        const settings = settingsWith({ center: [1, 0, -2], startTime: 0.5, ringColour: [2, 1, 0.5], attenuation: 0.3, stepCount: 8 });
        expect(readWorldShockwaveSettings(worldShockwaveProperties(settings), kDefaultWorldShockwaveSettings)).toEqual(settings);
    });

    it("rejects a whole update when any value is invalid", () => {
        const invalidUpdates: Record<string, unknown>[] = [
            { speed: 0 },
            { thickness: -1 },
            { maxRadius: 0 },
            { strength: 0.1 },
            { falloff: -1 },
            { ringColour: [1, 1] },
            { ringColour: [-1, 0, 0] },
            { center: [0, Number.POSITIVE_INFINITY, 0] },
            { attenuation: 17 },
            { radius: 2 },
            // A valid value next to an invalid one is not applied either.
            { speed: 3, thickness: 0 },
        ];
        for (const update of invalidUpdates) expect(() => settingsWith(update), JSON.stringify(update)).toThrow(/WorldShockwave/);
    });
});

describe("WorldShockwave shell", () => {
    it("grows at its speed from the start time and fades out by maxRadius", () => {
        const wave = settingsWith({ startTime: 1, speed: 4, maxRadius: 10, falloff: 2 });
        expect(shockwaveRadius(wave, 1)).toBe(0);
        expect(shockwaveRadius(wave, 2.25)).toBe(5);
        expect(shockwaveState(wave, 0.5).active).toBe(false);
        expect(shockwaveState(wave, 2.25)).toEqual({ active: true, radius: 5, fade: 0.25 });
        expect(shockwaveState(wave, 3.5).active).toBe(false);
        expect(shockwaveState(wave, 3.5).fade).toBe(0);
    });

    it("follows a shot timeline's presentation time", () => {
        // An event at frame 12 of a 24 fps shot: the shell starts there and is 3 units wide one second later.
        const timeline = new ShotTimeline({ frameRate: 24, seed: 3 });
        const wave = settingsWith({ startTime: timeline.sample(12).presentationTime, speed: 1.5, maxRadius: 20 });
        expect(shockwaveState(wave, timeline.sample(11).presentationTime).active).toBe(false);
        expect(shockwaveState(wave, timeline.sample(12).presentationTime).radius).toBe(0);
        expect(shockwaveState(wave, timeline.sample(36).presentationTime).radius).toBeCloseTo(1.5, 12);
        // Sampling the frames out of order gives the same shells: there is no state to replay.
        const forward = [20, 30, 40].map((frame) => shockwaveState(wave, timeline.sample(frame).presentationTime));
        const backward = [40, 30, 20].map((frame) => shockwaveState(wave, timeline.sample(frame).presentationTime)).reverse();
        expect(backward).toEqual(forward);
    });

    it("is invisible without an effect, before its start and after its fade", () => {
        expect(shockwaveIsVisible(settingsWith({ time: 1 }))).toBe(true);
        expect(shockwaveIsVisible(settingsWith({ time: 1, strength: 0 }))).toBe(false);
        expect(shockwaveIsVisible(settingsWith({ time: 1, strength: 0, ringColour: [1, 0, 0] }))).toBe(true);
        expect(shockwaveIsVisible(settingsWith({ time: -0.1 }))).toBe(false);
        expect(shockwaveIsVisible(settingsWith({ time: 3 }))).toBe(false);
    });

    it("crosses the shell twice through its interior and once along a tangent", () => {
        // Radius 2, thickness 0.4 around (0, 0, -10), seen from the origin.
        const wave = settingsWith({ center: [0, 0, -10], speed: 2, time: 1, thickness: 0.4, maxRadius: 10 });
        const forward: WorldVector3 = [0, 0, -1];
        const { front, back } = shellCrossings(wave, [0, 0, 0], forward);
        expect(front.enter).toBeCloseTo(7.8, 12);
        expect(front.exit).toBeCloseTo(8.2, 12);
        expect(back.enter).toBeCloseTo(11.8, 12);
        expect(back.exit).toBeCloseTo(12.2, 12);
        // A ray passing 2.1 units from the centre misses the inner sphere and crosses the shell once.
        const offAxis = Math.hypot(2.1, 10);
        const grazing = shellCrossings(wave, [0, 0, 0], [2.1 / offAxis, 0, -10 / offAxis]);
        expect(grazing.back.exit).toBe(grazing.back.enter);
        expect(grazing.front.exit).toBeGreaterThan(grazing.front.enter);
    });

    it("counts a radial crossing as unit density and stops at the visible surface", () => {
        const wave = settingsWith({ center: [0, 0, -10], speed: 2, time: 1, thickness: 0.4, maxRadius: 10, stepCount: 64 });
        const forward: WorldVector3 = [0, 0, -1];
        // Both crossings of the centre ray are radial: density 2 (midpoint rule, 64 steps).
        expect(integrateShockwave(wave, [0, 0, 0], forward, Infinity).density).toBeCloseTo(2, 3);
        // A wall at distance 10 hides the back crossing, one at 5 the whole shell.
        expect(integrateShockwave(wave, [0, 0, 0], forward, 10).density).toBeCloseTo(1, 3);
        expect(integrateShockwave(wave, [0, 0, 0], forward, 5).length).toBe(0);
        // On the axis the radial gradient points along the ray: there is nothing to deflect.
        expect(Math.hypot(...integrateShockwave(wave, [0, 0, 0], forward, Infinity).deflection)).toBeLessThan(1e-15);
    });
});
