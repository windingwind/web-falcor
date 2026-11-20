/** EventCamera model: settings validation and the per-pixel event rule (the CPU reference of the kernel). */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { PropertyReader } from "../src/Utils/PropertyReader.js";
import {
    EventVisualBackground,
    eventCameraProperties,
    eventLogIntensity,
    eventThresholds,
    kDefaultEventCamera,
    kMinimumThresholdFactor,
    kNoEventTime,
    readEventCameraSettings,
    stepEventPixel,
    thresholdMismatchNormals,
    type EventCameraSettings,
    type EventPixelState,
} from "../src/Sensors/EventCameraModel.js";

/** Reads `properties` on top of the defaults, as the pass does. */
function settingsOf(properties: Record<string, unknown>): EventCameraSettings {
    const reader = new PropertyReader("EventCamera", new Properties(properties as never));
    const settings = readEventCameraSettings(reader, kDefaultEventCamera);
    reader.rejectUnknown();
    return settings;
}

const kNominal = { on: 0.2, off: 0.3 };

describe("EventCamera settings", () => {
    it("round-trips every property with the enum by name", () => {
        const settings = settingsOf({ contrastOn: 0.15, refractoryPeriod: 0.01, seed: 9, visualBackground: "Grey" });
        expect(settings.visualBackground).toBe(EventVisualBackground.Grey);
        const properties = eventCameraProperties(settings);
        expect(properties["visualBackground"]).toBe("Grey");
        expect(settingsOf(properties)).toEqual(settings);
    });

    it("rejects out-of-range, misspelt and numeric-enum values", () => {
        expect(() => settingsOf({ contrastOn: 0 })).toThrow(/contrastOn/);
        expect(() => settingsOf({ thresholdMismatch: 0.6 })).toThrow(/thresholdMismatch/);
        expect(() => settingsOf({ logEpsilon: 0 })).toThrow(/logEpsilon/);
        expect(() => settingsOf({ time: -1 })).toThrow(/time/);
        expect(() => settingsOf({ seed: 1.5 })).toThrow(/seed/);
        expect(() => settingsOf({ visualBackground: 1 })).toThrow(/visualBackground/);
        expect(() => settingsOf({ threshold: 0.2 })).toThrow(/unknown property 'threshold'/);
    });
});

describe("EventCamera log intensity and thresholds", () => {
    it("takes the log of eps plus Rec. 709 luminance and maps negative or NaN luminance to black", () => {
        expect(eventLogIntensity(0.5, 0.5, 0.5, 1e-3)).toBeCloseTo(Math.log(0.501), 12);
        expect(eventLogIntensity(-1, 0, 0, 1e-3)).toBe(Math.log(1e-3));
        expect(eventLogIntensity(Number.NaN, 0, 0, 1e-3)).toBe(Math.log(1e-3));
    });

    it("uses the nominal thresholds exactly without mismatch", () => {
        const settings = settingsOf({ contrastOn: 0.25, contrastOff: 0.4, thresholdMismatch: 0 });
        expect(eventThresholds(settings, 17, 3)).toEqual({ on: 0.25, off: 0.4 });
    });

    it("draws a fixed standard-normal mismatch per pixel and seed", () => {
        const samples: number[] = [];
        for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) samples.push(...thresholdMismatchNormals(5, x, y));
        const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;
        const variance = samples.reduce((sum, value) => sum + (value - mean) ** 2, 0) / samples.length;
        // 8192 samples: the standard error of the mean is about 0.011 and of the variance about 0.016.
        expect(Math.abs(mean)).toBeLessThan(0.05);
        expect(Math.abs(variance - 1)).toBeLessThan(0.07);
        expect(thresholdMismatchNormals(5, 10, 20)).toEqual(thresholdMismatchNormals(5, 10, 20));
        expect(thresholdMismatchNormals(6, 10, 20)).not.toEqual(thresholdMismatchNormals(5, 10, 20));
    });

    it("floors the threshold factor so no pixel gets a zero threshold", () => {
        const settings = settingsOf({ thresholdMismatch: 0.5, contrastOn: 1, contrastOff: 1 });
        let smallest = Infinity;
        for (let y = 0; y < 128; y++) {
            for (let x = 0; x < 128; x++) {
                const { on, off } = eventThresholds(settings, x, y);
                smallest = Math.min(smallest, on, off);
            }
        }
        expect(smallest).toBeGreaterThanOrEqual(kMinimumThresholdFactor);
    });
});

describe("EventCamera pixel rule", () => {
    const initial: EventPixelState = { reference: 0, polarity: 0, lastEventTime: kNoEventTime };

    it("initialises the reference on the first frame and emits nothing", () => {
        expect(stepEventPixel(null, 1.7, 0.5, kNominal, 0)).toEqual({
            onCount: 0,
            offCount: 0,
            state: { reference: 1.7, polarity: 0, lastEventTime: kNoEventTime },
        });
    });

    it("emits floor(dL / C) events and advances the reference by that multiple", () => {
        const on = stepEventPixel(initial, 0.65, 1, kNominal, 0);
        expect([on.onCount, on.offCount]).toEqual([3, 0]);
        expect(on.state.reference).toBeCloseTo(0.6, 12);
        expect(on.state.polarity).toBe(1);
        const off = stepEventPixel(initial, -0.65, 1, kNominal, 0);
        expect([off.onCount, off.offCount]).toEqual([0, 2]);
        expect(off.state.reference).toBeCloseTo(-0.6, 12);
        expect(off.state.polarity).toBe(-1);
        const below = stepEventPixel(initial, 0.19, 1, kNominal, 0);
        expect(below).toEqual({ onCount: 0, offCount: 0, state: initial });
    });

    it("ignores crossings during the refractory period and fires once it is over", () => {
        const fired = stepEventPixel(initial, 0.25, 1, kNominal, 0.3).state;
        const held = stepEventPixel(fired, 0.7, 1.2, kNominal, 0.3);
        expect([held.onCount, held.state]).toEqual([0, fired]);
        const released = stepEventPixel(held.state, 0.7, 1.4, kNominal, 0.3);
        expect(released.onCount).toBe(2);
        expect(released.state.lastEventTime).toBe(1.4);
    });
});
