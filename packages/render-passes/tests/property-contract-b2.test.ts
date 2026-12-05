/**
 * A221 batch b2: property contract (unknown keys, atomic updates, round trip, wrong types) for the passes that
 * construct on the stub device, plus targeted checks of the ranges and enum names each pass validates.
 */

import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";

describePropertyContract("AccumulatePass", {
    enabled: false,
    outputFormat: "RGBA16Float",
    outputSize: "Fixed",
    fixedOutputSize: [256, 128],
    autoReset: false,
    precisionMode: "SingleCompensated",
    maxFrameCount: 16,
    overflowMode: "EMA",
});
describePropertyContract("ImpactFrames", { frameIndex: 5, eventFrame: 3, durationFrames: 4, intensity: 0.5, mode: "Invert" });
describePropertyContract("MotionSpeedLines", {
    mode: "Directional",
    frameIndex: 5,
    eventFrame: 3,
    durationFrames: 4,
    seed: 9,
    lineCount: 40,
    widthPixels: 2.5,
    innerRadius: 0.4,
    intensity: 0.5,
    directionRadians: 1.5,
    center: [0.25, 0.75],
    color: [0.5, 0.25, 2],
});
describePropertyContract("BlitPass", { filter: "Point" });
describePropertyContract("ColorMapPass", { colorMap: "Viridis", channel: 2, autoRange: false, minValue: -3, maxValue: 7 });
describePropertyContract("InvalidPixelDetectionPass", {});

const make = (type: string, props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, type, new Properties(props));
const set = (pass: ReturnType<typeof make>, props: Record<string, PropertyValue>) => pass.setProperties(new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON();

describe("A221 b2 value validation", () => {
    it("AccumulatePass: valid defaults and Double are kept as requested", () => {
        const pass = make("AccumulatePass");
        expect(json(pass)).toEqual({ enabled: true, outputSize: "Default", autoReset: true, precisionMode: "Single", maxFrameCount: 0, overflowMode: "Stop" });
        set(pass, { precisionMode: "Double" });
        expect(json(pass)["precisionMode"]).toBe("Double");
    });

    it("AccumulatePass: rejects bad enums, formats, sizes and counts and keeps state", () => {
        const pass = make("AccumulatePass", { maxFrameCount: 4 });
        const before = json(pass);
        for (const bad of [
            { outputSize: "Huge" },
            { outputSize: 3 },
            { precisionMode: "Triple" },
            { overflowMode: "Wrap" },
            { outputFormat: "RGBA8UnormSrgb" },
            { outputFormat: "NoSuchFormat" },
            { fixedOutputSize: [0, 10] },
            { fixedOutputSize: [10.5, 10] },
            { fixedOutputSize: [10] },
            { maxFrameCount: -1 },
            { maxFrameCount: -0.6 }, // A232: a fractional count rounds now; -0.6 rounds to -1, below 0
        ]) {
            expect(() => set(pass, bad), JSON.stringify(bad)).toThrow(new RegExp(Object.keys(bad)[0]!));
            expect(json(pass)).toEqual(before);
        }
    });

    it("AccumulatePass: fixedOutputSize accepts {x, y} and an absent outputFormat keeps the current one", () => {
        const pass = make("AccumulatePass", { outputFormat: "R32Float", outputSize: "Fixed", fixedOutputSize: { x: 64, y: 32 } });
        expect(json(pass)["fixedOutputSize"]).toEqual([64, 32]);
        set(pass, { enabled: false });
        expect(json(pass)["outputFormat"]).toBe("R32Float");
    });

    it("BlitPass: only Point and Linear are accepted; absent means Linear", () => {
        const pass = make("BlitPass", { filter: "Point" });
        expect(json(pass)).toEqual({ filter: "Point" });
        expect(() => set(pass, { filter: "Bilinear" })).toThrow(/filter/);
        expect(json(pass)).toEqual({ filter: "Point" });
        set(pass, {});
        expect(json(pass)).toEqual({ filter: "Linear" });
    });

    it("ImpactFrames: range checks and the uint32 event window", () => {
        const pass = make("ImpactFrames");
        for (const bad of [{ intensity: 1.5 }, { intensity: -0.1 }, { durationFrames: 0 }, { frameIndex: 1.5 }, { frameIndex: 2 ** 32 }, { mode: "Sparkle" }, { mode: 1 }]) {
            expect(() => set(pass, bad), JSON.stringify(bad)).toThrow();
        }
        expect(() => set(pass, { eventFrame: 0xffffffff, durationFrames: 1 })).toThrow(/uint32/);
        expect(json(pass)).toEqual({ frameIndex: 0, eventFrame: 0, durationFrames: 1, intensity: 1, mode: "WhiteFlash" });
    });

    it("MotionSpeedLines: range checks", () => {
        const pass = make("MotionSpeedLines");
        const before = json(pass);
        for (const bad of [
            { lineCount: 3 },
            { lineCount: 513 },
            { widthPixels: 0.1 },
            { innerRadius: 1.1 },
            { center: [0.5, 1.5] },
            { center: [0.5] },
            { color: [1, 1, 17] },
            { color: [1, 1] },
            { mode: "Spiral" },
        ]) {
            expect(() => set(pass, bad), JSON.stringify(bad)).toThrow();
            expect(json(pass)).toEqual(before);
        }
    });

    it("ColorMapPass: channel in [0, 3], names only, auto-range output round-trips", () => {
        const pass = make("ColorMapPass");
        expect(json(pass)).toEqual({ colorMap: "Jet", channel: 0, autoRange: true, minValue: 0, maxValue: 1 });
        for (const bad of [{ channel: 4 }, { channel: 0.5 }, { colorMap: "Rainbow" }, { colorMap: 2 }, { minValue: Infinity }]) {
            expect(() => set(pass, bad), JSON.stringify(bad)).toThrow();
        }
        set(pass, { minValue: 1e-9, maxValue: 12345.678 });
        expect(json(pass)).toMatchObject({ minValue: 1e-9, maxValue: 12345.678 });
    });

    it("InvalidPixelDetectionPass has no properties", () => {
        expect(() => make("InvalidPixelDetectionPass", { threshold: 1 })).toThrow(/unknown property 'threshold'/);
        expect(json(make("InvalidPixelDetectionPass"))).toEqual({});
    });
});
