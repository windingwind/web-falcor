/** A221 batch b6: property contract (unknown keys, atomic updates, round trip, value validation) for ten Stylize passes. */

import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";

const make = (type: string, props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, type, new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON();

describePropertyContract("DitherV2", { pattern: "ign", space: "world", levels: 8, scale: 2, worldScale: 4, strength: 0.5, mix: 0.5 });
describePropertyContract("GradientFog", {
    stops: [[0, "#112233"], [5, [0.5, 0.5, 0.5]], [9, "#ffeedd"]],
    density: 0.1, start: 1, heightFalloff: 0.5, heightRef: 0.2, up: [0, 0, 1], skyMode: "keep", maxOpacity: 0.5,
});
describePropertyContract("GradientMap", { preset: "custom", stops: [[0, "#000000"], [1, "#ffffff"]], strength: 0.5 });
describePropertyContract("HoldFrames", { hold: 3, phase: 1 });
describePropertyContract("LightShafts", {
    samples: 32, density: 0.5, decay: 0.9, weight: 0.1, exposure: 2, threshold: 0.2, tint: [0.5, 0.5, 0.5], lightDir: [1, 1, 0], sunUV: [0.3, 0.4],
});
describePropertyContract("PaletteQuant", { palette: "custom", colours: ["#000000", "#ff0000", "#00ff00"], space: "rgb", dither: 0.5, mix: 0.5 });
describePropertyContract("PaperOverlay", { strength: 0.5, scale: 2, seed: 5, tint: [0.9, 0.9, 0.9], relief: 2 });
describePropertyContract("PixelateV2", { block: 8, mode: "avg", offset: [1, 2], outline: 0.5, outlineThreshold: 0.1, normalThreshold: 0.5 });
describePropertyContract("RampShade", {
    mode: "lambert", ramp: "custom", stops: [[0, "#000000"], [1, [1, 1, 1]]], gamma: 2, hardness: 0.5, overbright: 1.5, ambient: 0.1, mix: 0.5, lightDir: [0, 1, 0],
});
describePropertyContract("RimLight", {
    mode: "depth_offset", colour: [0.5, 0.5, 0.5], intensity: 1, power: 2, up: [0, 0, 1], upBias: 0.5, widthPx: 2, depthThreshold: 0.1,
    lightDir: [1, 0, 0], lightFacing: 0.5, tint: 0.5,
});

describe("b6 value validation", () => {
    const bad: [string, Record<string, PropertyValue>, RegExp][] = [
        ["DitherV2", { pattern: "bayer16" }, /pattern/],
        ["DitherV2", { pattern: 1 }, /pattern/],
        ["DitherV2", { levels: 1 }, /levels/],
        ["DitherV2", { mix: 2 }, /mix/],
        ["GradientFog", { stops: [] }, /stops/],
        ["GradientFog", { stops: [[5, "#000000"], [1, "#ffffff"]] }, /ascend/],
        ["GradientFog", { stops: [[0, "nope"], [1, "#ffffff"]] }, /colour/],
        ["GradientFog", { skyMode: "sky" }, /skyMode/],
        ["GradientFog", { maxOpacity: 1.5 }, /maxOpacity/],
        ["GradientMap", { preset: "custom" }, /custom/],
        ["GradientMap", { stops: [[0, "#000000"]], preset: "custom" }, /custom/],
        ["GradientMap", { strength: -1 }, /strength/],
        ["HoldFrames", { hold: 0 }, /hold/],
        ["HoldFrames", { hold: 9 }, /hold/],
        ["LightShafts", { samples: 0 }, /samples/],
        ["LightShafts", { sunUV: [0.5] }, /sunUV/],
        ["PaletteQuant", { palette: "custom" }, /custom/],
        ["PaletteQuant", { colours: ["#000000", "red"] }, /colours/],
        ["PaletteQuant", { dither: 2 }, /dither/],
        ["PaperOverlay", { relief: 7 }, /relief/],
        ["PaperOverlay", { tint: [1, 1] }, /tint/],
        ["PixelateV2", { block: 0 }, /block/],
        ["PixelateV2", { mode: "median" }, /mode/],
        ["PixelateV2", { offset: [1] }, /offset/],
        ["RampShade", { ramp: "custom" }, /custom/],
        ["RampShade", { mode: "phong" }, /mode/],
        ["RampShade", { hardness: 2 }, /hardness/],
        ["RimLight", { mode: "sobel" }, /mode/],
        ["RimLight", { tint: 2 }, /tint/],
        ["RimLight", { colour: [1, 1] }, /colour/],
    ];
    it.each(bad)("%s rejects %j on construction and keeps state on update", (type, props, message) => {
        expect(() => make(type, props)).toThrow(message);
        const pass = make(type);
        const before = json(pass);
        expect(() => pass.setProperties(new Properties(props))).toThrow(message);
        expect(json(pass)).toEqual(before);
    });

    it("a rejected cross-property update does not apply its valid half", () => {
        const pass = make("RampShade", { gamma: 2 });
        expect(() => pass.setProperties(new Properties({ gamma: 3, ramp: "custom" }))).toThrow(/custom/);
        expect(json(pass).gamma).toBe(2);
    });

    it("PaperOverlay keeps accepting the values execute() clamps", () => {
        expect(json(make("PaperOverlay", { strength: 3, scale: 0.01, seed: -5.3 }))).toMatchObject({ strength: 3, scale: 0.01, seed: -5.3 });
    });

    it("defaults are unchanged", () => {
        expect(json(make("HoldFrames"))).toEqual({ hold: 2, phase: 0 });
        expect(json(make("GradientMap"))).toEqual({ preset: "duotone_navy", stops: [], strength: 1 });
        expect(json(make("PaletteQuant"))).toEqual({ palette: "pico8_16", colours: [], space: "oklab", dither: 0, mix: 1 });
        expect(json(make("PixelateV2"))).toEqual({ block: 4, mode: "nearest", offset: [0, 0], outline: 0, outlineThreshold: 0.05, normalThreshold: 0.3 });
        expect(json(make("PaperOverlay"))).toEqual({ strength: 0.25, scale: 1, seed: 73, tint: [0.98, 0.95, 0.86], relief: 1 });
    });
});
