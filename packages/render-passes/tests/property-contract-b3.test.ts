/**
 * A221 batch b3: property contract (unknown keys rejected, atomic updates, round trip, typed values) for Dissolve,
 * DissolveControl, ErrorMeasurePass, FXAA, FilmHalation, FilmLightLeak, SelectiveBloom, StylizedFocus, ImageLoader and
 * DepthComposite, plus targeted checks of the range and enum validation each pass does.
 */

import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";

describePropertyContract("Dissolve", {
    edgeColour: [1, 2, 3],
    emberColour: [0.5, 0.25, 0.1],
    edgeIntensity: 2,
    edgeSharpness: 2,
    charAmount: 0.5,
});

describePropertyContract("DissolveControl", {
    instances: [1, 4, 9],
    threshold: 0.5,
    time: 1.5,
    startTime: 0.25,
    duration: 3,
    stagger: 0.2,
    reverse: true,
    noise: "dither",
    noiseScale: 2,
    edgeWidth: 0.2,
});

describePropertyContract("ErrorMeasurePass", {
    ReferenceImagePath: "ref.exr",
    MeasurementsFilePath: "errors.csv",
    IgnoreBackground: false,
    ComputeSquaredDifference: false,
    ComputeAverage: true,
    UseLoadedReference: true,
    ReportRunningError: false,
    RunningErrorSigma: 0.5,
    SelectedOutputId: "Difference",
});

describePropertyContract("FXAA", { edgeThresholdMin: 0.05, edgeThresholdMax: 0.25, subpixelQuality: 0.5, iterations: 6, enabled: false });

describePropertyContract("FilmHalation", { strength: 0.5, threshold: 2, knee: 1, radiusPixels: 8, tint: [0.5, 0.25, 0.125] });

describePropertyContract("FilmLightLeak", {
    time: 1,
    startTime: 0.5,
    duration: 4,
    intensity: 2,
    radius: 0.5,
    seed: 17,
    edge: "Bottom",
    color: [0.5, 0.25, 2],
});

describePropertyContract("SelectiveBloom", { ids: [3, 12], invert: true, intensity: 2, threshold: 1, knee: 0.5, radius: 0.05, tint: [1, 0.5, 0.25] });

describePropertyContract("StylizedFocus", {
    mode: "point",
    strength: 0.5,
    focusDistance: 5,
    focusPoint: [1, 2, 3],
    screenCenter: [0.25, 0.75],
    focusRange: 2,
    falloff: 3,
    backgroundFocus: 1,
    ids: [7, 8],
    blurRadius: 0.05,
    desaturate: 0.5,
});

describePropertyContract("ImageLoader", {
    filename: "a/b.png",
    srgb: false,
    mips: true,
    mipLevel: 1,
    arrayIndex: 2,
    outputSize: "Half",
    outputFormat: "RGBA32Float",
});

describePropertyContract("DepthComposite", { alphaMode: "additive", opacity: 0.5, softness: 0.25 });

type Record_ = Record<string, PropertyValue>;
const make = (type: string, props: Record_ = {}) => createPass(kStubDevice, type, new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON();
const update = (pass: ReturnType<typeof make>, props: Record_) => pass.setProperties(new Properties(props));

describe("b3 value validation", () => {
    it("rejects out-of-range and malformed values naming the property, keeping state", () => {
        const cases: [string, Record_][] = [
            ["Dissolve", { charAmount: 2 }],
            ["Dissolve", { edgeColour: [1, 2] }],
            ["Dissolve", { edgeSharpness: 0 }],
            ["DissolveControl", { threshold: 1.5 }],
            ["DissolveControl", { instances: [1, -2] }],
            ["DissolveControl", { instances: [1.5] }],
            ["DissolveControl", { noise: "cloud" }],
            ["DissolveControl", { duration: -1 }],
            ["ErrorMeasurePass", { SelectedOutputId: "Bogus" }],
            ["ErrorMeasurePass", { RunningErrorSigma: 1.5 }],
            ["FXAA", { iterations: 13 }],
            ["FXAA", { iterations: 2.5 }],
            ["FilmHalation", { strength: 1.5 }],
            ["FilmHalation", { tint: [0, 0, 2] }],
            ["FilmLightLeak", { edge: "Middle" }],
            ["FilmLightLeak", { seed: 1.5 }],
            ["FilmLightLeak", { duration: 0 }],
            ["SelectiveBloom", { ids: Array.from({ length: 33 }, (_, i) => i) }],
            ["SelectiveBloom", { ids: [-1] }],
            ["SelectiveBloom", { tint: "red" }],
            ["StylizedFocus", { mode: "sideways" }],
            ["StylizedFocus", { ids: [1.5] }],
            ["StylizedFocus", { backgroundFocus: 2 }],
            ["ImageLoader", { outputSize: "Huge" }],
            ["ImageLoader", { outputFormat: "NotAFormat" }],
            ["ImageLoader", { mipLevel: -1 }],
            ["DepthComposite", { alphaMode: "multiply" }],
            ["DepthComposite", { opacity: 2 }],
        ];
        for (const [type, props] of cases) {
            const pass = make(type);
            const before = json(pass);
            const [name] = Object.keys(props);
            expect(() => update(pass, props), `${type} ${JSON.stringify(props)}`).toThrow(new RegExp(name!));
            expect(json(pass), `${type} state`).toEqual(before);
        }
    });

    it("keeps accepting the enum spellings it accepted before", () => {
        const focus = make("StylizedFocus", { mode: 3 });
        expect(json(focus)["mode"]).toBe(3);
        const composite = make("DepthComposite", { alphaMode: 2 });
        expect(json(composite)["alphaMode"]).toBe(2);
        expect(json(make("ImageLoader", { outputSize: 3, outputFormat: "RGBA32Float" }))["outputSize"]).toBe("Half");
        expect(json(make("SelectiveBloom", { tint: "#FF8000" }))["tint"]).toBe("#FF8000");
    });

    it("applies partial updates on top of the current state (per-frame time)", () => {
        const control = make("DissolveControl", { instances: [1, 2], time: 0.5, noise: "dither" });
        update(control, { time: 1 });
        expect(json(control)).toMatchObject({ instances: [1, 2], time: 1, noise: "dither" });
        const leak = make("FilmLightLeak", { seed: 17, edge: "Left" });
        update(leak, { time: 2 });
        expect(json(leak)).toMatchObject({ seed: 17, edge: "Left", time: 2 });
    });

    it("ImageLoader updates describe the complete state except outputFormat", () => {
        const loader = make("ImageLoader", { filename: "a.png", srgb: false, outputFormat: "RGBA32Float" });
        update(loader, { filename: "b.png" });
        expect(json(loader)).toMatchObject({ filename: "b.png", srgb: true, mips: false, outputFormat: "RGBA32Float" });
    });

    it("ErrorMeasurePass accepts property updates after construction", () => {
        const pass = make("ErrorMeasurePass");
        update(pass, { ComputeAverage: true, SelectedOutputId: "Reference" });
        expect(json(pass)).toMatchObject({ ComputeAverage: true, SelectedOutputId: "Reference", IgnoreBackground: true });
    });
});
