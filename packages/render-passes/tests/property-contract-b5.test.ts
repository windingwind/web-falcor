/** A221 batch b5: property contract of RTXDIPass, LightCookiePattern, RenderPassTemplate, SDFEditor, SceneDebugger, SensorAOV,
 *  SensorNoise, Clouds2D, ProceduralNightSky and CRT, plus targeted validation tests. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";
import { kDefaultClouds2D } from "../src/Sky/Clouds2D.js";
import { kDefaultNightSky } from "../src/Sky/ProceduralNightSky.js";

type Record_ = Record<string, PropertyValue>;
const make = (type: string, props: Record_ = {}) => createPass(kStubDevice, type, new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON() as Record_;

/** Every key of `defaults` set to a different valid value: numbers +1, arrays shifted, strings from `strings`. */
function shifted(defaults: Record<string, unknown>, strings: Record<string, string>): Record_ {
    const out: Record_ = {};
    for (const [key, value] of Object.entries(defaults)) {
        if (typeof value === "number") out[key] = value + 1;
        else if (Array.isArray(value)) out[key] = value.map((v) => (v as number) + 0.25);
        else out[key] = strings[key]!;
    }
    return out;
}

describePropertyContract("RenderPassTemplate", {});
describePropertyContract("SensorAOV", {});
describePropertyContract("SensorNoise", { readNoise: 0.02, shotNoise: 0.01, chroma: 0.4, seed: 5, time: 0.5, fps: 30 });
describePropertyContract("CRT", {
    sourceLines: 120, beamMin: 0.2, beamMax: 0.7, mask: "slot", maskStrength: 0.4, curvature: 0.2, halation: 0.2, vignette: 0.3, brightness: 1.1, strength: 0.9,
});
describePropertyContract("SceneDebugger", { mode: "HitType", bsdfProperty: "Roughness", showVolumes: false, useVBuffer: true });
describePropertyContract("RTXDIPass", { options: { mode: "NoResampling", brdfCutoff: 0.2, biasCorrection: "Pairwise", testCandidateVisibility: false }, useVBuffer: true });
describePropertyContract("LightCookiePattern", {
    mode: "window", size: 128, seed: 3, strength: 0.5, shadowColor: "#336699", time: 1.5, coverage: 0.6, softness: 0.2, scale: 6, octaves: 3,
    wind: [0.02, 0.01], rect: [0.1, 0.1, 0.9, 0.9], panes: [3, 2], frame: 0.05, mullion: 0.02, spotSize: 0.4, sway: 0.1, swaySpeed: 0.5,
});
describePropertyContract(
    "Clouds2D",
    shifted(kDefaultClouds2D as unknown as Record<string, unknown>, {}),
);
describePropertyContract(
    "ProceduralNightSky",
    shifted(kDefaultNightSky as unknown as Record<string, unknown>, { mode: "stars+aurora", composite: "add" }),
);

describe("b5 property lists cover every parameter", () => {
    it("Clouds2D and ProceduralNightSky accept all of their defaults and report them", () => {
        for (const [type, defaults] of [["Clouds2D", kDefaultClouds2D], ["ProceduralNightSky", kDefaultNightSky]] as const) {
            const pass = make(type, defaults as unknown as Record_);
            expect(Object.keys(json(pass)).sort(), type).toEqual(Object.keys(defaults).sort());
            expect(json(pass), type).toEqual(JSON.parse(JSON.stringify(defaults)));
        }
    });
});

describe("b5 value validation", () => {
    it("SensorNoise keeps accepting out-of-range finite values (the model clamps them) but rejects non-finite ones", () => {
        const pass = make("SensorNoise", { readNoise: -0.1, shotNoise: -1, chroma: 2, seed: -5.3, time: -0.25 });
        expect(json(pass)).toMatchObject({ readNoise: -0.1, chroma: 2, seed: -5.3, time: -0.25 });
        expect(() => make("SensorNoise", { chroma: Number.NaN })).toThrow(/chroma/);
        expect(() => make("SensorNoise", { fps: Number.POSITIVE_INFINITY })).toThrow(/fps/);
    });

    it("LightCookiePattern validates size, vector lengths, colours and the mode", () => {
        expect(() => make("LightCookiePattern", { size: 0 })).toThrow(/size/);
        expect(() => make("LightCookiePattern", { size: 5000 })).toThrow(/size/);
        expect(() => make("LightCookiePattern", { panes: [2] })).toThrow(/panes/);
        expect(() => make("LightCookiePattern", { rect: [0, 0, 1] })).toThrow(/rect/);
        expect(() => make("LightCookiePattern", { shadowColor: "red" })).toThrow(/shadowColor/);
        expect(() => make("LightCookiePattern", { mode: "fog" })).toThrow(/mode/);
        expect(json(make("LightCookiePattern", { mode: 2, size: 64.4 }))).toMatchObject({ mode: 2, size: 64 });
    });

    it("Clouds2D and ProceduralNightSky validate colours, vectors and names", () => {
        expect(() => make("Clouds2D", { litColour: [1, 1] })).toThrow(/litColour/);
        expect(() => make("Clouds2D", { wind: [1, 2, 3] })).toThrow(/wind/);
        expect(() => make("Clouds2D", { upAxis: "up" })).toThrow(/upAxis/);
        expect(json(make("Clouds2D", { shadeColour: "#8899aa", lightDir: [0, 0, 0] }))).toMatchObject({ shadeColour: "#8899aa" });
        expect(() => make("ProceduralNightSky", { mode: "stars+comets" })).toThrow(/mode/);
        expect(() => make("ProceduralNightSky", { composite: "multiply" })).toThrow(/composite/);
        expect(() => make("ProceduralNightSky", { zenithColour: "blue" })).toThrow(/zenithColour/);
        expect(json(make("ProceduralNightSky", { mode: "none", horizonColour: "#102030" }))).toMatchObject({ mode: "none", horizonColour: "#102030" });
    });

    it("CRT accepts a mask by name or index and rejects others", () => {
        expect(json(make("CRT", { mask: 2 }))).toMatchObject({ mask: 2 });
        expect(() => make("CRT", { mask: "stripes" })).toThrow(/mask/);
        expect(() => make("CRT", { mask: 9 })).toThrow(/mask/);
    });

    it("SceneDebugger takes enum names or indices and 0/1 flags, and reports flags as 0/1", () => {
        expect(json(make("SceneDebugger", { mode: 3, showVolumes: 0, useVBuffer: 1 }))).toEqual({ mode: "InstanceID", showVolumes: 0, useVBuffer: 1 });
        expect(() => make("SceneDebugger", { mode: "Nope" })).toThrow(/mode/);
        expect(() => make("SceneDebugger", { mode: 99 })).toThrow(/mode/);
        expect(() => make("SceneDebugger", { bsdfProperty: "Nope" })).toThrow(/bsdfProperty/);
        expect(() => make("SceneDebugger", { showVolumes: 2 })).toThrow(/showVolumes/);
    });

    it("RTXDIPass rejects unknown or mistyped option keys and keeps useVBuffer as an accepted, unreported property", () => {
        expect(() => make("RTXDIPass", { options: { bogus: 1 } })).toThrow(/unknown option 'bogus'/);
        expect(() => make("RTXDIPass", { options: { mode: "Sideways" } })).toThrow(/mode/);
        expect(() => make("RTXDIPass", { options: { biasCorrection: "Weird" } })).toThrow(/biasCorrection/);
        expect(() => make("RTXDIPass", { options: { brdfCutoff: "x" } })).toThrow(/brdfCutoff/);
        expect(() => make("RTXDIPass", { options: { storeCompactLightInfo: 1 } })).toThrow(/storeCompactLightInfo/);
        const pass = make("RTXDIPass", { useVBuffer: 0 });
        expect(Object.keys(json(pass))).toEqual(["options"]);
        expect((json(pass).options as Record_).mode).toBe("SpatiotemporalResampling");
    });
});

describe("b5 passes without properties", () => {
    it("SDFEditor (needs a real device) calls rejectUnknown() in its constructor path", () => {
        const file = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src/SDFEditor/SDFEditor.ts");
        const text = fs.readFileSync(file, "utf8");
        expect(text).toMatch(/override setProperties\(props: Properties\): void \{\s*new PropertyReader\("SDFEditor", props\)\.rejectUnknown\(\);/);
        expect(text).toMatch(/super\(device\);\s*this\.setProperties\(props\);/);
    });
});
