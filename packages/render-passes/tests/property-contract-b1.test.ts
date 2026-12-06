/** A221 batch b1: property contract for GBufferRT, VBufferRT, SSR, SVGFPass and VisibilityQuery, plus their range checks. */

import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";

const make = (type: string, props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, type, new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON();

const gbufferBase = {
    outputSize: "Fixed",
    fixedOutputSize: [640, 480],
    samplePattern: "Halton",
    sampleCount: 32,
    useAlphaTest: false,
    disableAlphaTest: true,
    adjustShadingNormals: false,
    forceCullMode: true,
    cull: "Front",
    useTraceRayInline: true,
    useDOF: false,
};

describePropertyContract("GBufferRT", { ...gbufferBase, texLOD: "RayCones", alphaBlendPolicy: "Exclude" });
describePropertyContract("VBufferRT", { ...gbufferBase, alphaBlendPolicy: "Exclude" });
describePropertyContract("SSR", {
    intensity: 0.5,
    quality: "mirror",
    maxRoughness: 0.8,
    mirrorRoughness: 0.05,
    maxSteps: 64,
    thickness: 0.05,
    resolveRadius: 3,
    temporal: false,
    temporalAlpha: 0.5,
    borderFade: 0.1,
    seed: 7,
});
describePropertyContract("SVGFPass", {
    Enabled: false,
    Iterations: 5,
    FeedbackTap: 2,
    VarianceEpsilon: 0.001,
    PhiColor: 20,
    PhiNormal: 64,
    Alpha: 0.1,
    MomentsAlpha: 0.3,
});
describePropertyContract("VisibilityQuery", { mode: "RayTraced", lightIndex: 2, depthBias: 0.01, normalBias: 3, pcfRadius: 2 });

describe("b1 value validation", () => {
    const bad: [string, Record<string, PropertyValue>, RegExp][] = [
        ["GBufferRT", { alphaBlendPolicy: "Blend" }, /alphaBlendPolicy/],
        ["VBufferRT", { alphaBlendPolicy: "Blend" }, /alphaBlendPolicy/],
        ["GBufferRT", { texLOD: "Mip9" }, /texLOD/],
        ["GBufferRT", { texLOD: 1 }, /texLOD/],
        ["GBufferRT", { cull: "Sideways" }, /cull/],
        ["GBufferRT", { samplePattern: "Random" }, /samplePattern/],
        ["GBufferRT", { sampleCount: 0 }, /sampleCount/],
        ["GBufferRT", { sampleCount: 0.4 }, /sampleCount/], // A232: a fractional count rounds now; 0.4 rounds to 0, below the minimum 1
        ["GBufferRT", { outputSize: "Huge" }, /outputSize/],
        ["VBufferRT", { fixedOutputSize: [0, 480] }, /fixedOutputSize/],
        ["VBufferRT", { fixedOutputSize: [640] }, /fixedOutputSize/],
        ["VBufferRT", { cull: 2 }, /cull/],
        ["SSR", { quality: "fast" }, /quality/],
        ["SSR", { maxRoughness: 1.5 }, /maxRoughness/],
        ["SSR", { maxSteps: 0 }, /maxSteps/],
        ["SSR", { temporalAlpha: NaN }, /temporalAlpha/],
        ["SSR", { seed: -1 }, /seed/],
        ["SVGFPass", { Iterations: 0 }, /Iterations/],
        ["SVGFPass", { FeedbackTap: -2 }, /FeedbackTap/],
        ["SVGFPass", { Alpha: 2 }, /Alpha/],
        ["VisibilityQuery", { mode: "Raster" }, /mode/],
        ["VisibilityQuery", { lightIndex: -2 }, /lightIndex/],
        ["VisibilityQuery", { pcfRadius: 1.5 }, /pcfRadius/],
    ];
    it.each(bad)("%s rejects %j", (type, props, message) => {
        expect(() => make(type, props)).toThrow(message);
        const pass = make(type);
        const before = json(pass);
        expect(() => pass.setProperties(new Properties(props))).toThrow(message);
        expect(json(pass)).toEqual(before);
    });

    it("keeps the valid half of an update that also holds an invalid value", () => {
        const pass = make("SSR");
        const before = json(pass);
        expect(() => pass.setProperties(new Properties({ intensity: 1.5, maxSteps: -3 }))).toThrow(/maxSteps/);
        expect(json(pass)).toEqual(before);
    });

    it("accepts the documented value forms", () => {
        expect(json(make("GBufferRT", { outputSize: "Fixed", fixedOutputSize: { x: 320, y: 200 } }))).toMatchObject({ fixedOutputSize: [320, 200] });
        expect(json(make("VBufferRT", { disableAlphaTest: true }))).toMatchObject({ useAlphaTest: false });
        expect(json(make("VBufferRT", { disableAlphaTest: true, useAlphaTest: true }))).toMatchObject({ useAlphaTest: true });
        expect(json(make("GBufferRT", { texLOD: "RayDiffs" }))).toMatchObject({ texLOD: "RayDiffs" });
    });

    it("keeps the defaults of the originals", () => {
        expect(json(make("GBufferRT"))).toEqual({
            outputSize: "Default", samplePattern: "Center", sampleCount: 16, useAlphaTest: true, adjustShadingNormals: true,
            forceCullMode: false, cull: "Back", texLOD: "Mip0", useTraceRayInline: false, useDOF: true, alphaBlendPolicy: "Include",
        });
        expect(json(make("SVGFPass"))).toEqual({
            Enabled: true, Iterations: 4, FeedbackTap: 1, VarianceEpsilon: 1e-4, PhiColor: 10, PhiNormal: 128, Alpha: 0.05, MomentsAlpha: 0.2,
        });
        expect(json(make("VisibilityQuery"))).toEqual({ mode: "ShadowMap", lightIndex: -1, depthBias: 0.002, normalBias: 1.5, pcfRadius: 1 });
        expect(json(make("SSR"))).toMatchObject({ quality: "stochastic", maxSteps: 96, temporal: true });
    });
});
