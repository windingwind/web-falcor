import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, type Device } from "@web-falcor/falcor";
import { TAA } from "../src/TAA/TAA.js";

const fakeDevice = { createSampler: () => ({}) } as unknown as Device;

describe("TAA contract (A336)", () => {
    it("defaults to the modern resolve and round-trips every property", () => {
        const pass = new TAA(fakeDevice, new Properties({}));
        expect(pass.getProperties().toJSON()).toEqual({
            alpha: 0.1, colorBoxSigma: 1, antiFlicker: true,
            tonemapBlend: true, velocityDilation: true, disocclusionThreshold: 0.05, reactiveStrength: 0.9, catmullRomHistory: true,
        });
        const custom = new Properties({
            alpha: 0.3, colorBoxSigma: 2, antiFlicker: false,
            tonemapBlend: false, velocityDilation: false, disocclusionThreshold: 0.25, reactiveStrength: 0.4, catmullRomHistory: false,
        });
        const again = new TAA(fakeDevice, custom);
        expect(again.getProperties().toJSON()).toEqual(custom.toJSON());
        expect(new TAA(fakeDevice, again.getProperties()).getProperties().toJSON()).toEqual(custom.toJSON());
    });

    it("rejects unknown and out-of-range properties atomically", () => {
        const pass = new TAA(fakeDevice, new Properties({ reactiveStrength: 0.5 }));
        const before = pass.getProperties().toJSON();
        for (const bad of [{ alpha: -0.1 }, { alpha: 1.5 }, { colorBoxSigma: -1 }, { disocclusionThreshold: -0.1 }, { disocclusionThreshold: 1.1 },
            { reactiveStrength: 2 }, { reactiveStrength: -0.1 }, { tonemapBlend: "yes" }, { catmullRomHistory: 1 }, { sharpness: 0.5 }]) {
            expect(() => pass.setProperties(new Properties({ alpha: 0.9, ...bad } as never))).toThrow();
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });

    it("declares depth and reactiveMask as optional inputs next to the required ones", () => {
        const pass = new TAA(fakeDevice, new Properties({}));
        const r: RenderPassReflection = pass.reflect({} as never);
        for (const name of ["motionVecs", "colorIn"]) expect(r.getField(name)!.isOptional()).toBe(false);
        for (const name of ["depth", "reactiveMask"]) expect(r.getField(name)!.isOptional()).toBe(true);
        expect(r.getField("colorOut")).toBeDefined();
    });

    it("exposes resetHistory()", () => {
        const pass = new TAA(fakeDevice, new Properties({}));
        expect(() => pass.resetHistory()).not.toThrow();
    });
});
