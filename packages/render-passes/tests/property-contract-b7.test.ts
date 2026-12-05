/**
 * A221 batch b7: property contract (unknown keys, atomic updates, round trip, wrong types) for the stylize, test and
 * utility passes converted to PropertyReader, plus targeted checks of the non-trivial validation.
 */

import { describe, expect, it } from "vitest";
import { Properties, createPass } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";

describePropertyContract("SelectiveColour", { keepHue: 142, hueWidth: 30, softness: 10, minChroma: 0.1, satKeep: 1.5, satRest: 0.25, source: "albedo" });
describePropertyContract("ShadowTint", {
    threshold: 0.3, softness: 0.1, hueShift: -25, valueDrop: 0.4, satKeep: 1.2, nearTint: [0.7, 0.8, 1.2], farTint: [1.1, 0.9, 0.8],
    near: 2, far: 7, brightness: 1.1, strength: 0.9, lightDir: [0, 1, 0],
});
describePropertyContract("StopMotion", {
    fps: 12, time: 0.5, nodeHolds: { 0: 2, 3: 3 }, jitterPx: 3, jitterHold: 3, jitterIds: [1, 5], idChannel: 2, flicker: 0.2, flickerHold: 4, seed: 9,
}, { anyTyped: ["nodeHolds"] });
describePropertyContract("StyleAovs", {
    idSource: "material", hashSeed: 7, flatLod: 4, lightDir: [0, 1, 0], curvatureDepthThreshold: 0.2, instanceScalars: [0.5, 1, 2],
});
describePropertyContract("TiltShift", { bandCenter: 0.4, bandWidth: 0.2, feather: 0.3, maxBlur: 8, angle: 20 });
describePropertyContract("VHS", {
    chromaBlur: 3, chromaOffset: -2, lineJitter: 2, tracking: 0.7, trackingSpeed: 0.05, noise: 0.1, seed: 3, frameOffset: 5, strength: 0.8,
});
describePropertyContract("WorldRevealMask", {
    shape: "box", space: "object", center: [1, 2, 3], radius: 2, normal: [1, 0, 0], offset: 0.5, halfExtents: [2, 2, 2], speed: 1, time: 0.5,
    edgeWidth: 0.3, noiseScale: 2, noiseAmp: 0.1, seed: 4, invert: true, background: 1, strength: 0.7, edgeColour: [0.2, 0.4, 0.6],
    edgeIntensity: 0.5, idMode: "only", ids: [1, 2], idChannel: 1,
});
describePropertyContract("TestRtProgram", { mode: 1 });
describePropertyContract("Composite", { mode: "Multiply", scaleA: 0.5, scaleB: 2, outputFormat: "RGBA16Float" });
describePropertyContract("CrossFade", { outputFormat: "RGBA16Float", enableAutoFade: false, waitFrameCount: 5, fadeFrameCount: 50, fadeFactor: 0.25 });

const make = (type: string, props: Record<string, unknown> = {}) => createPass(kStubDevice, type, new Properties(props as never));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON();

describe("b7 targeted validation", () => {
    it("keeps accepting an enum index and a hex tint, as before", () => {
        expect(json(make("SelectiveColour", { source: 1 })).source).toBe(1);
        expect(json(make("WorldRevealMask", { shape: 2, idMode: 1 }))).toMatchObject({ shape: 2, idMode: 1 });
        expect(json(make("ShadowTint", { nearTint: "#FF8000" })).nearTint).toBe("#FF8000");
        expect(() => make("ShadowTint", { nearTint: "orange" })).toThrow(/nearTint/);
    });

    it("rejects out-of-range and unknown enum values", () => {
        expect(() => make("SelectiveColour", { source: "depth" })).toThrow(/source/);
        expect(() => make("WorldRevealMask", { shape: "cone" })).toThrow(/shape/);
        expect(() => make("StopMotion", { jitterPx: 9 })).toThrow(/jitterPx/);
        expect(() => make("StopMotion", { fps: 0 })).toThrow(/fps/);
        expect(() => make("StopMotion", { idChannel: 4 })).toThrow(/idChannel/);
        expect(() => make("CrossFade", { fadeFactor: 2 })).toThrow(/fadeFactor/);
        expect(() => make("Composite", { mode: "Subtract" })).toThrow(/mode/);
        expect(() => make("TestRtProgram", { mode: 2 })).toThrow(/mode/);
    });

    it("validates StopMotion.nodeHolds and id lists", () => {
        expect(() => make("StopMotion", { nodeHolds: { a: 2 } })).toThrow(/nodeHolds/);
        expect(() => make("StopMotion", { nodeHolds: { 1: 0.5 } })).toThrow(/nodeHolds/);
        expect(() => make("StopMotion", { nodeHolds: [2] })).toThrow(/nodeHolds/);
        expect(() => make("StopMotion", { jitterIds: [1, -1] })).toThrow(/jitterIds/);
        expect(() => make("StopMotion", { jitterIds: [0, 1, 2, 3, 4, 5, 6, 7, 8] })).toThrow(/jitterIds/);
        expect(() => make("WorldRevealMask", { ids: [1.5] })).toThrow(/ids/);
        expect(() => make("WorldRevealMask", { center: [0, 0] })).toThrow(/center/);
    });

    it("StyleAovs.instanceScalars: absent keeps the scalars, [] clears them", () => {
        const pass = make("StyleAovs", { instanceScalars: [1, 2] });
        pass.setProperties(new Properties({ hashSeed: 1 }));
        expect(json(pass).instanceScalars).toEqual([1, 2]);
        pass.setProperties(new Properties({ instanceScalars: [] }));
        expect(json(pass).instanceScalars).toBeUndefined();
        expect(() => pass.setProperties(new Properties({ instanceScalars: [1, "x"] as never }))).toThrow(/instanceScalars/);
    });

    it("a rejected update leaves StopMotion.time and nodeHolds unchanged", () => {
        const pass = make("StopMotion", { time: 1, nodeHolds: { 0: 2 } });
        expect(() => pass.setProperties(new Properties({ time: 5, nodeHolds: { 0: 0 } }))).toThrow(/nodeHolds/);
        expect(json(pass)).toMatchObject({ time: 1, nodeHolds: { 0: 2 } });
    });
});
