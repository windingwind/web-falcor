/** A221 batch b4: property contract (unknown keys, atomic updates, round trip, wrong types) for the layer / lightning / stats passes. */
import { describe, expect, it } from "vitest";
import { Properties, createPass, type Device } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";
import { packVfxEmitters, VfxLayer } from "../src/Layers/VfxLayer.js";

describePropertyContract("ParticleLayer", {
    count: 2048, seed: 7, boundsMin: [-1, 0, -1], boundsMax: [1, 2, 1], dt: 0.05, lifetime: 2, gravity: [0, -0.2, 0.1], wind: [0.1, 0, 0],
    drag: 0.7, turbulence: 0.3, turbulenceScale: 3, size: 0.02, maxRadiusPx: 8, colour: "#336699", colourJitter: 0.1, intensity: 2,
    twinkle: 0.5, twinkleRate: 2, collide: false, restitution: 0.6, thickness: 0.1,
});

describePropertyContract("RainLayer", {
    count: 1000, seed: 3, box: 8, speed: 10, speedJitter: 0.5, wind: [1, 0, 0.5], exposure: 0.04, width: 1.5, maxLengthPx: 32,
    colour: "#99aabb", intensity: 2, opacity: 0.5, near: 0.3, time: 1.25, upAxis: [0, 0, 1], skyOcclusion: "RayTraced", skyOcclusionDistance: 50,
    lightingMode: "Scene", scatterAnisotropy: 0.65, ambientScale: 0.5, directScale: 1.5,
});

describePropertyContract(
    "VfxLayer",
    {
        emitters: [{ type: "fire", position: [0, 1, 0], size: 0.5 }, { type: "electric", position: [0, 0, 0], target: [1, 1, 0], strands: 3, colour: "#4488ff" }],
        time: 1.5, intensity: 2, softness: 0.5, maxRadiusPx: 32,
    },
    { anyTyped: ["emitters"] },
);

describePropertyContract("LensFlare", {
    intensity: 0.5, threshold: 2, knee: 0.25, ghostCount: 6, ghostSpacing: 0.4, ghostIntensity: 0.8, ghostTint: "#ffeecc", haloRadius: 0.3,
    haloFalloff: 3, haloIntensity: 0.7, haloTint: [0.5, 0.6, 0.7], chromatic: 0.01, streakIntensity: 1, streakLength: 0.6, streakTint: "#8899ff",
});

describePropertyContract("SceneLighting", {
    sunScale: 0.5, environmentScale: 0.7, tint: [1, 0.9, 0.8], pulseStrength: 2, period: 1, duration: 0.2, offset: 0.1, time: 0.3,
});

describePropertyContract("LightningLayer", {
    start: [1, 20, -10], end: [0, 1, -10], colour: [0.5, 0.6, 1], seed: 21, time: 0.25, period: 1, duration: 0.2, offset: 0.1, width: 0.05,
    intensity: 8, jaggedness: 0.1,
});

describePropertyContract("LightningLight", { position: [1, 10, -5], colour: [0.5, 0.6, 1], intensity: 40, radius: 8, shadowed: false });

describePropertyContract("MotionStats", { magBins: 8, dirBins: 12, magRange: 64, minMotion: 1 });

describePropertyContract("OverlaySamplePass", {});

describePropertyContract("PixelInspectorPass", {});

const make = (type: string, props: Record<string, unknown> = {}, device: Device = kStubDevice) =>
    createPass(device, type, new Properties(props as never));

describe("b4 value validation", () => {
    it("rejects out-of-range values and keeps the previous state", () => {
        const cases: [string, Record<string, unknown>, RegExp][] = [
            ["ParticleLayer", { count: -1 }, /count/],
            ["ParticleLayer", { colour: "red" }, /colour/],
            ["ParticleLayer", { colour: [1, 2] }, /colour/],
            ["ParticleLayer", { gravity: [0, NaN, 0] }, /gravity/],
            ["RainLayer", { skyOcclusion: "Maybe" }, /skyOcclusion.*None, RayTraced/],
            ["RainLayer", { speedJitter: 2 }, /speedJitter/],
            ["RainLayer", { box: 0 }, /box/],
            ["RainLayer", { lightingMode: "Phong" }, /lightingMode.*Unlit, Scene/],
            ["RainLayer", { scatterAnisotropy: 0.99 }, /scatterAnisotropy/],
            ["RainLayer", { ambientScale: -0.1 }, /ambientScale/],
            ["RainLayer", { directScale: -1 }, /directScale/],
            ["LensFlare", { ghostCount: 9 }, /ghostCount/],
            ["LensFlare", { ghostCount: 2.5 }, /ghostCount/],
            ["SceneLighting", { period: 0 }, /period/],
            ["LightningLayer", { duration: 0 }, /duration/],
            ["LightningLight", { shadowed: 1 }, /shadowed/],
            ["MotionStats", { magBins: 0 }, /magBins/],
            ["MotionStats", { dirBins: 65 }, /dirBins/],
            ["MotionStats", { magRange: 0 }, /magRange/],
            ["MotionStats", { minMotion: -1 }, /minMotion/],
        ];
        for (const [type, bad, message] of cases) {
            const pass = make(type);
            const before = pass.getProperties().toJSON();
            expect(() => pass.setProperties(new Properties(bad as never)), `${type} ${JSON.stringify(bad)}`).toThrow(message);
            expect(pass.getProperties().toJSON()).toEqual(before);
            expect(() => make(type, bad), `${type} ctor ${JSON.stringify(bad)}`).toThrow(message);
        }
    });

    it("keeps the given colour form and rounds a fractional particle count", () => {
        const pass = make("ParticleLayer", { colour: "#ff8800", count: 10.4 });
        expect(pass.getProperties().toJSON()).toMatchObject({ colour: "#ff8800", count: 10 });
        expect(make("LensFlare", { ghostTint: [2, 1, 0.5] }).getProperties().toJSON()).toMatchObject({ ghostTint: [2, 1, 0.5] });
    });

    it("defaults are unchanged", () => {
        expect(make("MotionStats").getProperties().toJSON()).toEqual({ magBins: 16, dirBins: 16, magRange: 32, minMotion: 0.5 });
        expect(make("LightningLight").getProperties().toJSON()).toEqual({ position: [0, 18, -18], colour: [0.65, 0.78, 1], intensity: 80, radius: 12, shadowed: true });
        expect(make("SceneLighting").getProperties().toJSON()).toMatchObject({ sunScale: 1, environmentScale: 1, tint: [1, 1, 1], period: 0.5, duration: 0.09 });
        expect(make("VfxLayer").getProperties().toJSON()).toEqual({ emitters: [], time: 0, intensity: 1, softness: 0, maxRadiusPx: 64 });
    });

    it("MotionStats requests a recompile only when a histogram size changes", () => {
        const pass = make("MotionStats");
        let calls = 0;
        const original = pass.requestRecompile.bind(pass);
        pass.requestRecompile = () => { calls++; original(); };
        pass.setProperties(new Properties({ magRange: 10 }));
        expect(calls).toBe(0);
        pass.setProperties(new Properties({ magBins: 8 }));
        expect(calls).toBe(1);
    });

    it("VfxLayer validates emitters and applies them atomically", () => {
        const pass = make("VfxLayer", { emitters: [{ type: "fire", position: [0, 0, 0] }] }) as VfxLayer;
        const before = pass.getProperties().toJSON();
        const bad: unknown[] = [
            [{ type: "smoke", position: [0, 0, 0] }],
            [{ type: "fire", position: [0, 0, 0], colur: [1, 0, 0] }],
            [{ type: "fire", position: [0, 0] }],
            [{ type: "fire", position: [0, 0, 0], size: -1 }],
            ["fire"],
            Array.from({ length: 17 }, () => ({ type: "plasma", position: [0, 0, 0] })),
        ];
        for (const emitters of bad) {
            expect(() => pass.setProperties(new Properties({ time: 9, emitters } as never)), JSON.stringify(emitters)).toThrow(/VfxLayer: property 'emitters'/);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
        pass.setProperties(new Properties({ emitters: [{ type: "plasma", position: [1, 2, 3] }] } as never));
        expect(pass.getProperties().toJSON()).toMatchObject({ emitters: [{ type: "plasma", position: [1, 2, 3] }] });
        expect(packVfxEmitters([{ type: "plasma", position: [1, 2, 3] }]).length).toBe(16);
    });
});
