/** A221 review fix w2 (B6/B8/bounds): seeds, count rounding and the restored LightShafts decay domain. */
import { describe, expect, it } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";
import { packVfxEmitters, VfxLayer } from "../src/Layers/VfxLayer.js";

const make = (type: string, props: Record<string, unknown> = {}) => createPass(kStubDevice, type, new Properties(props as Record<string, PropertyValue>));
const json = (type: string, props: Record<string, unknown>) => make(type, props).getProperties().toJSON() as Record<string, unknown>;

describe("A221 w2: seeds keep the pre-A221 domain", () => {
    it("PaperOverlay accepts seeds above 1e6 up to uint32 and beyond (main fed Math.max(0, round) to a uint)", () => {
        for (const seed of [1e6 + 1, 4294967295, 1e10]) expect(json("PaperOverlay", { seed }).seed).toBe(seed);
        expect(() => make("PaperOverlay", { seed: Number.POSITIVE_INFINITY })).toThrow(/seed/);
        expect(() => make("PaperOverlay", { seed: NaN })).toThrow(/seed/);
    });

    it("ParticleLayer and RainLayer accept the full uint32 seed range and reject beyond it", () => {
        for (const type of ["ParticleLayer", "RainLayer"]) {
            expect(json(type, { seed: 4294967295 }).seed).toBe(4294967295);
            expect(() => make(type, { seed: 4294967296 })).toThrow(/seed/);
        }
    });

    it("VfxLayer emitter seeds accept [0, 2^32-1] and are packed unchanged as before", () => {
        for (const seed of [0, 1e6 + 1, 16777217, 4294967295]) {
            const pass = make("VfxLayer", { emitters: [{ type: "fire", seed }] } as never) as VfxLayer;
            expect((pass.getProperties().toJSON() as { emitters: { seed: number }[] }).emitters[0]!.seed).toBe(seed);
            expect(packVfxEmitters([{ type: "fire", seed }])[12]).toBe(Math.fround(seed));
        }
        expect(() => make("VfxLayer", { emitters: [{ type: "fire", seed: 4294967296 }] } as never)).toThrow(/seed/);
        expect(() => make("VfxLayer", { emitters: [{ type: "fire", seed: -1 }] } as never)).toThrow(/seed/);
    });
});

describe("A221 w2: count rounding is intentional v1 normalisation", () => {
    it("ParticleLayer and RainLayer round a fractional count (10.4 -> 10, 10.6 -> 11) and still reject out-of-range", () => {
        for (const type of ["ParticleLayer", "RainLayer"]) {
            expect(json(type, { count: 10.4 }).count).toBe(10);
            expect(json(type, { count: 10.6 }).count).toBe(11);
            expect(() => make(type, { count: -1 })).toThrow(/count/);
        }
    });
});

describe("A221 w2: bounds", () => {
    it("LightShafts decay is no longer capped at 4 (main passed any value to gDecay)", () => {
        expect(json("LightShafts", { decay: 4 }).decay).toBe(4);
        expect(json("LightShafts", { decay: 100 }).decay).toBe(100);
        expect(() => make("LightShafts", { decay: -0.1 })).toThrow(/decay/);
    });

    it("FilmLightLeak time keeps main's 0..4096 cap", () => {
        expect(json("FilmLightLeak", { time: 4096 }).time).toBe(4096);
        expect(() => make("FilmLightLeak", { time: 4097 })).toThrow(/time/);
    });
});
