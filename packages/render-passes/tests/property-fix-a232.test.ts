/**
 * A232: int parameters that bind_parameters supplies as floats (frozen v1 cards advertise them) are accepted and ROUNDED (Math.round, like the UI
 * sliders), the stored/round-tripped value is the rounded integer, and non-numbers / out-of-range values are still rejected atomically.
 * PathTracer samplesPerPixel accepts the card's working range [1, 64] (it used to stop at 16).
 */
import { describe, expect, it, vi } from "vitest";

vi.mock("@web-falcor/falcor", async (importOriginal) => {
    const original = await importOriginal<typeof import("@web-falcor/falcor")>();
    return {
        ...original,
        FullScreenPass: { create: () => ({}) },
        Texture: class { setSubresourceBlob(): void {} },
        SampleGenerator: { create: () => ({ getDefines: () => ({}) }) },
        PixelDebug: class { enabled = false; },
    };
});

const { ComputePass, Properties, createPass } = await import("@web-falcor/falcor");
type Device = import("@web-falcor/falcor").Device;
type PropertyValue = import("@web-falcor/falcor").PropertyValue;
await import("../src/index.js");
vi.spyOn(ComputePass, "create").mockImplementation(() => ({}) as InstanceType<typeof ComputePass>);

const device = { createSampler: () => ({}) } as unknown as Device;
const make = (type: string, props: Record<string, PropertyValue> = {}) => createPass(device, type, new Properties(props));
const read = (type: string, key: string, props: Record<string, PropertyValue>): unknown => make(type, props).getProperties().get(key);

/** pass, param, [lo, hi] as accepted. */
const kRounded: [string, string, number, number][] = [
    ["CascadedShadowMap", "cascadeCount", 1, 4], ["CascadedShadowMap", "mapSize", 1, 16384], ["DeferredLighting", "pcfRadius", 0, 16],
    ["MinimalPathTracer", "maxBounces", 0, 254], ["MotionBlur", "sampleCount", 1, 256], ["MotionBlur", "tileSize", 1, 256],
    ["PathTracer", "maxSurfaceBounces", 0, 254], ["PathTracer", "maxDiffuseBounces", 0, 254], ["PathTracer", "maxSpecularBounces", 0, 254],
    ["SSAO", "sliceCount", 1, 64], ["SSAO", "stepsPerSlice", 1, 128],
];

describe("A232 float-for-int card values", () => {
    for (const [type, key, lo, hi] of kRounded) {
        it(`${type}.${key}: ${lo}+0.4 -> ${lo}, ${lo}+0.6 -> ${lo + 1}, ${hi}-0.4 -> ${hi}; exact ints unchanged`, () => {
            const mid = Math.min(hi, lo + 2);
            expect(read(type, key, { [key]: lo + 0.4 })).toBe(lo);
            expect(read(type, key, { [key]: lo + 0.6 })).toBe(lo + 1);
            expect(read(type, key, { [key]: hi - 0.4 })).toBe(hi);
            expect(read(type, key, { [key]: mid })).toBe(mid);
            const p = make(type);
            p.setProperties(new Properties({ [key]: lo + 0.6 }));
            expect(p.getProperties().get(key)).toBe(lo + 1);
        });
        it(`${type}.${key}: rejects non-numbers, NaN/Infinity and out-of-range, leaving the old value`, () => {
            for (const bad of ["3", null, true, Number.NaN, Infinity, lo - 1, hi + 1, lo - 0.6, hi + 0.6]) {
                expect(() => make(type, { [key]: bad as PropertyValue }), `${String(bad)}`).toThrow(new RegExp(key));
            }
            const p = make(type, { [key]: hi });
            expect(() => p.setProperties(new Properties({ [key]: hi + 1 }))).toThrow(new RegExp(key));
            expect(p.getProperties().get(key)).toBe(hi);
        });
    }
});

describe("A232 PathTracer samplesPerPixel", () => {
    it("accepts the card range [1, 64] (rounded) and rejects 65 and 0", () => {
        for (const v of [1, 16, 17, 33, 64]) expect(read("PathTracer", "samplesPerPixel", { samplesPerPixel: v })).toBe(v);
        expect(read("PathTracer", "samplesPerPixel", { samplesPerPixel: 63.6 })).toBe(64);
        expect(read("PathTracer", "samplesPerPixel", { samplesPerPixel: 1.4 })).toBe(1);
        for (const v of [0, 0.4, 65, 64.6]) expect(() => make("PathTracer", { samplesPerPixel: v })).toThrow(/samplesPerPixel/);
    });
});

describe("A232 MaskBlend keeps its native contract", () => {
    it("legacy RPI keys stay rejected (they belong to RPIMaskBlend since A197/A235)", () => {
        for (const props of [{ mask: "luma" }, { threshold: 0.5 }, { softness: 0.1 }]) expect(() => make("MaskBlend", props as Record<string, PropertyValue>)).toThrow(/unknown property/);
    });
});
