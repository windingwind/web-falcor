/**
 * SubsurfaceScattering on the CPU: the Burley profile and its separable kernel (energy, shape, channel behaviour), the
 * profile bindings (selection by material name as for CharacterStyleBindings, validation) and the pass's atomic
 * property updates. The GPU behaviour is covered by tests/gpu/suites/subsurface-scattering.gpu.test.ts.
 */
import { describe, expect, it } from "vitest";
import { Properties, type Device } from "@web-falcor/falcor";
import {
    burleyMarginal,
    burleyMarginalCdf,
    burleyProfile,
    buildSeparableKernel,
    kKernelExtent,
    type SeparableKernel,
} from "../src/SubsurfaceScattering/BurleyProfile.js";
import { SubsurfaceProfiles, kDefaultScatterDistance } from "../src/SubsurfaceScattering/SubsurfaceProfiles.js";
import { SubsurfaceScattering } from "../src/SubsurfaceScattering/SubsurfaceScattering.js";
import { MaterialMatch } from "../src/Stylize/CharacterStyleBindings.js";

/** Midpoint-rule integral of f over [a, b] in `steps` steps. */
function integrate(f: (x: number) => number, a: number, b: number, steps: number): number {
    const h = (b - a) / steps;
    let sum = 0;
    for (let step = 0; step < steps; step++) sum += f(a + (step + 0.5) * h);
    return sum * h;
}

function channelSum(kernel: SeparableKernel, channel: number): number {
    return kernel.weights.reduce((total, weights) => total + weights[channel]!, 0);
}

// Material names of a typical character export, indexed by material id.
const kCharacterMaterials = ["Stage_Floor", "Body_SKIN", "Face_Skin", "Shirt_Cloth", "Eye_Iris"];

describe("Burley profile", () => {
    it("integrates to 1 over the plane for any scatter distance", () => {
        for (const d of [0.001, 0.5, 3]) {
            // Substituting r = d u makes the integrand 2 pi u R(d u) d^2 independent of the scale; 60 d holds all but 1e-9.
            const total = integrate((u) => 2 * Math.PI * u * burleyProfile(d * u, d) * d * d, 0, 60, 200000);
            expect(total).toBeCloseTo(1, 6);
        }
    });

    it("has a 1D marginal that is the line integral of the 2D profile and holds half the energy on each side", () => {
        const d = 0.25;
        for (const x of [0.05, 0.3, 1.2]) {
            const lineIntegral = 2 * integrate((y) => burleyProfile(Math.hypot(x, y), d), 0, 60 * d, 400000);
            expect(burleyMarginal(x, d)).toBeCloseTo(lineIntegral, 6);
        }
        expect(burleyMarginalCdf(Infinity, d)).toBe(0.5);
        expect(burleyMarginalCdf(1e3, d)).toBeCloseTo(0.5, 12);
        expect(burleyMarginalCdf(-0.4, d)).toBe(-burleyMarginalCdf(0.4, d));
        // The CDF is the integral of the marginal; substituting x = 0.4 s^2 removes the marginal's log singularity at 0.
        const integral = integrate((s) => burleyMarginal(0.4 * s * s, d) * 0.8 * s, 0, 1, 4000);
        expect(burleyMarginalCdf(0.4, d)).toBeCloseTo(integral, 6);
    });
});

describe("separable kernel", () => {
    it("has weights that sum to 1 in every channel, for every tap count", () => {
        for (const sampleCount of [3, 9, 25, 63]) {
            const kernel = buildSeparableKernel([0.02, 0.008, 0.003], sampleCount);
            expect(kernel.offsets).toHaveLength(sampleCount);
            for (let channel = 0; channel < 3; channel++) expect(channelSum(kernel, channel)).toBeCloseTo(1, 12);
        }
    });

    it("is symmetric, centred on tap 0 and reaches kKernelExtent times the largest scatter distance", () => {
        const kernel = buildSeparableKernel([0.01, 0.04, 0.02], 11);
        expect(kernel.radius).toBeCloseTo(kKernelExtent * 0.04, 12);
        expect(kernel.offsets[5]).toBe(0);
        expect(kernel.offsets[10]).toBeCloseTo(kernel.radius, 12);
        for (let tap = 0; tap < 11; tap++) {
            expect(kernel.offsets[tap]).toBeCloseTo(-kernel.offsets[10 - tap]!, 12);
            for (let channel = 0; channel < 3; channel++)
                expect(kernel.weights[tap]![channel]).toBeCloseTo(kernel.weights[10 - tap]![channel]!, 12);
        }
        // Taps crowd near the centre, where the profile peaks.
        expect(kernel.offsets[6]! - kernel.offsets[5]!).toBeLessThan(kernel.offsets[10]! - kernel.offsets[9]!);
    });

    it("keeps more weight on the centre tap for channels that scatter less, and all of it for a channel that does not", () => {
        const kernel = buildSeparableKernel([0.02, 0.005, 0], 25);
        const center = kernel.weights[12]!;
        expect(center[0]).toBeLessThan(center[1]);
        expect(center[2]).toBe(1);
        expect(kernel.weights.filter((_, tap) => tap !== 12).every((weights) => weights[2] === 0)).toBe(true);
    });

    it("degenerates to the identity when nothing scatters, and rejects invalid inputs", () => {
        const kernel = buildSeparableKernel([0, 0, 0], 5);
        expect(kernel.radius).toBe(0);
        expect(kernel.weights[2]).toEqual([1, 1, 1]);
        expect(() => buildSeparableKernel([0.01, 0.01, 0.01], 4)).toThrow(/odd integer >= 3/);
        expect(() => buildSeparableKernel([0.01, -1, 0.01], 5)).toThrow(/finite and >= 0/);
    });
});

describe("SubsurfaceProfiles", () => {
    it("selects a character's skin materials by name fragment, ignoring case, with defaults for omitted fields", () => {
        const profiles = SubsurfaceProfiles.fromValue([{ material: "skin", match: "NameContains" }]);
        expect(profiles.resolveNames(kCharacterMaterials).profileOfMaterial).toEqual([-1, 0, 0, -1, -1]);
        expect(profiles.bindings[0]!.scatterDistance).toEqual(kDefaultScatterDistance);
        expect(profiles.bindings[0]!.strength).toBe(1);
    });

    it("lets later bindings override earlier ones and selects by exact name or index", () => {
        const profiles = SubsurfaceProfiles.fromValue([
            { material: "skin", match: "NameContains", scatterDistance: [0.01, 0.004, 0.002] },
            { material: "Face_Skin", strength: 0.5 },
            { material: 4, scatterDistance: [0.001, 0.001, 0.001] },
        ]);
        expect(profiles.bindings[1]!.match).toBe(MaterialMatch.Name);
        expect(profiles.bindings[2]!.match).toBe(MaterialMatch.Index);
        expect(profiles.resolveNames(kCharacterMaterials).profileOfMaterial).toEqual([-1, 0, 1, -1, 2]);
    });

    it("round-trips through the property form", () => {
        const value = [{ material: "wax", match: "NameContains", scatterDistance: [0.03, 0.02, 0.01], strength: 0.75 }];
        expect(SubsurfaceProfiles.fromValue(value).toValue()).toEqual(value);
    });

    it("reports a selector that matches no material when resolved", () => {
        const profiles = SubsurfaceProfiles.fromValue([{ material: "Skin_Body" }]);
        expect(() => profiles.resolveNames(kCharacterMaterials)).toThrow('Name selector "Skin_Body" matches no material');
    });

    it("rejects invalid entries with a message naming the entry", () => {
        expect(() => SubsurfaceProfiles.fromValue({ material: "skin" })).toThrow("the profiles must be a list");
        expect(() => SubsurfaceProfiles.fromValue([{ material: "skin", radius: 2 }])).toThrow("profiles[0] has unknown key 'radius'");
        expect(() => SubsurfaceProfiles.fromValue([{ material: "skin", match: "Contains" }])).toThrow(
            /profiles\[0\]\.match must be one of/,
        );
        expect(() => SubsurfaceProfiles.fromValue([{ material: "skin", scatterDistance: [0.1, 2, 0.1] }])).toThrow(
            /profile 0 scatterDistance must be three numbers in \[0, 1\]/,
        );
        expect(() => SubsurfaceProfiles.fromValue([{ material: "skin", strength: 1.5 }])).toThrow(
            /strength must be a finite number in \[0, 1\]/,
        );
        expect(() => SubsurfaceProfiles.fromValue([{ material: 1.5 }])).toThrow(/non-negative integer material index/);
    });
});

describe("SubsurfaceScattering properties", () => {
    // Property handling touches no GPU object, so a placeholder device is enough.
    const kNoDevice = {} as unknown as Device;

    it("reads every property and reports them back unchanged", () => {
        const profiles = [{ material: "skin", match: "NameContains", scatterDistance: [0.01, 0.004, 0.002], strength: 1 }];
        const pass = new SubsurfaceScattering(kNoDevice, new Properties({ profiles, strength: 0.6, sampleCount: 15 }));
        expect(pass.getProperties().toJSON()).toEqual({ profiles, strength: 0.6, sampleCount: 15 });
        expect(pass.profiles.bindings).toHaveLength(1);
    });

    it("rejects an invalid update as a whole and keeps the previous state", () => {
        const pass = new SubsurfaceScattering(kNoDevice, new Properties({ strength: 0.5 }));
        const before = JSON.stringify(pass.getProperties().toJSON());
        expect(() => pass.setProperties(new Properties({ strength: 0.9, sampleCount: 16 }))).toThrow("property 'sampleCount' must be odd");
        expect(() => pass.setProperties(new Properties({ strength: 0.9, sampleCount: 65 }))).toThrow(/an integer in \[3, 63\]/);
        expect(() => pass.setProperties(new Properties({ strength: 0.9, profiles: [{ material: "" }] }))).toThrow(
            /property 'profiles' is invalid: .*non-empty material name/,
        );
        expect(() => pass.setProperties(new Properties({ strength: 0.9, radius: 3 }))).toThrow("unknown property 'radius'");
        expect(JSON.stringify(pass.getProperties().toJSON())).toBe(before);
    });
});
