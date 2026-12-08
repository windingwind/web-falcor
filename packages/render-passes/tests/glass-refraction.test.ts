/**
 * GlassRefraction CPU side: the optics reference (GlassOptics.ts) that the shader mirrors, checked against closed-form
 * facts of Snell's law, the Fresnel equations and a parallel slab, the fixed ray pattern of rough glass in the
 * ray-traced modes, and the pass's validated, atomic property updates.
 */
import { describe, expect, it } from "vitest";
import { Properties, type Device } from "@web-falcor/falcor";
import {
    beerLambert,
    fresnelDielectric,
    kBlurTapRadius,
    kBlurTapSpacing,
    kGoldenAngle,
    refractDirection,
    roughConeOffsets,
    roughnessBlurTaps,
    slabLateralShift,
    type GlassVector3,
} from "../src/Glass/GlassOptics.js";
import { GlassRefraction } from "../src/Glass/GlassRefraction.js";

const kGlassIor = 1.5;
const kEnteringGlass = 1 / kGlassIor;
const kUp: GlassVector3 = [0, 1, 0];
const kTolerance = 1e-12;

/** A unit direction travelling downwards at `angle` radians from the vertical, in the x-y plane. */
function downwardRay(angle: number): GlassVector3 {
    return [Math.sin(angle), -Math.cos(angle), 0];
}

describe("GlassOptics.refractDirection", () => {
    it("bends the ray towards the normal so that sin(t) = eta sin(i), and keeps it a unit vector", () => {
        const incidentAngle = 0.6;
        const refraction = refractDirection(downwardRay(incidentAngle), kUp, kEnteringGlass);
        const transmitted = refraction.direction!;
        expect(Math.hypot(...transmitted)).toBeCloseTo(1, 12);
        expect(transmitted[0]).toBeCloseTo(kEnteringGlass * Math.sin(incidentAngle), 12);
        expect(-transmitted[1]).toBeCloseTo(refraction.cosTransmitted, 12);
        expect(transmitted[2]).toBe(0);
    });

    it("passes a ray at normal incidence and an index-matched interface through unchanged", () => {
        expect(refractDirection([0, -1, 0], kUp, kEnteringGlass).direction).toEqual([0, -1, 0]);
        const oblique = downwardRay(1.1);
        expect(refractDirection(oblique, kUp, 1)).toEqual({ direction: oblique, cosTransmitted: Math.cos(1.1) });
    });

    it("reports total internal reflection beyond the critical angle when leaving the glass", () => {
        const criticalAngle = Math.asin(1 / kGlassIor);
        expect(refractDirection(downwardRay(criticalAngle + 0.01), kUp, kGlassIor).direction).toBeNull();
        expect(refractDirection(downwardRay(criticalAngle - 0.01), kUp, kGlassIor).direction).not.toBeNull();
    });
});

describe("GlassOptics.fresnelDielectric", () => {
    it("gives ((n - 1) / (n + 1))^2 at normal incidence: 4% for glass", () => {
        expect(fresnelDielectric(1, kEnteringGlass)).toBeCloseTo(0.04, 12);
    });

    it("rises monotonically to total reflection at grazing incidence", () => {
        let previous = fresnelDielectric(1, kEnteringGlass);
        for (let angle = 0.1; angle < Math.PI / 2; angle += 0.1) {
            const reflectance = fresnelDielectric(Math.cos(angle), kEnteringGlass);
            expect(reflectance).toBeGreaterThanOrEqual(previous - kTolerance);
            previous = reflectance;
        }
        expect(fresnelDielectric(0, kEnteringGlass)).toBeCloseTo(1, 12);
    });

    it("is reciprocal: entering and leaving along the same path reflect the same share", () => {
        const cosIncident = Math.cos(0.7);
        const cosTransmitted = refractDirection(downwardRay(0.7), kUp, kEnteringGlass).cosTransmitted;
        expect(fresnelDielectric(cosTransmitted, kGlassIor)).toBeCloseTo(fresnelDielectric(cosIncident, kEnteringGlass), 12);
    });

    it("reflects nothing at an index-matched interface and everything under total internal reflection", () => {
        expect(fresnelDielectric(0.3, 1)).toBe(0);
        expect(fresnelDielectric(Math.cos(1.2), kGlassIor)).toBe(1);
    });
});

describe("GlassOptics.slabLateralShift", () => {
    it("displaces the ray by t (tan i - tan t) along the surface, the textbook parallel-slab result", () => {
        const thickness = 0.3;
        const incidentAngle = 0.8;
        const incident = downwardRay(incidentAngle);
        const refraction = refractDirection(incident, kUp, kEnteringGlass);
        const shift = slabLateralShift(incident, refraction, Math.cos(incidentAngle), thickness);
        const transmittedAngle = Math.asin(kEnteringGlass * Math.sin(incidentAngle));
        expect(shift[1]).toBeCloseTo(0, 12);
        expect(shift[0]).toBeCloseTo(thickness * (Math.tan(transmittedAngle) - Math.tan(incidentAngle)), 12);
        // The perpendicular distance between the incoming and outgoing rays: t sin(i - t) / cos(t).
        const perpendicular = Math.abs(shift[0]) * Math.cos(incidentAngle);
        expect(perpendicular).toBeCloseTo((thickness * Math.sin(incidentAngle - transmittedAngle)) / Math.cos(transmittedAngle), 12);
    });

    it("is zero at normal incidence and for an index-matched slab", () => {
        const straightDown: GlassVector3 = [0, -1, 0];
        expect(slabLateralShift(straightDown, refractDirection(straightDown, kUp, kEnteringGlass), 1, 0.3)).toEqual([0, 0, 0]);
        const oblique = downwardRay(0.9);
        const shift = slabLateralShift(oblique, refractDirection(oblique, kUp, 1), Math.cos(0.9), 0.3);
        expect(shift.every((component) => component === 0)).toBe(true);
    });
});

describe("GlassOptics.beerLambert and roughnessBlurTaps", () => {
    it("attenuates each channel by exp(-sigma d) and leaves clear glass untouched", () => {
        const transmittance = beerLambert([0, 1, 2], 0.5);
        expect(transmittance).toEqual([1, Math.exp(-0.5), Math.exp(-1)]);
        expect(beerLambert([0, 0, 0], 10)).toEqual([1, 1, 1]);
    });

    it("uses one tap for smooth glass and a normalised, symmetric Gaussian grid otherwise", () => {
        expect(roughnessBlurTaps(0)).toEqual([{ offsetX: 0, offsetY: 0, weight: 1 }]);
        const sigma = 4;
        const taps = roughnessBlurTaps(sigma);
        expect(taps).toHaveLength((2 * kBlurTapRadius + 1) ** 2);
        expect(taps.reduce((sum, tap) => sum + tap.weight, 0)).toBeCloseTo(1, 12);
        const farthest = kBlurTapRadius * kBlurTapSpacing * sigma;
        expect(Math.max(...taps.map((tap) => tap.offsetX))).toBeCloseTo(farthest, 12);
        expect(taps[0]!.weight).toBeCloseTo(taps[taps.length - 1]!.weight, 12);
        const center = taps[(taps.length - 1) / 2]!;
        expect(center.offsetX === 0 && center.offsetY === 0).toBe(true);
        expect(Math.max(...taps.map((tap) => tap.weight))).toBe(center.weight);
    });
});

describe("GlassOptics.roughConeOffsets", () => {
    it("is the unperturbed ray for one ray", () => {
        expect(roughConeOffsets(1)).toEqual([{ x: 0, y: 0 }]);
    });

    it("spreads the rays over the unit disc on a Vogel spiral, centred on the ray", () => {
        const count = 16;
        const offsets = roughConeOffsets(count);
        expect(offsets).toHaveLength(count);
        offsets.forEach((offset, k) => {
            expect(Math.hypot(offset.x, offset.y)).toBeCloseTo(Math.sqrt((k + 0.5) / count), 12);
            expect(Math.atan2(offset.y, offset.x)).toBeCloseTo(Math.atan2(Math.sin(k * kGoldenAngle), Math.cos(k * kGoldenAngle)), 12);
        });
        expect(Math.max(...offsets.map((offset) => Math.hypot(offset.x, offset.y)))).toBeLessThan(1);
        // Equal-area rings and the golden-angle turn put the pattern's centroid near the ray: no directional bias.
        const meanX = offsets.reduce((sum, offset) => sum + offset.x, 0) / count;
        const meanY = offsets.reduce((sum, offset) => sum + offset.y, 0) / count;
        expect(Math.hypot(meanX, meanY)).toBeLessThan(0.1);
    });

    it("turns the whole pattern by the per-pixel rotation without changing the radii", () => {
        const rotation = 1.25;
        const turned = roughConeOffsets(8, rotation);
        roughConeOffsets(8).forEach((offset, k) => {
            const expectedX = offset.x * Math.cos(rotation) - offset.y * Math.sin(rotation);
            const expectedY = offset.x * Math.sin(rotation) + offset.y * Math.cos(rotation);
            expect(turned[k]!.x).toBeCloseTo(expectedX, 12);
            expect(turned[k]!.y).toBeCloseTo(expectedY, 12);
        });
    });
});

describe("GlassRefraction properties", () => {
    // Property handling never touches the device.
    const kNoDevice = {} as Device;

    it("defaults to a ray-traced background and reflection, material-driven 5 cm slabs and full strength, and round-trips", () => {
        const pass = new GlassRefraction(kNoDevice, new Properties({}));
        expect(pass.getProperties().toJSON()).toEqual({
            requirePrefiltered: false,
            skySpecularSamples: 256,
            skySpecularSeed: 0,
            skyGridSize: 4,
            backgroundSource: "RayTraced",
            reflectionSource: "RayTraced",
            roughRays: 4,
            thicknessModel: "Material",
            thickness: 0.05,
            backgroundDistance: 2,
            roughnessBlur: 8,
            offscreen: "Clamp",
            alphaBlendRays: "Stochastic",
            envReflection: true,

            shadowsThroughGlass: false,
            skyVisibility: true,
            strength: 1,
        });
        pass.setProperties(new Properties({ thicknessModel: "Slab", thickness: 0.3, offscreen: "EnvMap", strength: 0.5 }));
        // The batch-6 screen-space behaviour is one property update away.
        pass.setProperties(new Properties({ backgroundSource: "ScreenSpace", reflectionSource: "EnvMap", roughRays: 1 }));
        const changed = pass.getProperties();
        expect(changed.get("thicknessModel")).toBe("Slab");
        expect(changed.get("backgroundSource")).toBe("ScreenSpace");
        pass.setProperties(changed);
        expect(pass.getProperties().toJSON()).toEqual(changed.toJSON());
    });

    it("alphaBlendRays is a validated enum: Stochastic (default) or Cutout (A485)", () => {
        const pass = new GlassRefraction(kNoDevice, new Properties({}));
        expect(pass.getProperties().get("alphaBlendRays")).toBe("Stochastic");
        pass.setProperties(new Properties({ alphaBlendRays: "Cutout" }));
        expect(pass.getProperties().get("alphaBlendRays")).toBe("Cutout");
        expect(() => pass.setProperties(new Properties({ alphaBlendRays: "Blend" }))).toThrow(/alphaBlendRays/);
        expect(pass.getProperties().get("alphaBlendRays")).toBe("Cutout");
    });

    it("rejects an invalid update as a whole and names the property", () => {
        const pass = new GlassRefraction(kNoDevice, new Properties({ thickness: 0.2 }));
        const before = JSON.stringify(pass.getProperties().toJSON());
        expect(() => pass.setProperties(new Properties({ thickness: 0.4, strength: 2 }))).toThrow(
            "GlassRefraction: property 'strength' must be a finite number in [0, 1], got 2",
        );
        expect(() => pass.setProperties(new Properties({ thicknessModel: 2 }))).toThrow(/one of Material, Thin, Slab/);
        expect(() => pass.setProperties(new Properties({ backgroundSource: "Raster" }))).toThrow(/one of RayTraced, ScreenSpace/);
        expect(() => pass.setProperties(new Properties({ reflectionSource: "Screen" }))).toThrow(/one of RayTraced, EnvMap/);
        expect(() => pass.setProperties(new Properties({ roughRays: 2.5 }))).toThrow(/an integer in \[1, 16\]/);
        expect(() => pass.setProperties(new Properties({ shadowsThroughGlass: "yes" }))).toThrow(/true or false/);
        expect(() => pass.setProperties(new Properties({ backgroundSource: "ScreenSpace", roughRays: 0 }))).toThrow(/roughRays/);
        expect(() => pass.setProperties(new Properties({ ior: 1.5 }))).toThrow(/unknown property 'ior'/);
        expect(JSON.stringify(pass.getProperties().toJSON())).toBe(before);
    });
});
