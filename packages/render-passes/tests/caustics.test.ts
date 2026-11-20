/** Caustics CPU model: settings validation, the emission and map layout, fixed-point flux, slab and water optics. */
import { describe, expect, it } from "vitest";
import { Properties, seededUniform } from "@web-falcor/falcor";
import { causticsProperties, kDefaultCausticsSettings, kMaxPhotonGrid, readCausticsSettings } from "../src/Caustics/CausticsSettings.js";
import {
    causticCell,
    causticsLayout,
    irradiancePerCount,
    kFluxFixedPointScale,
    photonAimPlanar,
    quantizeThroughput,
    slabTransmittance,
    traceWaterPhoton,
    type PhotonWater,
} from "../src/Caustics/CausticsOptics.js";
import { fresnelDielectric } from "../src/Glass/GlassOptics.js";
import { resolveWaterWaves, waterPlaneBasis } from "../src/Water/WaterWaves.js";

const kYUp = waterPlaneBasis([0, 1, 0]);

/** A 4 m square receiver at y = 0 with 2 x 2 unjittered photons per map cell. */
const kGridSettings = readCausticsSettings(
    new Properties({ extent: [4, 4], resolution: 64, photonGrid: 128, emissionMargin: 0, jitter: 0 }),
    kDefaultCausticsSettings,
);

describe("Caustics settings", () => {
    it("reads scalars, vectors and the WaterSurface record, whose time follows the pass's time", () => {
        const settings = readCausticsSettings(
            new Properties({
                strength: 2,
                center: [1, 0.5, -2],
                extent: [3, 6],
                time: 4,
                waterEnabled: true,
                water: { height: 1.5, waveSource: "Explicit", waves: [{ wavelength: 2, amplitude: 0.05, direction: [1, 0, 0] }], time: 99 },
            }),
            kDefaultCausticsSettings,
        );
        expect(settings.strength).toBe(2);
        expect(settings.center).toEqual([1, 0.5, -2]);
        expect(settings.extent).toEqual([3, 6]);
        expect(settings.water.height).toBe(1.5);
        expect(settings.water.waves).toHaveLength(1);
        expect(settings.water.time).toBe(4);
        // A later time-only update moves the water clock too.
        expect(readCausticsSettings(new Properties({ time: 7 }), settings).water.time).toBe(7);
    });

    it("round-trips through getProperties' form", () => {
        const settings = readCausticsSettings(new Properties({ seed: 9, waterEnabled: true }), kDefaultCausticsSettings);
        expect(readCausticsSettings(causticsProperties(settings), kDefaultCausticsSettings)).toEqual(settings);
    });

    it("rejects invalid values, unknown names and invalid water records with a message naming the property", () => {
        const read = (values: Record<string, unknown>) => () =>
            readCausticsSettings(new Properties(values as never), kDefaultCausticsSettings);
        expect(read({ strength: -1 })).toThrow(/strength/);
        expect(read({ photonGrid: kMaxPhotonGrid + 1 })).toThrow(/photonGrid/);
        expect(read({ upAxis: [0, 0, 0] })).toThrow(/upAxis/);
        expect(read({ receiverRange: [-1, 1] })).toThrow(/receiverRange/);
        expect(read({ water: { ior: 5 } })).toThrow(/water.*ior/);
        expect(read({ water: "pool" })).toThrow(/water/);
        expect(read({ photons: 10 })).toThrow(/unknown property 'photons'/);
    });

    it("bounds the photon grid so no 32-bit cell counter can overflow", () => {
        expect(kMaxPhotonGrid * kMaxPhotonGrid * kFluxFixedPointScale).toBeLessThan(2 ** 32);
    });
});

describe("Caustics layout and flux", () => {
    it("grows the emission rectangle by the margin and divides it into photon tiles", () => {
        const settings = readCausticsSettings(
            new Properties({ center: [1, 2, 3], extent: [4, 2], emissionMargin: 0.25 }),
            kDefaultCausticsSettings,
        );
        const layout = causticsLayout(settings);
        // y up: tangent +x, bitangent -z, so the centre's planar coordinates are (1, -3) at height 2.
        expect(layout.planeHeight).toBe(2);
        expect(layout.regionMin).toEqual([-1, -4]);
        expect(layout.emissionSize).toEqual([6, 3]);
        expect(layout.emissionMin).toEqual([-2, -4.5]);
        expect(layout.tileArea).toBeCloseTo(18 / 1024 ** 2, 15);
    });

    it("aims unjittered photons at tile centres and jittered ones at the H09 draws within their tile", () => {
        const layout = causticsLayout(kGridSettings);
        expect(photonAimPlanar(layout, 0, 0, 0, 0)).toEqual([-2 + 4 / 256, -2 + 4 / 256]);
        const jittered = photonAimPlanar(layout, 3, 5, 7, 1);
        const index = 5 * 128 + 3;
        expect(jittered[0]).toBeCloseTo(-2 + ((3.5 + seededUniform(7, index, 0) - 0.5) / 128) * 4, 12);
        expect(jittered[1]).toBeCloseTo(-2 + ((5.5 + seededUniform(7, index, 1) - 0.5) / 128) * 4, 12);
    });

    it("finds map cells and rejects points outside the receiver rectangle", () => {
        const layout = causticsLayout(kGridSettings);
        expect(causticCell(layout, [-2, -2])).toEqual([0, 0]);
        expect(causticCell(layout, [1.99, 0.01])).toEqual([63, 32]);
        expect(causticCell(layout, [2, 0])).toBeNull();
        expect(causticCell(layout, [0, -2.01])).toBeNull();
    });

    it("quantises throughput to clamped fixed-point counts", () => {
        expect(quantizeThroughput(1)).toBe(kFluxFixedPointScale);
        expect(quantizeThroughput(1.7)).toBe(kFluxFixedPointScale);
        expect(quantizeThroughput(-0.2)).toBe(0);
        expect(quantizeThroughput(0.5)).toBe(512);
    });

    it("turns an unfocused beam into the light's irradiance on the plane (E cos theta)", () => {
        const layout = causticsLayout(kGridSettings);
        const direction: [number, number, number] = [0.6 / Math.hypot(0.6, 1), -1 / Math.hypot(0.6, 1), 0];
        const perCount = irradiancePerCount(layout, [2, 1, 0.5], direction);
        // Four photons of throughput 1 per cell.
        const cell = perCount.map((value) => 4 * kFluxFixedPointScale * value);
        const cosine = 1 / Math.hypot(0.6, 1);
        expect(cell[0]).toBeCloseTo(2 * cosine, 12);
        expect(cell[2]).toBeCloseTo(0.5 * cosine, 12);
        expect(irradiancePerCount(layout, [1, 1, 1], [0, 1, 0])).toEqual([0, 0, 0]);
    });
});

describe("Caustics optics", () => {
    it("transmits (1 - F0)^2 through a flat slab at normal incidence and less at grazing angles", () => {
        expect(slabTransmittance(1, 1.5)).toBeCloseTo(0.96 * 0.96, 12);
        expect(slabTransmittance(0.2, 1.5)).toBeLessThan(slabTransmittance(0.8, 1.5));
        expect(slabTransmittance(0.5, 1)).toBe(1);
    });

    const water = (amplitude: number): PhotonWater => ({
        basis: kYUp,
        level: 1,
        waves: resolveWaterWaves(kYUp, [{ wavelength: 0.5, amplitude, direction: [1, 0, 0], speed: 0.4, steepness: 0, phase: 0 }], 1),
        time: 0,
        ior: 1.33,
        absorption: [0.5, 0, 0],
    });

    it("lets flat water pass a vertical photon straight down with the Fresnel and Beer-Lambert losses", () => {
        const layout = causticsLayout(kGridSettings);
        const landing = traceWaterPhoton(layout, water(0), [0.3, -0.7], [0, -1, 0], 10)!;
        expect(landing.planar[0]).toBeCloseTo(0.3, 12);
        expect(landing.planar[1]).toBeCloseTo(-0.7, 12);
        const transmitted = 1 - fresnelDielectric(1, 1 / 1.33);
        expect(landing.throughput[0]).toBeCloseTo(transmitted * Math.exp(-0.5), 12);
        expect(landing.throughput[1]).toBeCloseTo(transmitted, 12);
    });

    it("focuses a sine wave's photons under its crests", () => {
        const layout = causticsLayout(kGridSettings);
        const landings: number[] = [];
        for (let i = 0; i < 2000; i++) {
            const x = -0.25 + (i + 0.5) / 4000;
            landings.push(traceWaterPhoton(layout, water(0.02), [x, 0], [0, -1, 0], 10)!.planar[0]);
        }
        // Photons from one wavelength [-0.25, 0.25) gather towards the crest at x = lambda / 4 = 0.125.
        const near = landings.filter((x) => Math.abs(x - 0.125) < 0.05).length;
        expect(near / landings.length).toBeGreaterThan(2 * (0.1 / 0.5));
    });
});
