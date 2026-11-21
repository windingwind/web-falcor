/** WaterSurface CPU model: settings validation, the wind wave-set generator, Gerstner height and normal, Fresnel. */
import { describe, expect, it } from "vitest";
import { Properties, seededUniform } from "@web-falcor/falcor";
import {
    WaterReflectionSource,
    WaterWaveSource,
    activeWaves,
    kDefaultWaterSurfaceSettings,
    readWaterSurfaceSettings,
    waterSurfaceProperties,
} from "../src/Water/WaterSurfaceSettings.js";
import {
    deepWaterSpeed,
    evaluateWaterWaves,
    generateWindWaves,
    normalIncidenceReflectance,
    peakWavelength,
    resolveWaterWaves,
    schlickFresnel,
    waterPlaneBasis,
    waveFoldOver,
    type WaterPlanarVector,
    type WaterWaveSpec,
} from "../src/Water/WaterWaves.js";

const kYUp = waterPlaneBasis([0, 1, 0]);

describe("WaterSurface settings", () => {
    it("reads scalars, enums by name, vectors and authored waves", () => {
        const settings = readWaterSurfaceSettings(
            new Properties({
                height: 0.5,
                upAxis: [0, 0, 1],
                waveSource: "Explicit",
                waves: [{ wavelength: 2, amplitude: 0.05, direction: [1, 0, 0] }],
                reflectionSource: "EnvMap",
                absorption: [0.2, 0.1, 0.05],
            }),
            kDefaultWaterSurfaceSettings,
        );
        expect(settings.height).toBe(0.5);
        expect(settings.upAxis).toEqual([0, 0, 1]);
        expect(settings.waveSource).toBe(WaterWaveSource.Explicit);
        expect(settings.reflectionSource).toBe(WaterReflectionSource.EnvMap);
        // Omitted wave fields: steepness 0, phase 0, deep-water speed.
        expect(settings.waves[0]).toEqual({
            wavelength: 2,
            amplitude: 0.05,
            direction: [1, 0, 0],
            speed: deepWaterSpeed(2),
            steepness: 0,
            phase: 0,
        });
        expect(settings.absorption).toEqual([0.2, 0.1, 0.05]);
        expect(settings.opacity).toBe(kDefaultWaterSurfaceSettings.opacity);
    });

    it("round-trips through its property form", () => {
        const settings = readWaterSurfaceSettings(
            new Properties({ windSpeed: 4, seed: 12, foamColour: [1, 0.9, 0.8] }),
            kDefaultWaterSurfaceSettings,
        );
        expect(readWaterSurfaceSettings(waterSurfaceProperties(settings), kDefaultWaterSurfaceSettings)).toEqual(settings);
        expect(waterSurfaceProperties(settings).toJSON()["waveSource"]).toBe("Wind");
    });

    it("rejects invalid, unknown and folding updates with the property named", () => {
        const read = (values: Record<string, unknown>) => () =>
            readWaterSurfaceSettings(new Properties(values as never), kDefaultWaterSurfaceSettings);
        expect(read({ opacity: 2 })).toThrow("WaterSurface: property 'opacity' must be a finite number in [0, 1], got 2");
        expect(read({ skyColour: [1, 1] })).toThrow(/property 'skyColour' must be three finite numbers/);
        expect(read({ upAxis: [0, 0, 0] })).toThrow(/property 'upAxis' must be a non-zero direction/);
        expect(read({ waveSource: "Ocean" })).toThrow(/one of Wind, Explicit/);
        expect(read({ waterLevel: 1 })).toThrow(/unknown property 'waterLevel'/);
        expect(read({ waves: [{ wavelength: 1, amplitude: 0.1, direction: [1, 0, 0], colour: 1 }] })).toThrow(
            /unknown field 'colour' in waves\[0\]/,
        );
        expect(read({ windDirection: [0, 1, 0] })).toThrow(/windDirection/);
        expect(read({ waveSource: "Explicit", waves: [{ wavelength: 1, amplitude: 0.5, direction: [1, 0, 0], steepness: 1 }] })).toThrow(
            /fold over/,
        );
    });
});

describe("WaterSurface wind waves", () => {
    const wind = { windSpeed: 5, windDirection: [1, 0, 0] as [number, number, number], waveCount: 4, seed: 3, choppiness: 0.5 };

    it("is a pure function of the seed", () => {
        expect(generateWindWaves(kYUp, wind)).toEqual(generateWindWaves(kYUp, wind));
        expect(generateWindWaves(kYUp, { ...wind, seed: 4 })).not.toEqual(generateWindWaves(kYUp, wind));
    });

    it("spreads wavelengths over three octaves below the Pierson-Moskowitz peak with deep-water speeds", () => {
        const waves = generateWindWaves(kYUp, wind);
        const peak = peakWavelength(wind.windSpeed);
        // lambda_p = 2 pi U^2 / (0.877^2 g): about 20.8 m at 5 m/s.
        expect(peak).toBeCloseTo((2 * Math.PI * 25) / (0.877 * 0.877 * 9.81), 10);
        waves.forEach((wave, index) => {
            const octaves = -Math.log2(wave.wavelength / peak);
            expect(octaves).toBeCloseTo((3 * (index + seededUniform(wind.seed, index, 0))) / wind.waveCount, 10);
            expect(wave.speed).toBeCloseTo(Math.sqrt((9.81 * wave.wavelength) / (2 * Math.PI)), 10);
            expect(wave.steepness).toBe(wind.choppiness);
        });
    });

    it("heads within 45 degrees of the wind and matches the Cox-Munk mean square slope", () => {
        const waves = resolveWaterWaves(kYUp, generateWindWaves(kYUp, wind), 1);
        for (const wave of waves) expect(Math.acos(wave.direction[0])).toBeLessThanOrEqual(Math.PI / 4 + 1e-12);
        const meanSquareSlope = waves.reduce((total, wave) => total + (wave.wavenumber * wave.amplitude) ** 2 / 2, 0);
        expect(meanSquareSlope).toBeCloseTo(0.003 + 0.00512 * wind.windSpeed, 12);
        expect(waveFoldOver(waves)).toBeLessThan(1);
    });

    it("is what the settings resolve to in Wind mode", () => {
        const settings = readWaterSurfaceSettings(
            new Properties({ windSpeed: 5, seed: 3, waveCount: 4, choppiness: 0.5 }),
            kDefaultWaterSurfaceSettings,
        );
        expect(activeWaves(kYUp, settings)).toEqual(resolveWaterWaves(kYUp, generateWindWaves(kYUp, wind), 1));
    });
});

describe("WaterSurface Gerstner surface", () => {
    const authored: WaterWaveSpec[] = [
        { wavelength: 1.7, amplitude: 0.03, direction: [1, 0, 0.3], speed: 1.2, steepness: 0, phase: 0.3 },
        { wavelength: 0.9, amplitude: 0.015, direction: [-0.4, 0, 1], speed: 0.8, steepness: 0, phase: 1.1 },
    ];
    const waves = resolveWaterWaves(kYUp, authored, 1);

    it("has the exact height-field normal for sine waves (finite differences)", () => {
        const at: WaterPlanarVector = [0.37, -1.2];
        const step = 1e-6;
        const height = (planar: WaterPlanarVector): number => evaluateWaterWaves(kYUp, waves, planar, 2.5).height;
        const slopeTangent = (height([at[0] + step, at[1]]) - height([at[0] - step, at[1]])) / (2 * step);
        const slopeBitangent = (height([at[0], at[1] + step]) - height([at[0], at[1] - step])) / (2 * step);
        // y up: tangent = +x, bitangent = -z, so the normal of h(t1, t2) is (-dh/dt1, 1, dh/dt2) normalised.
        const expected = [-slopeTangent, 1, slopeBitangent];
        const length = Math.hypot(...expected);
        const normal = evaluateWaterWaves(kYUp, waves, at, 2.5).normal;
        normal.forEach((component, axis) => expect(component).toBeCloseTo(expected[axis]! / length, 8));
    });

    it("travels at its phase speed and scales with amplitudeScale", () => {
        const single = resolveWaterWaves(kYUp, [authored[0]!], 1);
        const direction = single[0]!.direction;
        const shift = 1.2 * 0.75;
        const later = evaluateWaterWaves(kYUp, single, [0.1 + shift * direction[0], 0.2 + shift * direction[1]], 0.75).height;
        expect(later).toBeCloseTo(evaluateWaterWaves(kYUp, single, [0.1, 0.2], 0).height, 12);
        const flat = evaluateWaterWaves(kYUp, resolveWaterWaves(kYUp, authored, 0), [0.1, 0.2], 1);
        expect(flat).toEqual({ height: 0, normal: [0, 1, 0] });
    });
});

describe("WaterSurface Fresnel", () => {
    it("reflects about 2 % at normal incidence for IOR 1.33 and everything at grazing incidence", () => {
        const f0 = normalIncidenceReflectance(1.33);
        expect(f0).toBeCloseTo(0.020059, 6);
        expect(schlickFresnel(f0, 1)).toBe(f0);
        expect(schlickFresnel(f0, 0)).toBe(1);
        expect(schlickFresnel(f0, 0.5)).toBeCloseTo(f0 + (1 - f0) / 32, 12);
    });
});
