/**
 * SurfaceTonalHatching: property validation and the CPU reference of the tonal art map (TonalArtMap.ts): nested
 * levels, row ranks, tone curves, footprint selection, screen-constant coverage across octaves and seeded irregularity.
 */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import {
    SurfaceTonalHatching,
    kDefaultSurfaceTonalHatching,
    parseHatchingColor,
    type SurfaceTonalHatchingSettings,
} from "../src/SurfaceHatching/SurfaceTonalHatching.js";
import {
    HatchingToneCurve,
    hatchRowRank,
    hatchingDarkness,
    hatchingInk,
    selectUvDifference,
    tamLevelCoverage,
    tamLevelFractions,
    tamLevelInk,
    tamLevelNominalCoverage,
    type HatchingFootprint,
    type HatchingStrokeSettings,
    type HatchingUv,
} from "../src/SurfaceHatching/TonalArtMap.js";

function makePass(properties: Record<string, unknown> = {}): SurfaceTonalHatching {
    // The pass needs a device only to execute; property handling runs without one.
    return new SurfaceTonalHatching(null as never, new Properties(properties as ConstructorParameters<typeof Properties>[0]));
}

/** A deterministic sequence in [0, 1) for sampling points (a 32-bit LCG, Numerical Recipes constants). */
function makeSequence(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 4294967296;
    };
}

/** An isotropic footprint whose rows are `spacing` pixels apart at octave `octave` (any stroke angle). */
function isotropicFootprint(spacing: number, octave: number): HatchingFootprint {
    const uvPerPixel = 1 / (spacing * Math.pow(2, octave));
    return { dx: [uvPerPixel, 0], dy: [0, uvPerPixel] };
}

/** A random, mildly anisotropic and rotated footprint around a continuous octave. */
function randomFootprint(next: () => number, spacing: number): HatchingFootprint {
    const scale = 1 / (spacing * Math.pow(2, 1 + 6 * next()));
    const rotation = 2 * Math.PI * next();
    const stretch = 1 + next();
    const dx: HatchingUv = [Math.cos(rotation) * scale, Math.sin(rotation) * scale];
    const dy: HatchingUv = [-Math.sin(rotation) * scale * stretch, Math.cos(rotation) * scale * stretch];
    return { dx, dy };
}

const kStrokes: HatchingStrokeSettings = kDefaultSurfaceTonalHatching;

describe("SurfaceTonalHatching properties", () => {
    it("round-trips every property through getProperties, the tone curve by name", () => {
        const pass = makePass({ toneCurve: "Reinhard", levelCount: 4, inkColor: [0.1, 0, 0.2], seed: 7 });
        const properties = pass.getProperties().toJSON() as Record<string, unknown>;
        expect(properties["toneCurve"]).toBe("Reinhard");
        expect(properties["inkColor"]).toEqual([0.1, 0, 0.2]);
        const copy = makePass(properties);
        expect(copy.getProperties().toJSON()).toEqual(properties);
        expect(copy.settings.toneCurve).toBe(HatchingToneCurve.Reinhard);
    });

    it("rejects an invalid update as a whole and keeps the previous state", () => {
        const pass = makePass({ strokeSpacing: 8, lineWidth: 2 });
        const before = JSON.stringify(pass.getProperties().toJSON());
        const invalid: Record<string, unknown>[] = [
            { strength: 0.5, levelCount: 9 },
            { strength: 0.5, toneCurve: "Filmic" },
            { strength: 0.5, toneCurve: 1 },
            { strength: 0.5, inkColor: [1, 1] },
            { strength: 0.5, paperColor: [1, -1, 0] },
            { strength: 0.5, seed: 1.5 },
            { strength: 0.5, lineWidth: 0.5 },
            { strength: 0.5, lineWidth: 9 },
            { strength: 0.5, strokeSpacing: 1 },
            { strength: 0.5, exposure: Number.NaN },
            { strength: 0.5, strenght: 1 },
        ];
        for (const update of invalid) {
            expect(() => pass.setProperties(new Properties(update as ConstructorParameters<typeof Properties>[0]))).toThrow(
                /^SurfaceTonalHatching: /,
            );
            expect(JSON.stringify(pass.getProperties().toJSON())).toBe(before);
        }
    });

    it("checks lineWidth against the strokeSpacing of the same update", () => {
        const pass = makePass({ strokeSpacing: 4, lineWidth: 4 });
        expect(() => pass.setProperties(new Properties({ strokeSpacing: 3 }))).toThrow(
            /lineWidth \(4\) must not exceed strokeSpacing \(3\)/,
        );
        pass.setProperties(new Properties({ strokeSpacing: 3, lineWidth: 2 }));
        expect(pass.settings.lineWidth).toBe(2);
    });

    it("parses linear RGB colours", () => {
        expect(parseHatchingColor([0, 0.5, 2])).toEqual([0, 0.5, 2]);
        expect(() => parseHatchingColor("black")).toThrow(/three finite numbers/);
        expect(() => parseHatchingColor([0, 0, Infinity])).toThrow(/three finite numbers/);
    });
});

describe("TonalArtMap levels", () => {
    it("grows primary and cross fractions with the level, cross-hatching from level 2", () => {
        for (let levelCount = 2; levelCount <= 8; levelCount++) {
            expect(tamLevelFractions(0, levelCount)).toEqual({ primary: 0, cross: 0 });
            expect(tamLevelFractions(1, levelCount).cross).toBe(0);
            expect(tamLevelFractions(levelCount - 1, levelCount).primary).toBe(1);
            if (levelCount > 2) expect(tamLevelFractions(levelCount - 1, levelCount).cross).toBe(1);
            for (let level = 1; level < levelCount; level++) {
                const lighter = tamLevelFractions(level - 1, levelCount);
                const darker = tamLevelFractions(level, levelCount);
                expect(darker.primary).toBeGreaterThanOrEqual(lighter.primary);
                expect(darker.cross).toBeGreaterThanOrEqual(lighter.cross);
                if (level >= 2) expect(darker.cross).toBeGreaterThan(0);
            }
        }
    });

    it("ranks rows by the van der Corput sequence, so sparse levels stay evenly spaced", () => {
        const ranks = Array.from({ length: 8 }, (_, row) => hatchRowRank(row));
        expect(ranks).toEqual([0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]);
        expect(hatchRowRank(-1)).toBe(hatchRowRank(7));
        expect(hatchRowRank(13)).toBe(hatchRowRank(5));
        // The rows below rank 1/2 are every second row, below 1/4 every fourth.
        expect(ranks.map((rank, row) => (rank < 0.5 ? row : -1)).filter((row) => row >= 0)).toEqual([0, 2, 4, 6]);
        expect(ranks.map((rank, row) => (rank < 0.25 ? row : -1)).filter((row) => row >= 0)).toEqual([0, 4]);
    });

    it("nests the levels: a darker level inks at least as much at every point (and level 0 is paper)", () => {
        const next = makeSequence(1);
        for (let levelCount = 2; levelCount <= 8; levelCount++) {
            for (let sample = 0; sample < 400; sample++) {
                const strokes: HatchingStrokeSettings = {
                    ...kStrokes,
                    levelCount,
                    irregularity: next(),
                    seed: Math.floor(next() * 1000),
                    angle: 360 * next() - 180,
                };
                const uv: HatchingUv = [4 * next() - 2, 4 * next() - 2];
                const footprint = randomFootprint(next, strokes.strokeSpacing);
                expect(tamLevelInk(uv, footprint, 0, strokes)).toBe(0);
                for (let level = 1; level < levelCount; level++) {
                    expect(tamLevelInk(uv, footprint, level, strokes)).toBeGreaterThanOrEqual(
                        tamLevelInk(uv, footprint, level - 1, strokes),
                    );
                }
            }
        }
    });

    it("makes the ink of every point non-decreasing and continuous in darkness", () => {
        const next = makeSequence(2);
        for (let sample = 0; sample < 200; sample++) {
            const uv: HatchingUv = [next(), next()];
            const footprint = randomFootprint(next, kStrokes.strokeSpacing);
            let previous = 0;
            for (let step = 0; step <= 200; step++) {
                const ink = hatchingInk(uv, footprint, step / 200, kStrokes).ink;
                expect(ink).toBeGreaterThanOrEqual(previous - 1e-12);
                previous = ink;
            }
            // At a level boundary the bands on both sides agree.
            const boundary = 2 / (kStrokes.levelCount - 1);
            const below = hatchingInk(uv, footprint, boundary - 1e-9, kStrokes).ink;
            const at = hatchingInk(uv, footprint, boundary, kStrokes).ink;
            expect(Math.abs(at - below)).toBeLessThan(1e-6);
            expect(at).toBeCloseTo(tamLevelInk(uv, footprint, 2, kStrokes), 12);
        }
    });

    it("covers the nominal share lineWidth / strokeSpacing per active row family, increasing with the level", () => {
        const regular: HatchingStrokeSettings = { ...kStrokes, irregularity: 0 };
        let previous = 0;
        for (let level = 0; level < regular.levelCount; level++) {
            const coverage = tamLevelCoverage(level, regular, 192);
            const nominal = tamLevelNominalCoverage(level, regular);
            expect(Math.abs(coverage - nominal)).toBeLessThan(0.01);
            if (level > 0) expect(coverage).toBeGreaterThan(previous + 0.03);
            previous = coverage;
        }
        expect(tamLevelNominalCoverage(regular.levelCount - 1, regular)).toBeCloseTo(1 - (1 - 0.25) * (1 - 0.25), 12);
    });
});

describe("TonalArtMap footprint and octaves", () => {
    it("picks the shorter of the forward and backward UV difference, skipping missing neighbours", () => {
        expect(selectUvDifference([0.5, 0.5], [0.51, 0.5], [0.48, 0.5])).toEqual([0.010000000000000009, 0]);
        expect(selectUvDifference([0.5, 0.5], [0.9, 0.5], [0.49, 0.5])).toEqual([0.010000000000000009, 0]);
        expect(selectUvDifference([0.5, 0.5], null, [0.49, 0.5])).toEqual([0.010000000000000009, 0]);
        expect(selectUvDifference([0.5, 0.5], null, null)).toBeNull();
    });

    it("keeps the full-level coverage roughly constant over zoom, including between octaves", () => {
        const regular: HatchingStrokeSettings = { ...kStrokes, irregularity: 0 };
        const nominal = tamLevelNominalCoverage(regular.levelCount - 1, regular);
        const next = makeSequence(3);
        for (const octave of [2, 2.25, 2.5, 2.75, 3, 5.4, 9.9]) {
            const footprint = isotropicFootprint(regular.strokeSpacing, octave);
            let total = 0;
            const kSamples = 20000;
            for (let sample = 0; sample < kSamples; sample++) {
                total += hatchingInk([next() * 8, next() * 8], footprint, 1, regular).ink;
            }
            const coverage = total / kSamples;
            // Between octaves strokes of the fine octave fade in while the coarse ones spread: at most ~6 % above nominal.
            expect(Math.abs(coverage / nominal - 1)).toBeLessThan(0.1);
        }
    });

    it("reports the continuous octave and clamps it for vanishing footprints", () => {
        const sample = hatchingInk([0.3, 0.4], isotropicFootprint(6, 3.5), 0.5, kStrokes);
        expect(sample.primaryOctave).toBeCloseTo(3.5, 12);
        const tiny = hatchingInk([0.3, 0.4], { dx: [1e-30, 0], dy: [0, 1e-30] }, 0.5, kStrokes);
        expect(tiny.primaryOctave).toBe(16);
        const none = hatchingInk([0.3, 0.4], { dx: [0, 0], dy: [0, 0] }, 1, kStrokes);
        expect(none.ink).toBe(0);
    });
});

describe("TonalArtMap tone and irregularity", () => {
    const tone = (settings: Partial<SurfaceTonalHatchingSettings>) => ({ ...kDefaultSurfaceTonalHatching, ...settings });

    it("maps luminance to darkness through the named curve, exposure and contrast", () => {
        const grey = (value: number): [number, number, number] => [value, value, value];
        expect(hatchingDarkness(grey(0), tone({}))).toBe(1);
        expect(hatchingDarkness(grey(1), tone({}))).toBeCloseTo(0, 12);
        expect(hatchingDarkness(grey(0.214), tone({}))).toBeCloseTo(0.5, 2); // sRGB mid grey
        expect(hatchingDarkness(grey(0.25), tone({ toneCurve: HatchingToneCurve.Linear }))).toBeCloseTo(0.75, 12);
        expect(hatchingDarkness(grey(0.25), tone({ toneCurve: HatchingToneCurve.Linear, exposure: 1 }))).toBeCloseTo(0.5, 12);
        expect(hatchingDarkness(grey(1), tone({ toneCurve: HatchingToneCurve.Reinhard }))).toBeCloseTo(0.5, 12);
        expect(hatchingDarkness(grey(0.25), tone({ toneCurve: HatchingToneCurve.Linear, contrast: 2 }))).toBe(1);
        expect(hatchingDarkness(grey(0.4), tone({ toneCurve: HatchingToneCurve.Linear, contrast: 0 }))).toBe(0.5);
        expect(hatchingDarkness([0, 1, 0], tone({ toneCurve: HatchingToneCurve.Linear }))).toBeCloseTo(1 - 0.7152, 12);
        expect(hatchingDarkness(grey(-3), tone({}))).toBe(1);
    });

    it("lets the seed vary the strokes only when irregularity is above 0, and repeats a seed exactly", () => {
        const next = makeSequence(4);
        let changed = 0;
        for (let sample = 0; sample < 2000; sample++) {
            const uv: HatchingUv = [next(), next()];
            const footprint = isotropicFootprint(6, 5.3);
            const ink = (seed: number, irregularity: number) => hatchingInk(uv, footprint, 0.7, { ...kStrokes, seed, irregularity }).ink;
            expect(ink(1, 0)).toBe(ink(2, 0));
            expect(ink(1, 0.8)).toBe(ink(1, 0.8));
            if (ink(1, 0.8) !== ink(2, 0.8)) changed++;
        }
        expect(changed).toBeGreaterThan(200);
    });
});
