/**
 * A221 review fix B5: the FLIPPass HDR auto-exposure solve must never store a non-finite value, so getProperties() always
 * round-trips. The solve is the pure helper solveAutoExposure; the pass path is driven through the private
 * computeExposureParameters (the readback that normally calls it needs a GPU). ComputePass.create is stubbed as in
 * property-contract-b8.test.ts so the pass constructs under the stub device.
 */

import { afterAll, describe, expect, it, vi } from "vitest";
import { ComputePass, Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { FLIPToneMapperType, computeMedianMax, solveAutoExposure } from "../src/index.js";
import { kStubDevice } from "./helpers/propertyContract.js";

vi.spyOn(ComputePass, "create").mockImplementation(() => ({}) as ComputePass);
afterAll(() => vi.restoreAllMocks());

type Rec = Record<string, PropertyValue>;
const make = (props: Rec = {}) => createPass(kStubDevice, "FLIPPass", new Properties(props));
const json = (p: ReturnType<typeof make>) => p.getProperties().toJSON() as Rec;
const solve = (p: ReturnType<typeof make>, median: number, max: number) =>
    (p as unknown as { computeExposureParameters(m: number, x: number): void }).computeExposureParameters(median, max);

/** The pre-fix computation, verbatim, as the oracle for valid inputs. */
function oldSolve(toneMapper: FLIPToneMapperType, Ymedian: number, Ymax: number) {
    let tm: number[];
    if (toneMapper === FLIPToneMapperType.Reinhard) tm = [0, 1, 0, 0, 1, 1];
    else if (toneMapper === FLIPToneMapperType.ACES) tm = [0.6 * 0.6 * 2.51, 0.6 * 0.03, 0, 0.6 * 0.6 * 2.43, 0.6 * 0.59, 0.14];
    else tm = [0.231683, 0.013791, 0, 0.18, 0.3, 0.018];
    const t = 0.85;
    const a = tm[0]! - t * tm[3]!;
    const b = tm[1]! - t * tm[4]!;
    const c = tm[2]! - t * tm[5]!;
    let xMax: number;
    if (a === 0) xMax = -c / b;
    else {
        const d1 = -0.5 * (b / a);
        xMax = d1 + Math.sqrt(d1 * d1 - c / a);
    }
    const startExposure = Math.log2(xMax / Ymax);
    const stopExposure = Math.log2(xMax / Ymedian);
    const numExposures = Math.max(2, Math.ceil(stopExposure - startExposure));
    const exposureDelta = (stopExposure - startExposure) / (numExposures - 1);
    return { startExposure, stopExposure, exposureDelta, numExposures };
}

describe("FLIPPass auto-exposure degenerate references (B5)", () => {
    const tms = [FLIPToneMapperType.ACES, FLIPToneMapperType.Hable, FLIPToneMapperType.Reinhard];

    it("matches the pre-fix computation for valid inputs", () => {
        const samples: [number, number][] = [[0.5, 4], [0.01, 100], [1, 1], [2.25, 3], [1e-3, 1e3], [0.18, 12.5]];
        for (const tm of tms) {
            for (const [median, max] of samples) expect(solveAutoExposure(tm, median, max)).toEqual(oldSolve(tm, median, max));
        }
    });

    it("returns null when the solve is not finite", () => {
        for (const tm of tms) {
            expect(solveAutoExposure(tm, 0, 0)).toBeNull();
            expect(solveAutoExposure(tm, 0, 1)).toBeNull();
            expect(solveAutoExposure(tm, 1, 0)).toBeNull();
            expect(solveAutoExposure(tm, -1, 1)).toBeNull();
            expect(solveAutoExposure(tm, NaN, 1)).toBeNull();
            expect(solveAutoExposure(tm, 1, Infinity)).toBeNull();
        }
    });

    it("a black reference leaves finite, round-trippable properties (and keeps the previous values)", () => {
        const [median, max] = computeMedianMax(new Float32Array(64)); // all-black luminance
        expect([median, max]).toEqual([0, 0]);
        for (const tm of ["ACES", "Hable", "Reinhard"]) {
            const pass = make({ isHDR: true, toneMapper: tm });
            const before = json(pass);
            solve(pass, median, max);
            const after = json(pass);
            expect(after).toEqual(before);
            for (const key of ["startExposure", "stopExposure", "numExposures"]) expect(Number.isFinite(after[key] as number)).toBe(true);
            expect(() => make(after)).not.toThrow();
            expect(json(make(after))).toEqual(after);
            pass.setProperties(new Properties(after));
        }
    });

    it("a mostly black reference with a valid earlier solve keeps the earlier solve", () => {
        const pass = make({ isHDR: true });
        solve(pass, 0.5, 4);
        const good = json(pass);
        expect(Number.isFinite(good.stopExposure as number)).toBe(true);
        solve(pass, 0, 4);
        expect(json(pass)).toEqual(good);
        expect(json(make(good))).toEqual(good);
    });

    it("a valid solve updates the exported properties and round-trips", () => {
        const pass = make({ isHDR: true });
        solve(pass, 0.5, 4);
        const props = json(pass);
        expect(props.numExposures).toBe(oldSolve(FLIPToneMapperType.ACES, 0.5, 4).numExposures);
        expect(json(make(props))).toEqual(props);
    });
});
