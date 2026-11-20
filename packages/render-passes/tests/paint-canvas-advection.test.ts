/** PaintCanvasAdvection model: settings validation, the bristle factor, the injection rule and the advection reference. */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import {
    CanvasBoundary,
    PaintCanvasReference,
    injectPaint,
    paintInjectionShare,
    kDefaultPaintCanvasAdvection,
    paintCanvasAdvectionProperties,
    readPaintCanvasAdvectionSettings,
    paintStrokeFactor,
    type PaintCanvasAdvectionSettings,
    type PaintFrame,
    type PaintInputs,
} from "../src/Stylize/PaintCanvasAdvectionModel.js";
import { PropertyReader } from "../src/Utils/PropertyReader.js";

const kPass = "PaintCanvasAdvection";
const kWidth = 32;
const kHeight = 16;
// Pure transport: no re-injection and no bristles, so the canvas only moves.
const kTransportOnly: PaintCanvasAdvectionSettings = {
    ...kDefaultPaintCanvasAdvection,
    injectionRate: 0,
    motionInjection: 0,
    disocclusionInjection: 0,
    strokeJitter: 0,
};

function read(
    update: Record<string, unknown>,
    current: PaintCanvasAdvectionSettings = kDefaultPaintCanvasAdvection,
): PaintCanvasAdvectionSettings {
    const reader = new PropertyReader(kPass, new Properties(update as never));
    const settings = readPaintCanvasAdvectionSettings(reader, current);
    reader.rejectUnknown();
    return settings;
}

/** A frame whose pixel (x, y) is `valueAt(x, y)` in r, g and b (or the given rgba), alpha 1 by default. */
function makeFrame(valueAt: (x: number, y: number) => number | readonly number[], width = kWidth, height = kHeight): PaintFrame {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const value = valueAt(x, y);
            data.set(typeof value === "number" ? [value, value, value, 1] : value, (y * width + x) * 4);
        }
    }
    return { width, height, data };
}

/** A motion-vector frame (previous minus current, UV units) moving every pixel forward by (dx, dy) pixels. */
function uniformMotion(dx: number, dy: number): PaintFrame {
    return makeFrame(() => [-dx / kWidth, -dy / kHeight, 0, 0]);
}

/** Red channel of pixel (x, y). */
function red(frame: PaintFrame, x: number, y: number): number {
    return frame.data[(y * frame.width + x) * 4]!;
}

/** A horizontal ramp: the pixel value is the column index divided by the width. */
const kRamp = makeFrame((x) => x / kWidth);
const kGrey = makeFrame(() => 0.5);

describe("PaintCanvasAdvection settings", () => {
    it("round-trip through the property form", () => {
        const properties = paintCanvasAdvectionProperties(kDefaultPaintCanvasAdvection);
        expect(properties["boundary"]).toBe("Reinject");
        expect(read(properties)).toEqual(kDefaultPaintCanvasAdvection);
    });

    it("apply an update and keep the rest", () => {
        const settings = read({ stepScale: 2.5, boundary: "Clamp", seed: 0xffffffff });
        expect(settings.stepScale).toBe(2.5);
        expect(settings.boundary).toBe(CanvasBoundary.Clamp);
        expect(settings.seed).toBe(0xffffffff);
        expect(settings.injectionRate).toBe(kDefaultPaintCanvasAdvection.injectionRate);
    });

    it("reject invalid values with the property and range named", () => {
        expect(() => read({ stepScale: -0.5 })).toThrow(/stepScale.*\[0, 4\]/);
        expect(() => read({ injectionRate: 1.1 })).toThrow(/injectionRate/);
        expect(() => read({ strokeWidth: 0.5 })).toThrow(/strokeWidth/);
        expect(() => read({ boundary: "Wrap" })).toThrow(/Clamp, Reinject/);
        expect(() => read({ boundary: 1 })).toThrow(/boundary/);
        expect(() => read({ seed: 1.5 })).toThrow(/integer/);
        expect(() => read({ flowWeight: Number.NaN })).toThrow(/flowWeight/);
        expect(() => read({ stepSize: 1 })).toThrow(/unknown property 'stepSize'/);
    });
});

describe("PaintCanvasAdvection terms", () => {
    it("the bristle factor stays within 1 +- strokeJitter, is constant along the motion and repeats per seed", () => {
        const settings = { ...kDefaultPaintCanvasAdvection, strokeJitter: 0.4, strokeWidth: 2, seed: 11 };
        const factors: number[] = [];
        for (let y = 0; y < 64; y++) factors.push(paintStrokeFactor(5, y, 3, 0, settings));
        expect(Math.min(...factors)).toBeGreaterThanOrEqual(0.6);
        expect(Math.max(...factors)).toBeLessThanOrEqual(1.4);
        expect(Math.max(...factors) - Math.min(...factors)).toBeGreaterThan(0.3);
        // Horizontal motion: moving along x stays on the same stroke.
        for (let x = 0; x < 16; x++) expect(paintStrokeFactor(x, 7, 3, 0, settings)).toBe(paintStrokeFactor(0, 7, 3, 0, settings));
        expect(paintStrokeFactor(5, 9, 3, 0, settings)).toBe(paintStrokeFactor(5, 9, 3, 0, { ...settings }));
        const otherSeed = factors.filter((factor, y) => factor !== paintStrokeFactor(5, y, 3, 0, { ...settings, seed: 12 }));
        expect(otherSeed.length).toBeGreaterThan(32);
    });

    it("the bristle factor is 1 without jitter or without motion", () => {
        expect(paintStrokeFactor(3, 4, 2, 1, { ...kDefaultPaintCanvasAdvection, strokeJitter: 0 })).toBe(1);
        expect(paintStrokeFactor(3, 4, 0, 0, kDefaultPaintCanvasAdvection)).toBe(1);
    });

    it("injection grows with distance and speed mismatch, saturates at 1 and is exact at both ends", () => {
        const settings = { ...kDefaultPaintCanvasAdvection, injectionRate: 0.1, motionInjection: 0.02, disocclusionInjection: 0.5 };
        expect(paintInjectionShare(0, 0, settings)).toBeCloseTo(0.1, 12);
        expect(paintInjectionShare(10, 0, settings)).toBeCloseTo(0.3, 12);
        expect(paintInjectionShare(0, 1, settings)).toBeCloseTo(0.6, 12);
        expect(paintInjectionShare(10, 4, settings)).toBe(1);
        expect(injectPaint(0.3, 0.7, 0)).toBe(0.3);
        expect(injectPaint(0.3, 0.7, 1)).toBe(0.7);
        expect(injectPaint(0.3, 0.7, 0.25)).toBeCloseTo(0.4, 12);
    });
});

describe("PaintCanvasReference", () => {
    it("paints the first frame as it is", () => {
        const reference = new PaintCanvasReference(kWidth, kHeight, kDefaultPaintCanvasAdvection);
        expect(reference.step({ source: kRamp, motion: uniformMotion(3, 0) }).data).toEqual(kRamp.data);
    });

    it("a constant motion field translates the canvas by whole pixels per frame; Reinject repaints the uncovered border", () => {
        const reference = new PaintCanvasReference(kWidth, kHeight, kTransportOnly);
        reference.step({ source: kRamp });
        const motion = uniformMotion(3, 0);
        let output = kRamp;
        for (let frame = 0; frame < 4; frame++) output = reference.step({ source: kGrey, motion });
        for (let x = 0; x < kWidth; x++) {
            const expected = x < 12 ? 0.5 : (x - 12) / kWidth;
            expect(red(output, x, 5)).toBe(Math.fround(expected));
        }
    });

    it("the Clamp boundary smears the edge paint in instead", () => {
        const reference = new PaintCanvasReference(kWidth, kHeight, { ...kTransportOnly, boundary: CanvasBoundary.Clamp });
        reference.step({ source: kRamp });
        const output = reference.step({ source: kGrey, motion: uniformMotion(-4, 0) });
        // Motion to the left: the right border reads past the edge and keeps the last column's paint.
        for (let x = 0; x < kWidth; x++) expect(red(output, x, 2)).toBe(Math.fround(Math.min(x + 4, kWidth - 1) / kWidth));
    });

    it("a half-pixel step blends the two neighbouring texels", () => {
        const reference = new PaintCanvasReference(kWidth, kHeight, kTransportOnly);
        reference.step({ source: kRamp });
        const output = reference.step({ source: kGrey, motion: uniformMotion(0.5, 0) });
        // Pixel 10 reads halfway between texels 9 and 10.
        expect(red(output, 10, 3)).toBeCloseTo(9.5 / kWidth, 6);
    });

    it("control flow moves paint like motion vectors of the opposite sign, scaled by flowWeight", () => {
        const byMotion = new PaintCanvasReference(kWidth, kHeight, kTransportOnly);
        const byFlow = new PaintCanvasReference(kWidth, kHeight, { ...kTransportOnly, flowWeight: 2 });
        byMotion.step({ source: kRamp });
        byFlow.step({ source: kRamp });
        // A 4 x 2 control field (forward UV per frame) covers the whole frame by nearest lookup.
        const flow: PaintFrame = {
            width: 4,
            height: 2,
            data: new Float32Array(4 * 2 * 4).map((_, index) => (index % 4 === 0 ? 1 / kWidth : 0)),
        };
        const moved = byMotion.step({ source: kGrey, motion: uniformMotion(2, 0) });
        expect(byFlow.step({ source: kGrey, flow }).data).toEqual(moved.data);
    });

    it("a static frame converges to the source as (1 - injectionRate)^k", () => {
        const settings = { ...kDefaultPaintCanvasAdvection, injectionRate: 0.25 };
        const reference = new PaintCanvasReference(kWidth, kHeight, settings);
        reference.step({ source: makeFrame(() => 1) });
        const target = makeFrame(() => 0.2);
        for (let frame = 1; frame <= 6; frame++) {
            const output = reference.step({ source: target });
            expect(red(output, 4, 4) - 0.2).toBeCloseTo(0.8 * Math.pow(0.75, frame), 6);
        }
    });

    it("speed mismatch repaints paint uncovered behind a moving object", () => {
        // A 6-pixel bright bar moving right by 2 pixels per frame over a dark, static background.
        const barFrame = (left: number): PaintInputs => ({
            source: makeFrame((x) => (x >= left && x < left + 6 ? 1 : 0)),
            motion: makeFrame((x) => (x >= left && x < left + 6 ? [-2 / kWidth, 0, 0, 0] : [0, 0, 0, 0])),
        });
        const withHeuristic = new PaintCanvasReference(kWidth, kHeight, { ...kTransportOnly, disocclusionInjection: 1 });
        const without = new PaintCanvasReference(kWidth, kHeight, kTransportOnly);
        let tracked = barFrame(0).source;
        let smeared = tracked;
        for (let frame = 0; frame < 5; frame++) {
            const inputs = barFrame(2 * frame);
            tracked = withHeuristic.step(inputs);
            smeared = without.step(inputs);
            expect(tracked.data).toEqual(inputs.source.data);
        }
        // Without the heuristic the revealed pixels keep the bar's paint: a smear behind it.
        expect(red(smeared, 2, 0)).toBe(1);
    });

    it("strength 0 returns the source and reset paints the next frame afresh", () => {
        const reference = new PaintCanvasReference(kWidth, kHeight, { ...kDefaultPaintCanvasAdvection, strength: 0 });
        const frame = { ...kRamp, data: kRamp.data.map((value, index) => (index % 4 === 3 ? 0.5 : value)) };
        reference.step({ source: kGrey });
        expect(reference.step({ source: frame, motion: uniformMotion(1, 1) }).data).toEqual(frame.data);
        reference.settings = kDefaultPaintCanvasAdvection;
        reference.reset();
        expect(reference.step({ source: frame, motion: uniformMotion(1, 1) }).data).toEqual(frame.data);
    });
});
