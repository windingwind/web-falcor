/** CharcoalErasure model: settings validation, tone and paper terms, and the per-redraw canvas rule (erase, ghost, decay). */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import {
    CharcoalCanvasReference,
    PressureCurve,
    canvasDensity,
    charcoalDeposit,
    charcoalErasureProperties,
    charcoalPressure,
    charcoalTone,
    kDefaultCharcoalErasure,
    paperTooth,
    pressureCurve,
    readCharcoalErasureSettings,
    redrawCanvasTexel,
    type CharcoalErasureSettings,
    type CharcoalFrame,
} from "../src/Stylize/CharcoalErasureModel.js";
import { PropertyReader } from "../src/Utils/PropertyReader.js";

const kPass = "CharcoalErasure";
// Ghost tests read densities directly: white paper and black charcoal make the output 1 - density.
const kPlainSheet: CharcoalErasureSettings = {
    ...kDefaultCharcoalErasure,
    grainStrength: 0,
    smudge: 0,
    paperColour: [1, 1, 1],
    charcoalColour: [0, 0, 0],
};

function read(update: Record<string, unknown>, current: CharcoalErasureSettings = kDefaultCharcoalErasure): CharcoalErasureSettings {
    const reader = new PropertyReader(kPass, new Properties(update as never));
    const settings = readCharcoalErasureSettings(reader, current);
    reader.rejectUnknown();
    return settings;
}

/** A white frame with a black square of `size` pixels whose top-left corner is at (left, top). */
function squareFrame(width: number, height: number, left: number, top: number, size: number): CharcoalFrame {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const inside = x >= left && x < left + size && y >= top && y < top + size;
            data.set(inside ? [0, 0, 0, 1] : [1, 1, 1, 1], (y * width + x) * 4);
        }
    }
    return { width, height, data };
}

describe("CharcoalErasure settings", () => {
    it("round-trip through the property form", () => {
        const properties = charcoalErasureProperties(kDefaultCharcoalErasure);
        expect(properties["pressureCurve"]).toBe("Sigmoid");
        expect(read(properties)).toEqual(kDefaultCharcoalErasure);
    });

    it("apply an update and keep the rest", () => {
        const settings = read({ erasureEfficiency: 0.4, pressureCurve: "Gamma", paperColour: [0.9, 0.9, 0.85], seed: 0xffffffff });
        expect(settings.erasureEfficiency).toBe(0.4);
        expect(settings.pressureCurve).toBe(PressureCurve.Gamma);
        expect(settings.paperColour).toEqual([0.9, 0.9, 0.85]);
        expect(settings.seed).toBe(0xffffffff);
        expect(settings.ghostDecay).toBe(kDefaultCharcoalErasure.ghostDecay);
    });

    it("reject invalid values with the property and range named", () => {
        expect(() => read({ ghostDecay: 1.5 })).toThrow(/ghostDecay.*\[0, 1\]/);
        expect(() => read({ redrawInterval: 0 })).toThrow(/redrawInterval/);
        expect(() => read({ redrawInterval: 2.5 })).toThrow(/integer/);
        expect(() => read({ seed: -1 })).toThrow(/seed/);
        expect(() => read({ pressureCurve: "Cubic" })).toThrow(/Linear, Gamma, Sigmoid/);
        expect(() => read({ grainScale: 0.5 })).toThrow(/grainScale/);
        expect(() => read({ charcoalColour: [0, 0] })).toThrow(/charcoalColour/);
        expect(() => read({ eraseEfficiency: 0.5 })).toThrow(/unknown property 'eraseEfficiency'/);
    });
});

describe("CharcoalErasure tone and paper", () => {
    it("tone is the sRGB-encoded luminance, clamped", () => {
        expect(charcoalTone(0, 0, 0)).toBe(0);
        expect(charcoalTone(1, 1, 1)).toBeCloseTo(1, 12);
        expect(charcoalTone(4, 4, 4)).toBeCloseTo(1, 12);
        // Linear 0.214 is sRGB 0.5: mid grey reads as mid tone.
        expect(charcoalTone(0.214041, 0.214041, 0.214041)).toBeCloseTo(0.5, 5);
    });

    it("every pressure curve maps black to full and white to no pressure", () => {
        for (const curve of [PressureCurve.Linear, PressureCurve.Gamma, PressureCurve.Sigmoid]) {
            expect(pressureCurve(0, curve, 2)).toBe(0);
            expect(pressureCurve(1, curve, 2)).toBe(1);
        }
        expect(pressureCurve(0.3, PressureCurve.Linear, 3)).toBe(0.3);
        expect(pressureCurve(0.5, PressureCurve.Gamma, 2)).toBe(0.25);
        // The sigmoid is symmetric about mid grey and steeper with contrast.
        expect(pressureCurve(0.5, PressureCurve.Sigmoid, 3)).toBeCloseTo(0.5, 12);
        expect(pressureCurve(0.3, PressureCurve.Sigmoid, 3) + pressureCurve(0.7, PressureCurve.Sigmoid, 3)).toBeCloseTo(1, 12);
        expect(pressureCurve(0.3, PressureCurve.Sigmoid, 3)).toBeLessThan(pressureCurve(0.3, PressureCurve.Sigmoid, 1.5));
        const settings = { ...kDefaultCharcoalErasure, pressure: 2, pressureCurve: PressureCurve.Linear };
        expect(charcoalPressure(0.25, settings)).toBe(1);
    });

    it("the tooth is seeded, in [0, 1) and gates only the middle pressures", () => {
        const teeth: number[] = [];
        for (let x = 0; x < 64; x++) teeth.push(paperTooth(x, 7, 3, 11));
        expect(Math.min(...teeth)).toBeGreaterThanOrEqual(0);
        expect(Math.max(...teeth)).toBeLessThan(1);
        expect(teeth).toEqual(Array.from({ length: 64 }, (_, x) => paperTooth(x, 7, 3, 11)));
        expect(teeth).not.toEqual(Array.from({ length: 64 }, (_, x) => paperTooth(x, 7, 3, 12)));
        for (const tooth of teeth) {
            expect(charcoalDeposit(0, tooth, 1)).toBe(0);
            expect(charcoalDeposit(1, tooth, 1)).toBe(1);
            expect(charcoalDeposit(0.4, tooth, 0)).toBe(0.4);
        }
        // Light pressure marks the tooth's peaks and skips its valleys.
        expect(charcoalDeposit(0.3, 0.9, 0.8)).toBeGreaterThan(charcoalDeposit(0.3, 0.1, 0.8));
    });
});

describe("CharcoalErasure canvas rule", () => {
    it("erasure leaves (1 - efficiency) of the removed charcoal as a ghost under the new drawing", () => {
        const settings = { ...kPlainSheet, erasureEfficiency: 0.7, ghostDecay: 0 };
        const next = redrawCanvasTexel({ drawing: 0.8, ghost: 0 }, 0.2, settings);
        expect(next.drawing).toBe(0.2);
        expect(next.ghost).toBeCloseTo(0.3 * 0.6, 12);
        // The new marks are drawn over the ghost.
        expect(canvasDensity(next)).toBeCloseTo(0.2 + next.ghost * 0.8, 12);
        // Darkening never erases.
        expect(redrawCanvasTexel({ drawing: 0.2, ghost: 0 }, 0.8, settings).ghost).toBe(0);
        // Full efficiency erases cleanly.
        expect(redrawCanvasTexel({ drawing: 1, ghost: 0 }, 0, { ...settings, erasureEfficiency: 1 }).ghost).toBe(0);
    });

    it("a ghost decays as (1 - erasureEfficiency) (1 - ghostDecay)^k over k redraws", () => {
        const settings = { ...kPlainSheet, erasureEfficiency: 0.6, ghostDecay: 0.1 };
        const reference = new CharcoalCanvasReference(48, 16, settings);
        reference.step(squareFrame(48, 16, 2, 2, 12));
        const moved = squareFrame(48, 16, 30, 2, 12);
        for (let k = 0; k <= 10; k++) {
            const output = reference.step(moved);
            const ghost = reference.texel(8, 8).ghost;
            expect(ghost).toBeCloseTo(0.4 * Math.pow(0.9, k), 12);
            expect(output.data[(8 * 48 + 8) * 4]).toBeCloseTo(1 - ghost, 6);
            // The square at its new place is fully drawn over anything below it.
            expect(output.data[(8 * 48 + 36) * 4]).toBe(0);
        }
    });

    it("smudging keeps a uniform ghost and spreads a ghost edge by one pixel per redraw", () => {
        const settings = { ...kPlainSheet, erasureEfficiency: 0.5, ghostDecay: 0, smudge: 1 };
        const reference = new CharcoalCanvasReference(32, 32, settings);
        reference.step(squareFrame(32, 32, 4, 4, 16));
        const blank = squareFrame(32, 32, 40, 40, 1);
        reference.step(blank);
        expect(reference.texel(21, 12).ghost).toBe(0);
        reference.step(blank);
        expect(reference.texel(12, 12).ghost).toBeCloseTo(0.5, 12);
        expect(reference.texel(20, 12).ghost).toBeGreaterThan(0);
        expect(reference.texel(21, 12).ghost).toBe(0);
    });

    it("a static frame converges at once and a held cadence repeats the last redraw", () => {
        const frame = squareFrame(16, 16, 4, 4, 6);
        const reference = new CharcoalCanvasReference(16, 16, kDefaultCharcoalErasure);
        const first = reference.step(frame);
        expect(reference.step(frame).data).toEqual(first.data);

        const held = new CharcoalCanvasReference(16, 16, { ...kPlainSheet, redrawInterval: 3 });
        const start = held.step(frame);
        expect(held.step(squareFrame(16, 16, 9, 9, 6)).data).toEqual(start.data);
        expect(held.step(squareFrame(16, 16, 9, 9, 6)).data).toEqual(start.data);
        expect(held.step(squareFrame(16, 16, 9, 9, 6)).data).not.toEqual(start.data);
    });

    it("reset starts a clean sheet", () => {
        const reference = new CharcoalCanvasReference(32, 16, kDefaultCharcoalErasure);
        const later = squareFrame(32, 16, 18, 4, 8);
        reference.step(squareFrame(32, 16, 2, 4, 8));
        const ghosted = reference.step(later);
        reference.reset();
        const clean = reference.step(later);
        expect(reference.frameIndex).toBe(1);
        expect(clean.data).not.toEqual(ghosted.data);
        expect(clean.data).toEqual(new CharcoalCanvasReference(32, 16, kDefaultCharcoalErasure).step(later).data);
    });

    it("strength 0 returns the source and keeps alpha", () => {
        const frame = squareFrame(8, 8, 2, 2, 3);
        frame.data[3] = 0.25;
        const output = new CharcoalCanvasReference(8, 8, { ...kDefaultCharcoalErasure, strength: 0 }).step(frame);
        expect(output.data).toEqual(frame.data);
        expect(new CharcoalCanvasReference(8, 8, kDefaultCharcoalErasure).step(frame).data[3]).toBe(0.25);
    });
});
