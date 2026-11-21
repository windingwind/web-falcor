/**
 * GraphicSmokeFire model on the CPU: puff settings, hand-drawn timing, the scalloped silhouette, the flat fill bands
 * and the sphere-impostor depth. Read as usage examples of GraphicSmokeFireModel.ts.
 */

import { Properties } from "@web-falcor/falcor";
import { describe, expect, it } from "vitest";
import {
    PropertyReader,
    PuffFill,
    drawingTime,
    graphicPuffProperties,
    kDefaultGraphicPuff,
    puffCoverage,
    puffDepth,
    puffFill,
    puffShape,
    readGraphicPuffSettings,
    scallopBoundary,
    type GraphicPuffSettings,
} from "../src/index.js";

function puffOf(properties: Record<string, unknown>): GraphicPuffSettings {
    const reader = new PropertyReader("GraphicSmokeFire", new Properties(properties as never));
    const settings = readGraphicPuffSettings(reader, kDefaultGraphicPuff);
    reader.rejectUnknown();
    return settings;
}

describe("GraphicSmokeFire settings", () => {
    it("round-trips through its properties and checks the lobe range", () => {
        const settings = puffOf({ lobesMin: 4, lobesMax: 4, smokeColour: [0.2, 0.2, 0.2], drawingRate: 8 });
        expect(puffOf(graphicPuffProperties(settings))).toEqual(settings);
        expect(() => puffOf({ lobesMin: 9, lobesMax: 6 })).toThrow(/lobesMin must not exceed lobesMax/);
        expect(() => puffOf({ lobesMax: 17 })).toThrow(/'lobesMax' must be an integer in \[3, 16\]/);
        expect(() => puffOf({ scallop: 1 })).toThrow(/'scallop'/);
    });

    it("holds each drawing for 1 / drawingRate seconds", () => {
        expect(drawingTime(1.24, 12)).toBeCloseTo(14 / 12, 12);
        expect(drawingTime(1.2499, 12)).toBe(drawingTime(1.24, 12));
        expect(drawingTime(1.26, 12)).toBeCloseTo(15 / 12, 12);
        expect(drawingTime(1.24, 0)).toBe(1.24);
    });
});

describe("GraphicSmokeFire puff shape", () => {
    it("has n rounded lobes reaching R and cusps at R (1 - scallop)", () => {
        const radius = 40;
        const scallop = 0.3;
        const lobes = 6;
        const phase = 0.4;
        // Lobe centres at theta = phase + 2 pi k / n, cusps halfway between.
        for (let lobe = 0; lobe < lobes; lobe++) {
            const centre = phase + (2 * Math.PI * lobe) / lobes;
            expect(scallopBoundary(radius, scallop, lobes, phase, centre)).toBeCloseTo(radius, 12);
            expect(scallopBoundary(radius, scallop, lobes, phase, centre + Math.PI / lobes)).toBeCloseTo(radius * (1 - scallop), 12);
        }
        expect(puffCoverage(20, 19)).toBe(1);
        expect(puffCoverage(20, 20)).toBe(0.5);
        expect(puffCoverage(20, 21)).toBe(0);
    });

    it("fills an outline band, a shrinking fire core, the body and then smoke", () => {
        const settings = puffOf({ outlineWidth: 2, coreSize: 0.5, smokeStart: 0.5 });
        expect(puffFill(settings, 0, 30, 29)).toBe(PuffFill.Outline);
        expect(puffFill(settings, 0, 30, 10)).toBe(PuffFill.Core);
        expect(puffFill(settings, 0, 30, 20)).toBe(PuffFill.Body);
        // Halfway to smoke the core radius has halved.
        expect(puffFill(settings, 0.25, 30, 10)).toBe(PuffFill.Body);
        expect(puffFill(settings, 0.25, 30, 5)).toBe(PuffFill.Core);
        expect(puffFill(settings, 0.6, 30, 5)).toBe(PuffFill.Smoke);
    });

    it("bulges towards the camera like a sphere and keeps per-puff traits", () => {
        expect(puffDepth(5, 0.5, 0)).toBe(4.5);
        expect(puffDepth(5, 0.5, 1)).toBe(5);
        const settings = puffOf({ lobesMin: 5, lobesMax: 8 });
        const shapes = Array.from({ length: 200 }, (_, identity) => puffShape(settings, identity * 7919, 0.3, 1));
        expect(shapes.every((shape) => shape.lobes >= 5 && shape.lobes <= 8)).toBe(true);
        expect(new Set(shapes.map((shape) => shape.lobes)).size).toBe(4);
        expect(puffShape(settings, 11, 0.3, 1)).toEqual(puffShape(settings, 11, 0.3, 1));
        expect(puffShape(settings, 11, 0.8, 1).worldRadius).toBeGreaterThan(puffShape(settings, 11, 0.3, 1).worldRadius);
    });
});
