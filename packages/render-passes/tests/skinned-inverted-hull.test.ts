/** SkinnedInvertedHull: width compensation math, per-material shell selection and atomic property updates. */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { CharacterStyleBindings } from "../src/Stylize/CharacterStyleBindings.js";
import {
    SkinnedInvertedHull,
    UnboundMaterials,
    WidthCompensation,
    anyHullDrawn,
    hullMaterialMask,
    hullWidthConstants,
    hullWorldOffset,
    kDefaultHullWidth,
    type HullWidthSettings,
} from "../src/Stylize/SkinnedInvertedHull.js";

const kRadiansPerDegree = Math.PI / 180;
const kView = { fovY: 45 * kRadiansPerDegree, viewportHeight: 1080 };
const kMaterialNames = ["Stage_Floor", "N00_000_00_Body_00_SKIN", "N00_000_00_EyeIris_00_EYE", "Rock"];

/** Pixels covered by a lateral world offset at a view depth: offset / (depth * 2 tan(fovY / 2) / height). */
function offsetInPixels(offset: number, viewDepth: number, view = kView): number {
    return offset / ((viewDepth * 2 * Math.tan(0.5 * view.fovY)) / view.viewportHeight);
}

function settings(overrides: Partial<HullWidthSettings>): HullWidthSettings {
    return { ...kDefaultHullWidth, maxWorldOffset: 1e4, ...overrides };
}

describe("SkinnedInvertedHull width compensation", () => {
    it("ScreenSpace keeps the width in pixels at every distance and zoom (a dolly zoom included)", () => {
        const width = settings({ width: 3, compensation: WidthCompensation.ScreenSpace });
        for (const fovYDegrees of [20, 45, 90]) {
            const view = { fovY: fovYDegrees * kRadiansPerDegree, viewportHeight: 720 };
            const constants = hullWidthConstants(width, view);
            for (const depth of [0.5, 3, 40]) {
                expect(offsetInPixels(hullWorldOffset(constants, depth), depth, view)).toBeCloseTo(3, 9);
            }
        }
    });

    it("WorldSpace keeps the world width it has at the reference: thinner far away, thicker when zoomed in", () => {
        const width = settings({ width: 2, compensation: WidthCompensation.WorldSpace, referenceDistance: 3, referenceFovY: 45 });
        const constants = hullWidthConstants(width, kView);
        const atReference = hullWorldOffset(constants, 3);
        expect(offsetInPixels(atReference, 3)).toBeCloseTo(2, 9);
        expect(hullWorldOffset(constants, 12)).toBe(atReference);
        expect(offsetInPixels(hullWorldOffset(constants, 12), 12)).toBeCloseTo(0.5, 9);
        // Zooming in to 22.5 degrees roughly doubles every on-screen size, the line included.
        const zoomed = { fovY: 22.5 * kRadiansPerDegree, viewportHeight: 1080 };
        const zoomedOffset = hullWorldOffset(hullWidthConstants(width, zoomed), 3);
        expect(zoomedOffset).toBeCloseTo(atReference, 12);
        expect(offsetInPixels(zoomedOffset, 3, zoomed)).toBeCloseTo(
            (2 * Math.tan(22.5 * kRadiansPerDegree)) / Math.tan(11.25 * kRadiansPerDegree),
            9,
        );
    });

    it("Blend interpolates geometrically between WorldSpace (0) and ScreenSpace (1)", () => {
        const blend = (compensationBlend: number) =>
            hullWidthConstants(settings({ compensation: WidthCompensation.Blend, compensationBlend, referenceDistance: 3 }), kView);
        // Four times the reference distance: ScreenSpace offset 4x, WorldSpace 1x, half blend 2x the reference offset.
        const reference = hullWorldOffset(blend(0), 3);
        expect(hullWorldOffset(blend(0), 12)).toBeCloseTo(reference, 12);
        expect(hullWorldOffset(blend(1), 12)).toBeCloseTo(4 * reference, 12);
        expect(hullWorldOffset(blend(0.5), 12)).toBeCloseTo(2 * reference, 12);
        // At the reference distance every blend agrees.
        expect(hullWorldOffset(blend(0.3), 3)).toBeCloseTo(reference, 12);
    });

    it("the material multiplier scales the offset and maxWorldOffset clamps it", () => {
        const constants = hullWidthConstants(settings({ width: 2, maxWorldOffset: 0.01 }), kView);
        const unclamped = hullWorldOffset(hullWidthConstants(settings({ width: 2 }), kView), 1, 0.5);
        expect(hullWorldOffset(constants, 1, 0.5)).toBeCloseTo(unclamped, 12);
        expect(hullWorldOffset(constants, 1, 0)).toBe(0);
        expect(hullWorldOffset(constants, 500)).toBe(0.01);
    });
});

describe("SkinnedInvertedHull material selection", () => {
    const bindings = CharacterStyleBindings.fromValue({
        materials: [
            { material: "skin", match: "NameContains", part: "Body", outlineWidth: 1.5, outlineColor: [0.2, 0.1, 0.1] },
            { material: "N00_000_00_EyeIris_00_EYE", part: "Eye", outlineWidth: 0 },
            // A binding that repeats the default values still counts as bound.
            { material: "Rock" },
        ],
    });
    const resolved = bindings.resolveNames(kMaterialNames);

    it("bound materials get a shell; unbound ones only with unboundMaterials = Outline", () => {
        expect(Array.from(hullMaterialMask(resolved, UnboundMaterials.None))).toEqual([0, 1, 1, 1]);
        expect(Array.from(hullMaterialMask(resolved, UnboundMaterials.Outline))).toEqual([1, 1, 1, 1]);
    });

    it("draws nothing when no selected material has a width", () => {
        const empty = CharacterStyleBindings.kEmpty.resolveNames(kMaterialNames);
        expect(anyHullDrawn(empty, hullMaterialMask(empty, UnboundMaterials.None))).toBe(false);
        expect(anyHullDrawn(empty, hullMaterialMask(empty, UnboundMaterials.Outline))).toBe(true);
        const eyesOnly = CharacterStyleBindings.fromValue({ materials: [{ material: 2, outlineWidth: 0 }] }).resolveNames(kMaterialNames);
        expect(anyHullDrawn(eyesOnly, hullMaterialMask(eyesOnly, UnboundMaterials.None))).toBe(false);
        expect(anyHullDrawn(resolved, hullMaterialMask(resolved, UnboundMaterials.None))).toBe(true);
    });
});

describe("SkinnedInvertedHull properties", () => {
    // The pass needs a device only to draw; property handling runs without one.
    const makePass = (properties: Record<string, unknown> = {}) =>
        new SkinnedInvertedHull(null as never, new Properties(properties as ConstructorParameters<typeof Properties>[0]));

    it("round-trips every property with enums by name", () => {
        const pass = makePass({
            bindings: { materials: [{ material: "Hair", match: "NameContains", outlineWidth: 0.5 }] },
            unboundMaterials: "Outline",
            width: 4,
            compensation: "Blend",
            compensationBlend: 0.25,
            referenceDistance: 5,
            referenceFovY: 30,
            maxWorldOffset: 0.2,
            depthBias: 0.001,
            useAlphaTest: false,
        });
        const values = pass.getProperties().toJSON();
        expect(values).toMatchObject({
            unboundMaterials: "Outline",
            compensation: "Blend",
            width: 4,
            referenceFovY: 30,
            useAlphaTest: false,
        });
        const copy = makePass(values as Record<string, unknown>);
        expect(copy.getProperties().toJSON()).toEqual(values);
    });

    it("defaults: 2 px ScreenSpace lines on bound materials only", () => {
        expect(makePass().getProperties().toJSON()).toMatchObject({
            unboundMaterials: "None",
            width: 2,
            compensation: "ScreenSpace",
            compensationBlend: 0.5,
            referenceDistance: 3,
            referenceFovY: 45,
            maxWorldOffset: 0.1,
            depthBias: 0.002,
            useAlphaTest: true,
        });
    });

    it("rejects an invalid update as a whole", () => {
        const pass = makePass({ width: 3 });
        const before = JSON.stringify(pass.getProperties().toJSON());
        const attempts: Record<string, unknown>[] = [
            { width: 5, compensation: "Perspective" },
            { width: 5, unboundMaterials: 1 },
            { width: 5, referenceFovY: 180 },
            { width: 5, depthBias: -0.1 },
            { width: 5, bindings: { materials: [{ material: 1, outlineWidth: 9 }] } },
            { width: 5, outlineWidth: 2 },
            { width: 65 },
        ];
        for (const attempt of attempts) {
            expect(() => pass.setProperties(new Properties(attempt as ConstructorParameters<typeof Properties>[0]))).toThrow(
                /SkinnedInvertedHull: (property|unknown property)/,
            );
            expect(JSON.stringify(pass.getProperties().toJSON())).toBe(before);
        }
    });
});
