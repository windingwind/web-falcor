/** PointCloudLayer model: seeded area-weighted sampling, drift, splat size and settings validation (CPU only). */
import { describe, expect, it } from "vitest";
import { Properties, float2, float3, float4, float4x4, seededUniform, type SceneMeshDesc } from "@web-falcor/falcor";
import {
    PointColorSource,
    PointShape,
    PointSizeMode,
    anchorWorldPosition,
    kAnchorStride,
    kDefaultPointCloud,
    kMaximumPixelSize,
    packAnchors,
    pointCloudProperties,
    pointDrift,
    readPointCloudSettings,
    samplePointAnchors,
    splatPixelSize,
    type PointCloudSettings,
} from "../src/Layers/PointCloudModel.js";
import { PropertyReader } from "../src/Utils/PropertyReader.js";

type Point3 = [number, number, number];

/** A mesh of independent triangles, each given by its three corners. */
function triangleMesh(triangles: readonly (readonly [Point3, Point3, Point3])[], transform?: float4x4): SceneMeshDesc {
    const vertices = triangles.flat().map((corner) => ({
        position: new float3(...corner),
        normal: new float3(0, 0, 1),
        tangent: new float4(1, 0, 0, 1),
        texCrd: new float2(0, 0),
    }));
    return { vertices, indices: Uint32Array.from(vertices, (_vertex, index) => index), materialID: 0, ...(transform ? { transform } : {}) };
}

/** Unit square in the z = 0 plane as two triangles: area 1. */
const kUnitSquare = triangleMesh([
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
    ],
    [
        [0, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
    ],
]);

function settingsWith(overrides: Partial<PointCloudSettings>): PointCloudSettings {
    return { ...kDefaultPointCloud, ...overrides };
}

describe("PointCloudLayer sampling", () => {
    it("gives every instance floor(density * area + u) points, u a seeded uniform per instance", () => {
        const sampling = samplePointAnchors([kUnitSquare, kUnitSquare], { density: 10.5, maxPoints: 1000, seed: 7 });
        const expected = [0, 1].map((instance) => Math.floor(10.5 + seededUniform(7, instance, 2)));
        expect(sampling.instanceCounts).toEqual(expected);
        expect(sampling.anchors.length).toBe(expected[0]! + expected[1]!);
        expect(sampling.instanceAreas).toEqual([1, 1]);
        // Anchors are ordered by instance: the point ID (index + 1) tells the instance.
        expect(sampling.anchors.slice(0, expected[0]).every((anchor) => anchor.instance === 0)).toBe(true);
        expect(sampling.anchors.slice(expected[0]).every((anchor) => anchor.instance === 1)).toBe(true);
    });

    it("places every point inside its triangle", () => {
        const sampling = samplePointAnchors([kUnitSquare], { density: 2000, maxPoints: 10000, seed: 1 });
        for (const anchor of sampling.anchors) {
            expect(anchor.b1).toBeGreaterThanOrEqual(0);
            expect(anchor.b2).toBeGreaterThanOrEqual(0);
            expect(anchor.b1 + anchor.b2).toBeLessThanOrEqual(1);
            const [x, y, z] = anchorWorldPosition([kUnitSquare], anchor);
            expect(z).toBe(0);
            // Triangle 0 lies below the diagonal y = x, triangle 1 above it.
            if (anchor.triangle === 0) expect(y).toBeLessThanOrEqual(x + 1e-12);
            else expect(y).toBeGreaterThanOrEqual(x - 1e-12);
        }
    });

    it("weights triangles by area and never picks a zero-area one", () => {
        const mesh = triangleMesh([
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 2, 0],
            ], // area 1
            [
                [5, 5, 5],
                [6, 6, 6],
                [7, 7, 7],
            ], // collinear: area 0
            [
                [0, 0, 1],
                [3, 0, 1],
                [0, 2, 1],
            ], // area 3
        ]);
        const sampling = samplePointAnchors([mesh], { density: 5000, maxPoints: 100000, seed: 3 });
        const picks = [0, 0, 0];
        for (const anchor of sampling.anchors) picks[anchor.triangle]!++;
        expect(picks[1]).toBe(0);
        // 20000 points: the share of the area-3 triangle is 0.75 within 4 standard deviations (0.003 each).
        expect(Math.abs(picks[2]! / sampling.anchors.length - 0.75)).toBeLessThan(0.012);
    });

    it("spreads the points uniformly over a triangle (square-root mapping)", () => {
        const sampling = samplePointAnchors([kUnitSquare], { density: 20000, maxPoints: 100000, seed: 11 });
        // Quarter cells of the square receive a quarter of the points each, within 4 standard deviations.
        const cells = [0, 0, 0, 0];
        for (const anchor of sampling.anchors) {
            const [x, y] = anchorWorldPosition([kUnitSquare], anchor);
            cells[(x < 0.5 ? 0 : 1) + (y < 0.5 ? 0 : 2)]!++;
        }
        for (const cell of cells) expect(Math.abs(cell / sampling.anchors.length - 0.25)).toBeLessThan(0.013);
    });

    it("measures areas in world space, through the build transform", () => {
        const scaled = triangleMesh(
            [
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                ],
            ],
            float4x4.fromRows([
                [2, 0, 0, 10],
                [0, 3, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]),
        );
        const sampling = samplePointAnchors([scaled], { density: 100, maxPoints: 10000, seed: 0 });
        expect(sampling.instanceAreas[0]).toBe(3);
        const [x] = anchorWorldPosition([scaled], sampling.anchors[0]!);
        expect(x).toBeGreaterThanOrEqual(10);
    });

    it("is a pure function of the geometry, density, seed and budget", () => {
        const first = samplePointAnchors([kUnitSquare, kUnitSquare], { density: 300, maxPoints: 10000, seed: 5 });
        const again = samplePointAnchors([kUnitSquare, kUnitSquare], { density: 300, maxPoints: 10000, seed: 5 });
        const otherSeed = samplePointAnchors([kUnitSquare, kUnitSquare], { density: 300, maxPoints: 10000, seed: 6 });
        expect(again).toEqual(first);
        expect(otherSeed.anchors).not.toEqual(first.anchors);
    });

    it("keeps an instance's points when another instance is added after it", () => {
        const alone = samplePointAnchors([kUnitSquare], { density: 300, maxPoints: 10000, seed: 9 });
        const withSecond = samplePointAnchors([kUnitSquare, kUnitSquare], { density: 300, maxPoints: 10000, seed: 9 });
        expect(withSecond.anchors.slice(0, alone.anchors.length)).toEqual(alone.anchors);
    });

    it("lowers the density to the point budget", () => {
        const sampling = samplePointAnchors([kUnitSquare, kUnitSquare], { density: 1e5, maxPoints: 1000, seed: 2 });
        expect(sampling.effectiveDensity).toBe(500);
        // floor(500 + u) = 500 per instance.
        expect(sampling.anchors.length).toBe(1000);
    });

    it("has no points at density 0 or without triangles", () => {
        expect(samplePointAnchors([kUnitSquare], { density: 0, maxPoints: 1000, seed: 0 }).anchors).toEqual([]);
        expect(samplePointAnchors([], { density: 100, maxPoints: 1000, seed: 0 }).anchors).toEqual([]);
    });

    it("packs anchors as uint instance, uint triangle, float b1, float b2", () => {
        const bytes = packAnchors([{ instance: 3, triangle: 17, b1: 0.25, b2: 0.5 }]);
        expect(bytes.byteLength).toBe(kAnchorStride);
        expect([...new Uint32Array(bytes, 0, 2)]).toEqual([3, 17]);
        expect([...new Float32Array(bytes, 8, 2)]).toEqual([0.25, 0.5]);
    });
});

describe("PointCloudLayer drift and splat size", () => {
    it("keeps every point on the surface without fragmentation", () => {
        expect(pointDrift(settingsWith({ fragmentation: 0, time: 3 }), 42)).toEqual([0, 0, 0]);
        expect(pointDrift(settingsWith({ fragmentation: 1, fragmentShare: 0, time: 3 }), 42)).toEqual([0, 0, 0]);
    });

    it("drifts by at most `fragmentation` per axis, smoothly over time and differently per point", () => {
        const settings = settingsWith({ fragmentation: 0.5, fragmentShare: 1, fragmentFrequency: 2 });
        const at = (time: number, point: number) => pointDrift({ ...settings, time }, point);
        for (let point = 0; point < 50; point++) {
            for (const component of at(1.3, point)) expect(Math.abs(component)).toBeLessThanOrEqual(0.5);
        }
        const step = Math.max(...at(1.3, 0).map((component, axis) => Math.abs(component - at(1.301, 0)[axis]!)));
        expect(step).toBeLessThan(0.01);
        expect(at(1.3, 0)).not.toEqual(at(1.3, 1));
        expect(at(1.3, 0)).toEqual(at(1.3, 0));
    });

    it("selects about fragmentShare of the points", () => {
        const settings = settingsWith({ fragmentation: 1, fragmentShare: 0.3, time: 0.7 });
        let drifting = 0;
        for (let point = 0; point < 4000; point++) if (pointDrift(settings, point).some((component) => component !== 0)) drifting++;
        expect(Math.abs(drifting / 4000 - 0.3)).toBeLessThan(0.03);
    });

    it("sizes splats in pixels, or in world units divided by the pixel footprint at their depth", () => {
        const view = { fovY: Math.PI / 2, viewportHeight: 200 };
        // tan(45 deg) = 1: one pixel at depth z is z / 100 world units wide.
        expect(splatPixelSize(settingsWith({ sizeMode: PointSizeMode.Pixels, pixelSize: 5 }), view, 7)).toBe(5);
        expect(splatPixelSize(settingsWith({ sizeMode: PointSizeMode.World, worldSize: 0.2 }), view, 4)).toBeCloseTo(5, 12);
        expect(splatPixelSize(settingsWith({ sizeMode: PointSizeMode.World, worldSize: 0.2 }), view, 1e-4)).toBe(kMaximumPixelSize);
    });
});

describe("PointCloudLayer settings", () => {
    const read = (values: Record<string, unknown>) => {
        const reader = new PropertyReader("PointCloudLayer", new Properties(values as never));
        const settings = readPointCloudSettings(reader, kDefaultPointCloud);
        reader.rejectUnknown();
        return settings;
    };

    it("reads enums by name and round-trips through the properties", () => {
        const settings = read({ sizeMode: "World", shape: "Disc", colorSource: "Shaded", density: 50, seed: 4294967295 });
        expect(settings.sizeMode).toBe(PointSizeMode.World);
        expect(settings.shape).toBe(PointShape.Disc);
        expect(settings.colorSource).toBe(PointColorSource.Shaded);
        expect(read(pointCloudProperties(settings))).toEqual(settings);
    });

    it("rejects out-of-range values, numeric enums and unknown names", () => {
        expect(() => read({ density: -1 })).toThrow(/'density'/);
        expect(() => read({ maxPoints: 0 })).toThrow(/'maxPoints'/);
        expect(() => read({ seed: 1.5 })).toThrow(/'seed'/);
        expect(() => read({ pixelSize: 65 })).toThrow(/'pixelSize'/);
        expect(() => read({ fragmentShare: 2 })).toThrow(/'fragmentShare'/);
        expect(() => read({ time: 2e5 })).toThrow(/'time'/);
        expect(() => read({ sizeMode: 1 })).toThrow(/one of Pixels, World/);
        expect(() => read({ pointSize: 3 })).toThrow(/unknown property 'pointSize'/);
    });
});
