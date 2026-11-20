/**
 * DepthSensorMap on the CPU: the ray-distance factor against the camera's own unprojection, the background and range
 * rules, the visualisation mappings, and atomic property updates.
 */
import { describe, expect, it } from "vitest";
import { Camera, Properties, float3, inverse, type Device } from "@web-falcor/falcor";
import {
    DepthSensorMap,
    DepthSensorMode,
    DepthSensorVisualization,
    kBackgroundSensorDepth,
    kUnlimitedRange,
    pixelRayProjectionFromCamera,
    rayDistanceFactor,
    resolveSensorDepth,
    visualizationLevel,
    type PixelRayProjection,
} from "../src/index.js";

// A small non-square frame, so the horizontal and vertical terms differ.
const kWidth = 64;
const kHeight = 48;
// float32 machine epsilon (2^-23).
const kFloatEpsilon = 2 ** -23;

/** The pass touches the device only in execute(); property handling needs none. */
const kNoDevice = {} as Device;

function makeCamera(jitter: [number, number] = [0, 0]): Camera {
    const camera = new Camera();
    camera.setPosition(new float3(0.5, 1.5, 4));
    camera.setTarget(new float3(0, 0.5, 0));
    camera.setUpVector(new float3(0, 1, 0));
    camera.setAspectRatio(kWidth / kHeight);
    camera.setJitter(jitter[0], jitter[1]);
    return camera;
}

/** Euclidean distance per unit view depth of pixel (x, y), from the inverse projection matrix in float64. */
function unprojectedRayFactor(camera: Camera, x: number, y: number): number {
    const unprojection = inverse(camera.getProjMatrix());
    const ndc = [(2 * (x + 0.5)) / kWidth - 1, 1 - (2 * (y + 0.5)) / kHeight, 0.5, 1];
    const view = [0, 1, 2, 3].map((row) => [0, 1, 2, 3].reduce((sum, column) => sum + unprojection.get(row, column) * ndc[column]!, 0));
    const point = view.slice(0, 3).map((component) => component / view[3]!);
    return Math.hypot(point[0]!, point[1]!, point[2]!) / -point[2]!;
}

describe("DepthSensorMap ray distance", () => {
    it("matches the camera's inverse projection at every pixel, with and without jitter", () => {
        for (const jitter of [
            [0, 0],
            [0.3 / kWidth, -0.2 / kHeight],
        ] as [number, number][]) {
            const camera = makeCamera(jitter);
            const projection = pixelRayProjectionFromCamera(camera);
            let worst = 0;
            for (let y = 0; y < kHeight; y++) {
                for (let x = 0; x < kWidth; x++) {
                    const factor = rayDistanceFactor(x, y, kWidth, kHeight, projection);
                    worst = Math.max(worst, Math.abs(factor - unprojectedRayFactor(camera, x, y)) / factor);
                }
            }
            expect(worst).toBeLessThanOrEqual(8 * kFloatEpsilon);
        }
    });

    it("is 1 on the optical axis and grows towards the corners", () => {
        const projection: PixelRayProjection = { scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0 };
        // In a 2 x 2 frame the pixel centres sit at NDC (+-0.5, +-0.5): the factor is sqrt(1.5).
        expect(rayDistanceFactor(0, 0, 2, 2, projection)).toBe(Math.fround(Math.sqrt(1.5)));
        // In a 1 x 1 frame the only pixel centre is on the axis.
        expect(rayDistanceFactor(0, 0, 1, 1, projection)).toBe(1);
    });
});

describe("DepthSensorMap resolve", () => {
    const viewDepth = Math.fround(3.25);
    const factor = Math.fround(1.125);

    it("ViewDepth passes the view depth through bit for bit; RayDistance scales it", () => {
        expect(Object.is(resolveSensorDepth(viewDepth, factor, DepthSensorMode.ViewDepth, kUnlimitedRange), viewDepth)).toBe(true);
        expect(resolveSensorDepth(viewDepth, factor, DepthSensorMode.RayDistance, kUnlimitedRange)).toBe(Math.fround(viewDepth * factor));
    });

    it("turns the DepthWrite background and invalid view depths into +inf", () => {
        for (const invalid of [Number.POSITIVE_INFINITY, Number.NaN, 0, -1]) {
            for (const mode of [DepthSensorMode.ViewDepth, DepthSensorMode.RayDistance]) {
                expect(resolveSensorDepth(invalid, factor, mode, kUnlimitedRange)).toBe(kBackgroundSensorDepth);
            }
        }
    });

    it("reports no return beyond a positive maxRange, compared on the reported value", () => {
        const rayDistance = Math.fround(viewDepth * factor);
        // Between the view depth and the ray distance: the modes disagree, as a real sensor would.
        const maxRange = 3.5;
        expect(resolveSensorDepth(viewDepth, factor, DepthSensorMode.ViewDepth, maxRange)).toBe(viewDepth);
        expect(resolveSensorDepth(viewDepth, factor, DepthSensorMode.RayDistance, maxRange)).toBe(kBackgroundSensorDepth);
        // The limit itself is still a return.
        expect(resolveSensorDepth(viewDepth, factor, DepthSensorMode.RayDistance, rayDistance)).toBe(rayDistance);
    });
});

describe("DepthSensorMap visualisation", () => {
    const near = 0.5;
    const far = 50;

    it("is white at visNear and closer, black at visFar and beyond, for every mapping", () => {
        for (const mapping of [DepthSensorVisualization.Linear, DepthSensorVisualization.Log, DepthSensorVisualization.InverseDepth]) {
            expect(visualizationLevel(near, mapping, near, far)).toBeCloseTo(1, 12);
            expect(visualizationLevel(0.1, mapping, near, far)).toBe(1);
            expect(visualizationLevel(far, mapping, near, far)).toBeCloseTo(0, 12);
            expect(visualizationLevel(500, mapping, near, far)).toBe(0);
        }
    });

    it("puts the geometric mean at mid-grey on the log ramp and the harmonic mean on the inverse ramp", () => {
        expect(visualizationLevel(Math.sqrt(near * far), DepthSensorVisualization.Log, near, far)).toBeCloseTo(0.5, 12);
        expect(visualizationLevel((2 * near * far) / (near + far), DepthSensorVisualization.InverseDepth, near, far)).toBeCloseTo(0.5, 12);
        expect(visualizationLevel((near + far) / 2, DepthSensorVisualization.Linear, near, far)).toBeCloseTo(0.5, 12);
    });
});

describe("DepthSensorMap properties", () => {
    it("has documented defaults and round-trips every property by name", () => {
        const pass = new DepthSensorMap(kNoDevice, new Properties({}));
        expect(pass.getProperties().toJSON()).toEqual({
            mode: "ViewDepth",
            maxRange: 0,
            visualization: "Linear",
            visNear: 0.1,
            visFar: 100,
        });
        const update = { mode: "RayDistance", maxRange: 40, visualization: "Log", visNear: 0.25, visFar: 80 };
        pass.setProperties(new Properties(update));
        expect(pass.getProperties().toJSON()).toEqual(update);
        expect(pass.mode).toBe(DepthSensorMode.RayDistance);
        expect(pass.maxRange).toBe(40);
    });

    it("rejects invalid updates atomically", () => {
        const pass = new DepthSensorMap(kNoDevice, new Properties({ mode: "RayDistance" }));
        const before = pass.getProperties().toJSON();
        const invalidUpdates: Record<string, unknown>[] = [
            { mode: "ZDepth" },
            { mode: 1 },
            { maxRange: -1 },
            { maxRange: Number.POSITIVE_INFINITY },
            { visualization: "Turbo" },
            { visNear: 0 },
            { visNear: 10, visFar: 10 },
            { visNear: 200 },
            { mode: "ViewDepth", range: 5 },
        ];
        for (const update of invalidUpdates) {
            expect(() => pass.setProperties(new Properties(update as never))).toThrow(/DepthSensorMap/);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });
});
