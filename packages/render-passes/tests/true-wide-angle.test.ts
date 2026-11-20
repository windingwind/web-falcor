/**
 * Projection math of TrueWideAngleProjection (src/Lens/WideAngleProjection.ts, mirrored by WideAngleProjection.slang):
 * angle-to-radius mappings of each lens model and their inverses, pixel <-> ray direction, the image circle, image
 * orientation and the cube face lookup. CPU only; the GPU suite checks the rendered images against these functions.
 */

import { describe, expect, it } from "vitest";
import { kCubeFaceBases, type Vector3 } from "@web-falcor/falcor";
import {
    FisheyeFraming,
    LensProjection,
    angleFromRadius,
    cubeFaceLookup,
    directionPixel,
    imageCircleRadiusPixels,
    maxFieldOfViewDegrees,
    pixelDirection,
    radiusFromAngle,
    type WideAngleSettings,
} from "../src/Lens/WideAngleProjection.js";

const kDegrees = Math.PI / 180;
const kAllProjections: readonly LensProjection[] = [
    LensProjection.Equidistant,
    LensProjection.Stereographic,
    LensProjection.Equisolid,
    LensProjection.Rectilinear,
];
// Round trips run in float64; anything above this would be a formula error, not rounding.
const kRoundTripTolerance = 1e-9;

/** A direction `offAxisDegrees` from the optical axis, turned `azimuthDegrees` counter-clockwise from image right. */
function directionAt(offAxisDegrees: number, azimuthDegrees: number): Vector3 {
    const theta = offAxisDegrees * kDegrees;
    const phi = azimuthDegrees * kDegrees;
    return [Math.sin(theta) * Math.cos(phi), Math.sin(theta) * Math.sin(phi), -Math.cos(theta)];
}

/** Fields of view each projection is tested at: common lenses up to its limit. */
function testedFieldsOfView(projection: LensProjection): number[] {
    return [60, 90, 120, 180, 220, 300, 360].filter((fov) => fov <= maxFieldOfViewDegrees(projection));
}

describe("angle-to-radius mappings", () => {
    it("follow each lens model's formula (r = 1 at half the field of view)", () => {
        const half = 90 * kDegrees; // a 180 degree lens
        const theta = 80 * kDegrees;
        expect(radiusFromAngle(LensProjection.Equidistant, theta, half)).toBeCloseTo(80 / 90, 12);
        expect(radiusFromAngle(LensProjection.Stereographic, theta, half)).toBeCloseTo(Math.tan(40 * kDegrees), 12);
        expect(radiusFromAngle(LensProjection.Equisolid, theta, half)).toBeCloseTo(Math.sin(40 * kDegrees) / Math.sin(45 * kDegrees), 12);
        expect(radiusFromAngle(LensProjection.Rectilinear, 30 * kDegrees, 60 * kDegrees)).toBeCloseTo(
            Math.tan(30 * kDegrees) / Math.tan(60 * kDegrees),
            12,
        );
        for (const projection of kAllProjections) {
            for (const fov of testedFieldsOfView(projection)) {
                expect(radiusFromAngle(projection, 0, 0.5 * fov * kDegrees)).toBe(0);
                expect(radiusFromAngle(projection, 0.5 * fov * kDegrees, 0.5 * fov * kDegrees)).toBeCloseTo(1, 12);
            }
        }
    });

    it("increase monotonically and invert exactly (round trip angle -> radius -> angle)", () => {
        for (const projection of kAllProjections) {
            for (const fov of testedFieldsOfView(projection)) {
                const half = 0.5 * fov * kDegrees;
                let previous = -1;
                for (let step = 0; step <= 100; step++) {
                    const theta = (half * step) / 100;
                    const radius = radiusFromAngle(projection, theta, half);
                    expect(radius).toBeGreaterThan(previous);
                    previous = radius;
                    expect(Math.abs(angleFromRadius(projection, radius, half) - theta)).toBeLessThan(kRoundTripTolerance);
                }
            }
        }
    });

    it("differ the way the models are known to: stereographic stretches the rim, equisolid compresses it", () => {
        const half = 90 * kDegrees;
        const theta = 60 * kDegrees;
        const equidistant = radiusFromAngle(LensProjection.Equidistant, theta, half);
        expect(radiusFromAngle(LensProjection.Stereographic, theta, half)).toBeLessThan(equidistant);
        expect(radiusFromAngle(LensProjection.Equisolid, theta, half)).toBeGreaterThan(equidistant);
    });

    it("have the documented limits", () => {
        expect(maxFieldOfViewDegrees(LensProjection.Equidistant)).toBe(360);
        expect(maxFieldOfViewDegrees(LensProjection.Equisolid)).toBe(360);
        expect(maxFieldOfViewDegrees(LensProjection.Stereographic)).toBe(300);
        expect(maxFieldOfViewDegrees(LensProjection.Rectilinear)).toBe(160);
    });
});

describe("pixels and ray directions", () => {
    const kWidth = 320;
    const kHeight = 200;

    it("look straight ahead at the centre, up above it and right to its right", () => {
        const settings: WideAngleSettings = {
            projection: LensProjection.Equidistant,
            fieldOfViewDegrees: 180,
            framing: FisheyeFraming.Circular,
        };
        expect(pixelDirection(kWidth / 2, kHeight / 2, kWidth, kHeight, settings)).toEqual([0, 0, -1]);
        const above = pixelDirection(kWidth / 2, kHeight / 2 - 50, kWidth, kHeight, settings)!;
        const right = pixelDirection(kWidth / 2 + 50, kHeight / 2, kWidth, kHeight, settings)!;
        expect(above[1]).toBeGreaterThan(0);
        expect(Math.abs(above[0])).toBeLessThan(1e-15);
        expect(right[0]).toBeGreaterThan(0);
        expect(Math.abs(right[1])).toBeLessThan(1e-15);
        // 50 of 100 pixels of image circle radius: half of the 90 degree half field of view.
        expect(Math.acos(-above[2]) / kDegrees).toBeCloseTo(45, 10);
    });

    it("round trip pixel -> direction -> pixel for every model and framing", () => {
        for (const projection of kAllProjections) {
            for (const framing of [FisheyeFraming.Circular, FisheyeFraming.FullFrame]) {
                for (const fov of testedFieldsOfView(projection)) {
                    const settings: WideAngleSettings = { projection, fieldOfViewDegrees: fov, framing };
                    for (let y = 0.5; y < kHeight; y += 13) {
                        for (let x = 0.5; x < kWidth; x += 17) {
                            const direction = pixelDirection(x, y, kWidth, kHeight, settings);
                            if (!direction) continue;
                            expect(Math.hypot(...direction)).toBeCloseTo(1, 12);
                            const pixel = directionPixel(direction, kWidth, kHeight, settings);
                            // A 360 degree rim pixel looks straight back, which has no single image point.
                            if (!pixel) continue;
                            expect(Math.abs(pixel[0] - x)).toBeLessThan(1e-6);
                            expect(Math.abs(pixel[1] - y)).toBeLessThan(1e-6);
                        }
                    }
                }
            }
        }
    });

    it("place a ray 80 degrees off-axis at the predicted radius, and one at 100 degrees only inside a wider lens", () => {
        const size = 256;
        const marker = directionAt(80, 0);
        const behindTheSide = directionAt(100, 135);
        const circular = (projection: LensProjection, fieldOfViewDegrees: number): WideAngleSettings => ({
            projection,
            fieldOfViewDegrees,
            framing: FisheyeFraming.Circular,
        });
        const radiusOf = (pixel: [number, number] | null) => (pixel ? Math.hypot(pixel[0] - size / 2, pixel[1] - size / 2) : null);
        expect(radiusOf(directionPixel(marker, size, size, circular(LensProjection.Equidistant, 180)))).toBeCloseTo((80 / 90) * 128, 9);
        expect(radiusOf(directionPixel(marker, size, size, circular(LensProjection.Stereographic, 180)))).toBeCloseTo(
            Math.tan(40 * kDegrees) * 128,
            9,
        );
        expect(radiusOf(directionPixel(marker, size, size, circular(LensProjection.Equisolid, 180)))).toBeCloseTo(
            (Math.sin(40 * kDegrees) / Math.sin(45 * kDegrees)) * 128,
            9,
        );
        expect(directionPixel(marker, size, size, circular(LensProjection.Rectilinear, 60))).toBeNull();
        expect(directionPixel(behindTheSide, size, size, circular(LensProjection.Equidistant, 180))).toBeNull();
        const wide = directionPixel(behindTheSide, size, size, circular(LensProjection.Equidistant, 220))!;
        expect(radiusOf(wide)).toBeCloseTo((100 / 110) * 128, 9);
        // Up and to the left (azimuth 135 degrees): left of and above the centre.
        expect(wide[0]).toBeLessThan(size / 2);
        expect(wide[1]).toBeLessThan(size / 2);
    });
});

describe("image circle", () => {
    it("is inscribed for circular framing and passes through the corners for full-frame framing", () => {
        expect(imageCircleRadiusPixels(320, 200, FisheyeFraming.Circular)).toBe(100);
        expect(imageCircleRadiusPixels(320, 200, FisheyeFraming.FullFrame)).toBeCloseTo(Math.hypot(160, 100), 12);
        const circular: WideAngleSettings = {
            projection: LensProjection.Equidistant,
            fieldOfViewDegrees: 180,
            framing: FisheyeFraming.Circular,
        };
        const fullFrame: WideAngleSettings = { ...circular, framing: FisheyeFraming.FullFrame };
        // Just inside and just outside the inscribed circle, straight above the centre.
        expect(pixelDirection(160, 0.5, 320, 200, circular)).not.toBeNull();
        expect(pixelDirection(160, -0.5, 320, 200, circular)).toBeNull();
        expect(pixelDirection(0.5, 0.5, 320, 200, circular)).toBeNull();
        // Full frame: every pixel is inside, and the corner itself is the rim of the field of view.
        expect(pixelDirection(0.5, 0.5, 320, 200, fullFrame)).not.toBeNull();
        expect(Math.acos(-pixelDirection(0, 0, 320, 200, fullFrame)![2]) / kDegrees).toBeCloseTo(90, 10);
    });

    it("covers the expected share of a circular frame", () => {
        const size = 64;
        const settings: WideAngleSettings = {
            projection: LensProjection.Stereographic,
            fieldOfViewDegrees: 200,
            framing: FisheyeFraming.Circular,
        };
        let inside = 0;
        for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (pixelDirection(x + 0.5, y + 0.5, size, size, settings)) inside++;
        // The disc of radius 32 covers pi / 4 of the square, up to pixel rounding along the rim.
        expect(Math.abs(inside / (size * size) - Math.PI / 4)).toBeLessThan(0.01);
    });
});

describe("cube face lookup", () => {
    const tanHalfFov = 512 / 510; // a 512 pixel face with a one-pixel guard band

    it("picks the face of the largest axis and finds the direction where that face sees it", () => {
        for (let step = 0; step < 400; step++) {
            const direction = directionAt(((step * 37) % 180) + 0.25, (step * 53) % 360);
            const sample = cubeFaceLookup(direction, tanHalfFov);
            const basis = kCubeFaceBases[sample.face]!;
            const axis = Math.floor(sample.face / 2);
            expect(Math.abs(direction[axis]!)).toBe(Math.max(...direction.map(Math.abs)));
            // Back from texture coordinates to a direction on the face, then compare directions.
            const faceX = (2 * sample.u - 1) * tanHalfFov;
            const faceY = (1 - 2 * sample.v) * tanHalfFov;
            const rebuilt = [0, 1, 2].map((i) => basis.forward[i]! + faceX * basis.right[i]! + faceY * basis.up[i]!);
            const length = Math.hypot(...rebuilt);
            rebuilt.forEach((value, i) => expect(value / length).toBeCloseTo(direction[i]!, 12));
        }
    });

    it("keeps every direction inside the guard band, so bilinear taps read rendered texels", () => {
        const faceSize = 512;
        const inner = 0.5 / tanHalfFov;
        // Face edges and corners at 45 degrees: the extremes of the 90 degree face.
        for (const direction of [directionAt(45, 0), directionAt(45, 90), directionAt(Math.atan(Math.SQRT2) / kDegrees, 45)]) {
            const { u, v } = cubeFaceLookup(direction, tanHalfFov);
            for (const coordinate of [u, v]) {
                expect(coordinate).toBeGreaterThanOrEqual(0.5 - inner - 1e-12);
                expect(coordinate).toBeLessThanOrEqual(0.5 + inner + 1e-12);
                // In texels, at least half a texel from the border: the 2x2 footprint stays inside the face.
                expect(coordinate * faceSize).toBeGreaterThanOrEqual(0.5);
                expect(coordinate * faceSize).toBeLessThanOrEqual(faceSize - 0.5);
            }
        }
    });
});
