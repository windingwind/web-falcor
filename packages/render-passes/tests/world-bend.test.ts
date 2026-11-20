/** WorldBend preset: properties, atomic updates, explicit time and the bend it installs. Reads as a usage example. */
import { describe, expect, it } from "vitest";
import { BendDeformation, BendRegion, BendSide, CurveInterpolation, Properties, ScalarCurve, float3 } from "@web-falcor/falcor";
import { WorldBend } from "../src/Deformation/WorldBend.js";
import { PropertyReader } from "../src/Utils/PropertyReader.js";

/** A city street along -z that folds up beyond z = -4 over 6 units. */
const kStreet = { pivot: [0, 0, -4], direction: [0, 0, -1], up: [0, 1, 0], bendLength: 6, angleDeg: 90 };

const sameBits = (a: float3, b: float3) => Object.is(a.x, b.x) && Object.is(a.y, b.y) && Object.is(a.z, b.z);

describe("WorldBend", () => {
    it("has documented defaults and round-trips its properties", () => {
        const preset = new WorldBend();
        expect(preset.getProperties().toJSON()).toEqual({
            angleDeg: 90,
            bendLength: 10,
            pivot: [0, 0, 0],
            direction: [0, 0, -1],
            up: [0, 1, 0],
            side: "Positive",
            region: "Unbounded",
            bandHalfWidth: 5,
            bandFalloff: 2,
        });
        const custom = new WorldBend(new Properties({ ...kStreet, side: "Symmetric", region: "Band", bandHalfWidth: 2, bandFalloff: 1 }));
        expect(new WorldBend(custom.getProperties()).getProperties().toJSON()).toEqual(custom.getProperties().toJSON());
    });

    it("installs the BendDeformation of its parameters (degrees to radians)", () => {
        const preset = new WorldBend(new Properties(kStreet));
        const expected = BendDeformation.create({
            pivot: new float3(0, 0, -4),
            direction: new float3(0, 0, -1),
            up: new float3(0, 1, 0),
            angle: 0.5 * Math.PI,
            bendLength: 6,
            side: BendSide.Positive,
            region: BendRegion.Unbounded,
            bandHalfWidth: 5,
            bandFalloff: 2,
        });
        const actual = preset.deformationAt(0);
        for (const p of [new float3(0.5, 0, -7), new float3(-1, 1.2, -12), new float3(0, 0, 1)]) {
            expect(sameBits(actual.deformPoint(p), expected.deformPoint(p))).toBe(true);
        }
        expect(actual.radius).toBeCloseTo(12 / Math.PI, 12);
    });

    it("animates the angle with an authored curve and uses explicit current and previous times", () => {
        const preset = new WorldBend(new Properties(kStreet));
        preset.setAngleCurve(
            new ScalarCurve(
                [
                    { time: 0, value: 0 },
                    { time: 2, value: 180 },
                ],
                CurveInterpolation.Linear,
            ),
        );
        expect(preset.angleAt(0.5)).toBe(45);
        const stage = preset.stageAt(1, 1 - 1 / 24);
        const p = new float3(0, 0, -7);
        expect(sameBits(stage.current.deformPoint(p), preset.deformationAt(1).deformPoint(p))).toBe(true);
        expect(sameBits(stage.previous.deformPoint(p), preset.deformationAt(1 - 1 / 24).deformPoint(p))).toBe(true);
        // A cut: the same time twice, no fold motion.
        const cut = preset.stageAt(1);
        expect(sameBits(cut.current.deformPoint(p), cut.previous.deformPoint(p))).toBe(true);
        // Time 0 of the curve is the flat city.
        expect(preset.stageAt(0).isIdentity).toBe(true);
        preset.setAngleCurve(null);
        expect(preset.angleAt(1)).toBe(90);
    });

    it("rejects curve values beyond a full roll when sampled", () => {
        const preset = new WorldBend(new Properties(kStreet));
        preset.setAngleCurve(new ScalarCurve([{ time: 0, value: 400 }]));
        expect(() => preset.deformationAt(0)).toThrow("WorldBend: the fold angle at time 0 is 400 degrees, outside [-360, 360]");
        expect(() => preset.angleAt(Number.NaN)).toThrow(/time must be finite/);
    });

    it("rejects invalid updates atomically, naming the property", () => {
        const preset = new WorldBend(new Properties(kStreet));
        const before = preset.getProperties().toJSON();
        const attempts: [Record<string, unknown>, RegExp][] = [
            [{ angleDeg: 45, bendLength: -1 }, /property 'bendLength' must be a finite number in \[0, 1000000\]/],
            [{ angleDeg: 45, bendLength: 0 }, /'bendLength' must be greater than 0/],
            [{ angleDeg: 400 }, /property 'angleDeg'/],
            [{ angleDeg: 45, pivot: [0, 0] }, /property 'pivot' must be three finite numbers/],
            [{ angleDeg: 45, direction: [0, 0, 0] }, /WorldBend: 'direction' must not be zero/],
            [{ angleDeg: 45, up: [0, 0, -3] }, /WorldBend: 'up' must not be zero or parallel to 'direction'/],
            [{ angleDeg: 45, side: "Left" }, /property 'side' must be one of Positive, Symmetric/],
            [{ angleDeg: 45, region: 1 }, /property 'region' must be one of Unbounded, Band/],
            [{ angleDeg: 45, bandFalloff: Number.NaN }, /property 'bandFalloff'/],
            [{ angleDeg: 45, angel: 30 }, /unknown property 'angel'/],
        ];
        for (const [update, message] of attempts) {
            expect(() => preset.setProperties(new Properties(update as never))).toThrow(message);
            expect(preset.getProperties().toJSON()).toEqual(before);
        }
        preset.setProperties(new Properties({ angleDeg: 45 }));
        expect(preset.getProperties().toJSON()).toEqual({ ...before, angleDeg: 45 });
    });
});

describe("PropertyReader.vector3", () => {
    it("reads three finite numbers in range and keeps the current value when absent", () => {
        const reader = new PropertyReader("Example", new Properties({ pivot: [1, -2, 3] }));
        expect(reader.vector3("pivot", [0, 0, 0], -10, 10)).toEqual([1, -2, 3]);
        expect(reader.vector3("up", [0, 1, 0], -1, 1)).toEqual([0, 1, 0]);
        expect(() => new PropertyReader("Example", new Properties({ pivot: [1, 2, 30] })).vector3("pivot", [0, 0, 0], -10, 10)).toThrow(
            "Example: property 'pivot' must be three finite numbers, each in [-10, 10], got [1,2,30]",
        );
    });
});
