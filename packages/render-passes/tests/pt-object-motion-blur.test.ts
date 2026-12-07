import { describe, expect, it } from "vitest";
import { Properties, createPass, type Device } from "@web-falcor/falcor";
import {
    composeRowMajorMatrixTRS,
    computeCyclesShutterWindow,
    computeSweptRigidBounds,
    decomposeRowMajorMatrixTRS,
    interpolateRowMajorMatrixTRS,
    interpolateTRSArray,
    sampleShutterStepTimes,
    validateMotionSteps,
} from "../src/index.js";

const mockDevice = {} as Device;

describe("A409 PT object motion blur: Cycles shutter math, TRS slerp, and PathTracer props", () => {
    it("computes Blender/Cycles shutter windows (Center, Start, End) and step times", () => {
        // Default 24 fps, shutterTime = 0.5 -> span = 1/48 s
        const dt = 1 / 24;
        const center = computeCyclesShutterWindow(1.0, dt, 0.5, "Center");
        expect(center.open).toBeCloseTo(1.0 - 0.25 * dt, 9);
        expect(center.close).toBeCloseTo(1.0 + 0.25 * dt, 9);

        const start = computeCyclesShutterWindow(1.0, dt, 0.5, "Start");
        expect(start.open).toBeCloseTo(1.0, 9);
        expect(start.close).toBeCloseTo(1.0 + 0.5 * dt, 9);

        const end = computeCyclesShutterWindow(1.0, dt, 0.5, "End");
        expect(end.open).toBeCloseTo(1.0 - 0.5 * dt, 9);
        expect(end.close).toBeCloseTo(1.0, 9);

        const steps = sampleShutterStepTimes(0, 1, 5);
        expect(steps).toEqual([0, 0.25, 0.5, 0.75, 1]);
    });

    it("interpolates rigid rotations via TRS slerp without matrix-lerp shrinkage", () => {
        // 90-degree rotation around Z + translation [2, 0, 0].
        const m0 = composeRowMajorMatrixTRS({
            translation: [0, 0, 0],
            rotation: [0, 0, 0, 1],
            scale: [1, 1, 1],
        });
        const angle = Math.PI / 2;
        const m1 = composeRowMajorMatrixTRS({
            translation: [2, 0, 0],
            rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
            scale: [1, 1, 1],
        });

        const mid = interpolateRowMajorMatrixTRS(m0, m1, 0.5);
        const dMid = decomposeRowMajorMatrixTRS(mid);
        // Translation midpoint = [1, 0, 0], scale stays exactly [1, 1, 1] (no shrinkage!).
        expect(dMid.translation[0]).toBeCloseTo(1, 6);
        expect(dMid.scale[0]).toBeCloseTo(1, 6);
        expect(dMid.scale[1]).toBeCloseTo(1, 6);
        expect(dMid.scale[2]).toBeCloseTo(1, 6);
        // Point (1, 0, 0) rotated by 45 deg + translated by (1, 0, 0) -> (1 + cos45, sin45, 0)
        const px = mid[0]! * 1 + mid[3]!;
        const py = mid[4]! * 1 + mid[7]!;
        expect(px).toBeCloseTo(1 + Math.SQRT1_2, 6);
        expect(py).toBeCloseTo(Math.SQRT1_2, 6);
    });

    it("validates PathTracer objectMotionBlur properties and rejects unknown or conflicting keys", () => {
        const pt = createPass(
            mockDevice,
            "PathTracer",
            new Properties({
                objectMotionBlur: true,
                shutterTime: 0.5,
                shutterPosition: "Center",
                motionSteps: 5,
            }),
        );
        const props = pt.getProperties();
        expect(props.get("objectMotionBlur")).toBe(true);
        expect(props.get("shutterTime")).toBe(0.5);
        expect(props.get("shutterPosition")).toBe("Center");
        expect(props.get("motionSteps")).toBe(5);

        expect(() => pt.setProperties(new Properties({ unknownMotionKey: 1 }))).toThrow(/unknown/i);
        // A1: motionSteps must be odd >= 3; even values (2, 4) and < 3 must be rejected.
        expect(() => pt.setProperties(new Properties({ motionSteps: 1 }))).toThrow();
        expect(() => pt.setProperties(new Properties({ motionSteps: 2 }))).toThrow();
        expect(() => pt.setProperties(new Properties({ motionSteps: 4 }))).toThrow(/odd/i);
        expect(() => validateMotionSteps(3)).not.toThrow();
        expect(() => pt.setProperties(new Properties({ shutterTime: 1.5 }))).toThrow();
        expect(() => pt.setProperties(new Properties({ useRTXDI: true }))).toThrow(/RTXDI/i);
        expect(() => pt.setProperties(new Properties({ rngMode: "WorldSpace" }))).toThrow(/WorldSpace/i);
    });

    it("A3: 128-step swept rigid bounds conservatively enclose a 90-degree rotating bar at every rayTime", () => {
        // Bar from (0,0,0) to (2,0,0) rotating 90 degrees about Z over 3 keys (0, 45, 90 deg).
        const localPts: readonly [number, number, number][] = [
            [0, 0, 0],
            [2, 0, 0],
            [2, 0.2, 0],
        ];
        const trsSteps = [0, Math.PI / 4, Math.PI / 2].map((a) => ({
            translation: [0, 0, 0] as const,
            rotation: [0, 0, Math.sin(a / 2), Math.cos(a / 2)] as const,
            scale: [1, 1, 1] as const,
        }));
        const bounds = computeSweptRigidBounds(localPts, trsSteps);
        // Verify densely at 1000 intermediate ray times that NO point ever leaves the swept box!
        // (Chord-only union of endpoints [0, 90 deg] would miss the circular arc at 45 deg, radius=2.)
        const eps = 1e-4;
        for (let k = 0; k <= 1000; k++) {
            const t = k / 1000;
            const m = composeRowMajorMatrixTRS(interpolateTRSArray(trsSteps, t));
            for (const [lx, ly, lz] of localPts) {
                const wx = m[0]! * lx + m[1]! * ly + m[2]! * lz + m[3]!;
                const wy = m[4]! * lx + m[5]! * ly + m[6]! * lz + m[7]!;
                const wz = m[8]! * lx + m[9]! * ly + m[10]! * lz + m[11]!;
                expect(wx).toBeGreaterThanOrEqual(bounds.min[0] - eps);
                expect(wx).toBeLessThanOrEqual(bounds.max[0] + eps);
                expect(wy).toBeGreaterThanOrEqual(bounds.min[1] - eps);
                expect(wy).toBeLessThanOrEqual(bounds.max[1] + eps);
                expect(wz).toBeGreaterThanOrEqual(bounds.min[2] - eps);
                expect(wz).toBeLessThanOrEqual(bounds.max[2] + eps);
            }
        }
        // Arc at 45 deg reaches (sqrt(2), sqrt(2)) > 1.41; max X and Y must both be >= 2.0.
        expect(bounds.max[0]).toBeGreaterThanOrEqual(2.0 - 1e-5);
        expect(bounds.max[1]).toBeGreaterThanOrEqual(2.0 - 1e-5);
    });
});
