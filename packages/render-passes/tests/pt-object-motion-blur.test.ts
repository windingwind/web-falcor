import { describe, expect, it } from "vitest";
import {
    Properties,
    RenderData,
    Texture,
    createPass,
    readFrameClockState,
    type Device,
    type FrameClockState,
    type RenderContext,
} from "@web-falcor/falcor";
import {
    composeRowMajorMatrixTRS,
    computeCyclesShutterWindow,
    computeSweptRigidBounds,
    decomposeRowMajorMatrixTRS,
    interpolateRowMajorMatrixTRS,
    interpolateTRSArray,
    resolveMotionBlurShutterWindow,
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

    it("B2: polar decomposition preserves non-uniform parent scale x child rotation shear", () => {
        // Parent non-uniform scale diag(2, 0.5, 1) * child 35-deg Z rotation -> sheared affine matrix!
        const a = (35 * Math.PI) / 180;
        const c = Math.cos(a), s = Math.sin(a);
        const sheared = new Float32Array([
            2 * c, -2 * s, 0, 1.5,
            0.5 * s, 0.5 * c, 0, -0.75,
            0, 0, 1, 0.25,
            0, 0, 0, 1,
        ]);
        const dec = decomposeRowMajorMatrixTRS(sheared);
        const rec = composeRowMajorMatrixTRS(dec);
        for (let i = 0; i < 16; i++) {
            expect(rec[i]).toBeCloseTo(sheared[i]!, 5);
        }
        // Also verify reflection (det < 0) + shear round-trips cleanly.
        const reflected = new Float32Array([
            -2 * c, -2 * s, 0, 0,
            0.5 * s, -0.5 * c, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        ]);
        const recRef = composeRowMajorMatrixTRS(decomposeRowMajorMatrixTRS(reflected));
        for (let i = 0; i < 16; i++) {
            expect(recRef[i]).toBeCloseTo(reflected[i]!, 5);
        }
    });

    it("clock mapping: HitStopClock (plain and via MultiClockShutter) collapses shutter span to zero during hold, and handles reverse rate", () => {
        const ctx = {} as RenderContext;
        const fc = createPass(mockDevice, "FrameClock", { frameRate: 24, frameIndex: 3, presentationTime: 3 / 24, previousPresentationTime: 2 / 24, sourceTime: 3 / 24, previousSourceTime: 2 / 24 });
        const hs = createPass(mockDevice, "HitStopClock", { frameRate: 24, frameCount: 24, events: [{ frame: 2, holdFrames: 3 }] });
        const mcs = createPass(mockDevice, "MultiClockShutter", { frameRate: 24, shutterAngleDegrees: 180, subSampleCount: 4, subSampleIndex: 1 });

        const passDict = new Map<string, unknown>();
        const execDict = new Map<string, unknown>();
        const tFc = Object.create(Texture.prototype) as Texture;
        const tHs = Object.create(Texture.prototype) as Texture;
        const tMcs = Object.create(Texture.prototype) as Texture;
        const makeRD = (map: Record<string, Texture>) => new RenderData(new Map(Object.entries(map)), [64, 64], passDict, execDict);

        fc.execute(ctx, makeRD({ clock: tFc }));
        hs.execute(ctx, makeRD({ inClock: tFc, clock: tHs }));
        mcs.execute(ctx, makeRD({ inClock: tHs, clock: tMcs }));

        const hsState = readFrameClockState(makeRD({ clock: tHs }), "clock", "Test")!;
        const mcsState = readFrameClockState(makeRD({ clock: tMcs }), "clock", "Test")!;

        // During hold (frame 3 is inside hold [2, 4]): sourceTime is frozen (previousSourceTime === sourceTime).
        expect(hsState.sourceTime).toBeCloseTo(hsState.previousSourceTime, 9);
        expect(hsState.presentationTime).toBeGreaterThan(hsState.previousPresentationTime);

        // Plain HitStopClock -> resolveMotionBlurShutterWindow must collapse to [sourceTime, sourceTime].
        const plainWin = resolveMotionBlurShutterWindow(hsState, 0.5, "Center");
        expect(plainWin.openTime).toBeCloseTo(hsState.sourceTime, 9);
        expect(plainWin.closeTime).toBeCloseTo(hsState.sourceTime, 9);
        expect(plainWin.frameDuration).toBe(0);

        // FrameClock -> HitStopClock -> MultiClockShutter -> resolveMotionBlurShutterWindow must also collapse!
        expect(mcsState.shutterOpenSourceTime).toBeCloseTo(hsState.sourceTime, 9);
        expect(mcsState.shutterCloseSourceTime).toBeCloseTo(hsState.sourceTime, 9);
        const mcsWin = resolveMotionBlurShutterWindow(mcsState, 0.5, "Center");
        expect(mcsWin.openTime).toBeCloseTo(hsState.sourceTime, 9);
        expect(mcsWin.closeTime).toBeCloseTo(hsState.sourceTime, 9);

        // Reverse playback rate (-1x): openTime > closeTime with exact reversed span.
        const revClock: FrameClockState = {
            presentationTime: 2 / 24,
            previousPresentationTime: 1 / 24,
            sourceTime: 1.0,
            previousSourceTime: 1.0 + 1 / 24,
            frameIndex: 2,
            frameRate: 24,
            resetMotion: false,
            producerPass: "Test",
        };
        const revWin = resolveMotionBlurShutterWindow(revClock, 0.5, "Center");
        expect(revWin.frameDuration).toBeCloseTo(-1 / 24, 9);
        expect(revWin.openTime).toBeCloseTo(1.0 + 0.25 / 24, 9);
        expect(revWin.closeTime).toBeCloseTo(1.0 - 0.25 / 24, 9);
        expect(revWin.openTime).toBeGreaterThan(revWin.closeTime);
    });

    it("non-affine sourceTimeKeys: preserves turnaround (0->1->0) and monotone slope changes via sampleShutterSourceTime", () => {
        const ctx = {} as RenderContext;
        const passDict = new Map<string, unknown>();
        const execDict = new Map<string, unknown>();
        const tMcs = Object.create(Texture.prototype) as Texture;
        const makeRD = (map: Record<string, Texture>) => new RenderData(new Map(Object.entries(map)), [64, 64], passDict, execDict);

        // Turnaround 0 -> 1 -> 0 across a 360-deg shutter centered at frame 1 (frameRate = 1 -> shutter [0.5, 1.5]):
        // open=0.5 -> source=0, mid=1.0 -> source=1, close=1.5 -> source=0.
        const mcsTurn = createPass(mockDevice, "MultiClockShutter", {
            frameRate: 1,
            frameIndex: 1,
            shutterAngleDegrees: 360,
            subSampleCount: 1,
            subSampleIndex: 0,
            sourceTimeKeys: [
                { presentation: 0.5, source: 0 },
                { presentation: 1.0, source: 1 },
                { presentation: 1.5, source: 0 },
            ],
        });
        mcsTurn.execute(ctx, makeRD({ clock: tMcs }));
        const turnState = readFrameClockState(makeRD({ clock: tMcs }), "clock", "Test")!;
        const turnWin = resolveMotionBlurShutterWindow(turnState, 1.0, "Center");
        // Endpoints are equal (0 and 0), yet sampleSourceTime preserves the interior peak 1 at u = 0.5!
        expect(turnWin.openTime).toBeCloseTo(0, 9);
        expect(turnWin.closeTime).toBeCloseTo(0, 9);
        expect(turnWin.sampleSourceTime).toBeDefined();
        expect(turnWin.sampleSourceTime!(0)).toBeCloseTo(0, 9);
        expect(turnWin.sampleSourceTime!(0.5)).toBeCloseTo(1, 9);
        expect(turnWin.sampleSourceTime!(1)).toBeCloseTo(0, 9);

        // Monotone slope change 0 -> 0.1 -> 1.0 across [0.5, 1.5]: midpoint u=0.5 must evaluate to 0.1, NOT 0.5!
        const mcsRamp = createPass(mockDevice, "MultiClockShutter", {
            frameRate: 1,
            frameIndex: 1,
            shutterAngleDegrees: 360,
            subSampleCount: 1,
            subSampleIndex: 0,
            sourceTimeKeys: [
                { presentation: 0.5, source: 0 },
                { presentation: 1.0, source: 0.1 },
                { presentation: 1.5, source: 1.0 },
            ],
        });
        const execDict2 = new Map<string, unknown>();
        const tMcs2 = Object.create(Texture.prototype) as Texture;
        const makeRD2 = (map: Record<string, Texture>) => new RenderData(new Map(Object.entries(map)), [64, 64], passDict, execDict2);
        mcsRamp.execute(ctx, makeRD2({ clock: tMcs2 }));
        const rampState = readFrameClockState(makeRD2({ clock: tMcs2 }), "clock", "Test")!;
        const rampWin = resolveMotionBlurShutterWindow(rampState, 1.0, "Center");
        expect(rampWin.sampleSourceTime).toBeDefined();
        expect(rampWin.sampleSourceTime!(0)).toBeCloseTo(0, 9);
        expect(rampWin.sampleSourceTime!(0.5)).toBeCloseTo(0.1, 9);
        expect(rampWin.sampleSourceTime!(1)).toBeCloseTo(1.0, 9);
    });
});
