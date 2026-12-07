import { describe, expect, it } from "vitest";
import {
    Properties, RenderData, RenderGraph, Texture, createPass, readFrameClockState,
    type Device, type RenderContext,
} from "@web-falcor/falcor";
import {
    CameraEdit, CameraShakeNode, DollyZoomNode, FrameClock, HitStopClock,
    MultiClockShutterNode, WorldBendNode,
} from "../src/index.js";
import { sampleFrame } from "../../../v2r/frame-controls.js";

const mockDevice = {} as Device;
const mockCtx = {} as RenderContext;

function makeDummyTex(name: string): Texture {
    return Object.assign(Object.create(Texture.prototype), { name, width: 1, height: 1 }) as Texture;
}

describe("A418 time, camera, and deformation render-graph nodes", () => {
    it("registers all 7 nodes with PropertyReader rejectUnknown and atomic setProperties", () => {
        const names = [
            "FrameClock",
            "HitStopClock",
            "MultiClockShutter",
            "CameraEdit",
            "CameraShake",
            "DollyZoom",
            "WorldBend",
        ];
        for (const name of names) {
            const pass = createPass(mockDevice, name, new Properties());
            expect(pass).toBeDefined();
            const props = pass.getProperties();
            pass.setProperties(props);
            expect(() => pass.setProperties(new Properties({ unknownA418Key: 1 }))).toThrow(/unknown/i);
        }
    });

    it("propagates FrameClock -> HitStopClock -> MultiClockShutter via per-execution dictionary and rejects forged clock textures", () => {
        const fc = new FrameClock(mockDevice, new Properties({ frameRate: 24, frameIndex: 6 }));
        const hs = new HitStopClock(
            mockDevice,
            new Properties({
                frameRate: 24,
                frameCount: 48,
                events: [{ frame: 5, holdFrames: 3 }],
            }),
        );
        const sh = new MultiClockShutterNode(
            mockDevice,
            new Properties({
                frameRate: 24,
                shutterAngleDegrees: 180,
                subSampleCount: 4,
                subSampleIndex: 2,
                position: "Center",
            }),
        );

        const texFc = makeDummyTex("fc.clock");
        const texHs = makeDummyTex("hs.clock");
        const texSh = makeDummyTex("sh.clock");
        const execDict = new Map<string, unknown>();
        const passDict = new Map<string, unknown>();

        const rdFc = new RenderData(new Map([["clock", texFc]]), [64, 64], passDict, execDict);
        fc.execute(mockCtx, rdFc);

        const rdHs = new RenderData(new Map([["inClock", texFc], ["clock", texHs]]), [64, 64], passDict, execDict);
        hs.execute(mockCtx, rdHs);

        const hsState = readFrameClockState(new RenderData(new Map([["clock", texHs]]), [64, 64], passDict, execDict), "clock", "Test")!;
        expect(hsState.frameIndex).toBe(6);
        expect(hsState.presentationTime).toBeCloseTo(6 / 24, 6);
        // Frame 5 holds through frame 8, so frame 6 has sourceTime == 5/24 and previousSourceTime == 5/24!
        expect(hsState.sourceTime).toBeCloseTo(5 / 24, 6);
        expect(hsState.previousSourceTime).toBeCloseTo(5 / 24, 6);

        const rdSh = new RenderData(new Map([["inClock", texHs], ["clock", texSh]]), [64, 64], passDict, execDict);
        sh.execute(mockCtx, rdSh);
        const shState = readFrameClockState(new RenderData(new Map([["clock", texSh]]), [64, 64], passDict, execDict), "clock", "Test")!;
        expect(shState.shutterSubSampleIndex).toBe(2);
        expect(shState.shutterSubSampleCount).toBe(4);
        expect(shState.shutterWeight).toBeCloseTo(0.25, 6);

        // Stale / forged texture in a fresh executionDictionary must throw!
        const freshExecDict = new Map<string, unknown>();
        expect(() =>
            readFrameClockState(new RenderData(new Map([["clock", texFc]]), [64, 64], passDict, freshExecDict), "clock", "Consumer"),
        ).toThrow(/no FrameClock provenance/i);
    });

    it("anchors MultiClockShutter current/previous times and shutter bounds to a wired FrameClock (zero-angle & sourceTimeKeys precedence)", () => {
        const fc = new FrameClock(
            mockDevice,
            new Properties({
                frameIndex: 0,
                frameRate: 24,
                presentationTime: 10,
                previousPresentationTime: 9.5,
                sourceTime: 4,
                previousSourceTime: 3.5,
                resetMotion: false,
            }),
        );
        const shZero = new MultiClockShutterNode(
            mockDevice,
            new Properties({
                shutterAngleDegrees: 0,
                subSampleCount: 4,
                subSampleIndex: 0,
            }),
        );
        const texFc = makeDummyTex("fc.zero");
        const texSh = makeDummyTex("sh.zero");
        const execDict = new Map<string, unknown>();
        const passDict = new Map<string, unknown>();
        fc.execute(mockCtx, new RenderData(new Map([["clock", texFc]]), [64, 64], passDict, execDict));
        shZero.execute(mockCtx, new RenderData(new Map([["inClock", texFc], ["clock", texSh]]), [64, 64], passDict, execDict));
        const stZero = readFrameClockState(new RenderData(new Map([["clock", texSh]]), [64, 64], passDict, execDict), "clock", "Test")!;
        expect(stZero.presentationTime).toBeCloseTo(10, 9);
        expect(stZero.previousPresentationTime).toBeCloseTo(9.5, 9);
        expect(stZero.sourceTime).toBeCloseTo(4, 9);
        expect(stZero.previousSourceTime).toBeCloseTo(3.5, 9);
        expect(stZero.shutterOpenTime).toBeCloseTo(10, 9);
        expect(stZero.shutterCloseTime).toBeCloseTo(10, 9);

        // Non-zero shutter angle anchors open/close bounds around presentationTime=10 (not frameIndex/frameRate=0).
        const shOpen = new MultiClockShutterNode(
            mockDevice,
            new Properties({
                shutterAngleDegrees: 180,
                position: "Center",
                subSampleCount: 2,
                subSampleIndex: 0,
                sourceTimeKeys: [
                    { presentation: 9, source: 18 },
                    { presentation: 11, source: 22 },
                ],
            }),
        );
        const texOpen = makeDummyTex("sh.open");
        shOpen.execute(mockCtx, new RenderData(new Map([["inClock", texFc], ["clock", texOpen]]), [64, 64], passDict, execDict));
        const stOpen = readFrameClockState(new RenderData(new Map([["clock", texOpen]]), [64, 64], passDict, execDict), "clock", "Test")!;
        const halfOpen = 0.25 / 24;
        expect(stOpen.shutterOpenTime).toBeCloseTo(10 - halfOpen, 9);
        expect(stOpen.shutterCloseTime).toBeCloseTo(10 + halfOpen, 9);
        // Non-empty sourceTimeKeys takes precedence over upstream sourceTime (source = 2 * presentation).
        expect(stOpen.sourceTime).toBeCloseTo(2 * stOpen.presentationTime, 9);
    });

    it("validates CameraEdit, CameraShake, DollyZoom, and WorldBend constraints atomically", () => {
        const ce = new CameraEdit(mockDevice, new Properties({ focalDistance: 4.0 }));
        expect(() => ce.setProperties(new Properties({ fov: 45, fovY: 30 }))).toThrow(/at most one/i);
        expect(() => ce.setProperties(new Properties({ depthRange: [10, 5] }))).toThrow(/depthRange/i);
        // Failed updates leave prior state intact.
        expect(ce.getProperties().get("focalDistance")).toBe(4.0);

        const shake = new CameraShakeNode(mockDevice, new Properties({ events: [{ time: 0.2, strength: 0.8 }] }));
        expect(() => shake.setProperties(new Properties({ focalLengthKick: 0.9 }))).toThrow();
        expect(shake.getProperties().get("focalLengthKick")).toBe(0);

        const dolly = new DollyZoomNode(
            mockDevice,
            new Properties({
                positionKeys: [{ time: 0, value: [0, 1, 5] }, { time: 1, value: [0, 1, 2] }],
                targetKeys: [{ time: 0, value: [0, 1, 0] }],
                referenceFocalLength: 50,
            }),
        );
        expect(dolly.getProperties().get("referenceFocalLength")).toBe(50);

        const bend = new WorldBendNode(mockDevice, new Properties({ angleDeg: 45, bendLength: 8 }));
        expect(() => bend.setProperties(new Properties({ bendLength: 0 }))).toThrow(/greater than 0/i);
        expect(bend.getProperties().get("bendLength")).toBe(8);
        expect(bend.reflect().getField("deformState")).toBeDefined();
    });

    it("sampleFrame feeds FrameClock without overwriting downstream pass properties (while preserving v1 replay without FrameClock)", () => {
        // v2 graph with FrameClock: ImpactFrames.frameIndex must NOT be overwritten.
        const v2Graph = new RenderGraph(mockDevice, "v2");
        const clock = createPass(mockDevice, "FrameClock", new Properties({ frameRate: 24, frameIndex: 0 }));
        const impact = createPass(mockDevice, "ImpactFrames", new Properties({ frameIndex: 0, eventFrame: 3 }));
        v2Graph.addPass(clock, "Clock");
        v2Graph.addPass(impact, "Impact");
        sampleFrame(v2Graph, 3 / 24, 3);
        expect(clock.getProperties().get("frameIndex")).toBe(3);
        expect(clock.getProperties().get("sourceTime")).toBeCloseTo(3 / 24, 6);
        expect(impact.getProperties().get("frameIndex")).toBe(0);

        // v1 graph without FrameClock: ImpactFrames.frameIndex IS updated for frozen v1 replay.
        const v1Graph = new RenderGraph(mockDevice, "v1");
        const impactV1 = createPass(mockDevice, "ImpactFrames", new Properties({ frameIndex: 0, eventFrame: 3 }));
        v1Graph.addPass(impactV1, "Impact");
        sampleFrame(v1Graph, 3 / 24, 3);
        expect(impactV1.getProperties().get("frameIndex")).toBe(3);
    });
});
