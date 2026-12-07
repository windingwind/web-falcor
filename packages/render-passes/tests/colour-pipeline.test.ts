/**
 * Colour pipeline CPU contract (A188, P0-6): ToneMapper's explicit exposure sources and the auto-exposure nodes.
 *  - autoExposure declares a required 'exposure' input (no hidden luminance sub-pass) and removes the manual scale;
 *  - useSceneMetadata is an explicit opt-in that overrides, never overwrites, the authored values, and opting in without
 *    scene metadata is an error at either entry point (no silent fallback);
 *  - the 'exposure' input accepts only a 1x1 RGBA32Float texture;
 *  - exposureFormula EV100Standard applies the 1/1.2 calibration; exposureValue is applied, not ignored;
 *  - the auto-exposure nodes validate their ranges and output a 1x1 RGBA32Float 'exposure'.
 * Shader results (AgX / PBR Neutral against Blender, histogram metering, adaptation) are in
 * tests/gpu/suites/colour-pipeline.gpu.test.ts.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, ResourceFormat, createPass, type CompileData, type Device, type RenderContext, type Scene } from "@web-falcor/falcor";
import "../src/index.js";
import {
    evalAgXBlenderOcioCpu,
    getAgXLutTables,
    kAgXBaseLutSize,
    kAgXBlenderLookLabels,
    kAgXLumCompLutSize,
    type AgXLookName,
    type ToneMapper,
} from "../src/ToneMapper/ToneMapper.js";

const kRepoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");

const kStubDevice = {} as Device;
const kCompileData: CompileData = { defaultTexDims: [8, 8] };

function inputs(type: string, props: Record<string, unknown>): string[] {
    const pass = createPass(kStubDevice, type, new Properties(props as never));
    return pass.reflect(kCompileData).fields.filter((f) => f.isInput()).map((f) => f.name_);
}

function sceneWith(metadata: Record<string, number>): Scene {
    return { metadata } as unknown as Scene;
}

describe("ToneMapper exposure sources", () => {
    it("declares the required 'exposure' input only with autoExposure", () => {
        expect(inputs("ToneMapper", {})).toEqual(["src"]);
        expect(inputs("ToneMapper", { autoExposure: true })).toEqual(["src", "exposure"]);
        const pass = createPass(kStubDevice, "ToneMapper", new Properties({ autoExposure: true }));
        const exposure = pass.reflect(kCompileData).fields.find((f) => f.name_ === "exposure")!;
        expect(exposure.isOptional()).toBe(false);
    });

    it("uses the manual physical exposure without the edge and none with it", () => {
        const manual = createPass(kStubDevice, "ToneMapper", new Properties({ filmSpeed: 200, fNumber: 2, shutter: 50 })) as ToneMapper;
        expect(manual.manualExposureScale()).toBeCloseTo(200 / 100 / (50 * 4), 12);
        const auto = createPass(kStubDevice, "ToneMapper", new Properties({ autoExposure: true, filmSpeed: 200, fNumber: 2, shutter: 50 })) as ToneMapper;
        expect(auto.manualExposureScale()).toBe(1);
    });

    it("applies the photographic 1/1.2 calibration with exposureFormula EV100Standard", () => {
        const props = { filmSpeed: 100, fNumber: 1, shutter: 1 };
        const legacy = createPass(kStubDevice, "ToneMapper", new Properties(props)) as ToneMapper;
        const standard = createPass(kStubDevice, "ToneMapper", new Properties({ ...props, exposureFormula: "EV100Standard" })) as ToneMapper;
        expect(legacy.manualExposureScale()).toBe(1);
        expect(standard.manualExposureScale()).toBeCloseTo(1 / 1.2, 12);
        // EV100 = log2(N^2 * shutter * 100 / S) = log2(16 * 125 / 4) for f/4, 1/125 s, ISO 400.
        const camera = createPass(kStubDevice, "ToneMapper", new Properties({ filmSpeed: 400, fNumber: 4, shutter: 125, exposureFormula: "EV100Standard" })) as ToneMapper;
        expect(camera.manualExposureScale()).toBeCloseTo(1 / (1.2 * Math.pow(2, Math.log2((16 * 125 * 100) / 400))), 12);
    });

    it("keeps its own exposure settings unless useSceneMetadata opts in", () => {
        const metadata = { filmISO: 400, fNumber: 2.8, shutterSpeed: 100 };
        const own = createPass(kStubDevice, "ToneMapper", new Properties({ fNumber: 1.4 })) as ToneMapper;
        expect(own.getProperties().toJSON()["useSceneMetadata"]).toBe(false);
        own.setScene(sceneWith(metadata));
        expect(own.effectiveCamera()).toEqual({ filmSpeed: 100, fNumber: 1.4, shutter: 1 });

        const fromScene = createPass(kStubDevice, "ToneMapper", new Properties({ useSceneMetadata: true, fNumber: 1.4 })) as ToneMapper;
        fromScene.setScene(sceneWith(metadata));
        expect(fromScene.effectiveCamera()).toEqual({ filmSpeed: 400, fNumber: 2.8, shutter: 100 });
        expect([fromScene.filmSpeed, fromScene.fNumber, fromScene.shutter]).toEqual([400, 2.8, 100]);
        expect(fromScene.manualExposureScale()).toBeCloseTo(400 / 100 / (100 * 2.8 * 2.8), 12);
        // getProperties reports the authored values, so a round trip never bakes one scene's metadata into the pass.
        const props = fromScene.getProperties().toJSON();
        expect([props["filmSpeed"], props["fNumber"], props["shutter"]]).toEqual([100, 1.4, 1]);
    });

    it("applies enable / disable and scene switches on one live instance without stale values", () => {
        const pass = createPass(kStubDevice, "ToneMapper", new Properties({ fNumber: 1.4, filmSpeed: 200 })) as ToneMapper;
        pass.setScene(sceneWith({ filmISO: 400, fNumber: 2.8, shutterSpeed: 100 }));
        expect(pass.effectiveCamera()).toEqual({ filmSpeed: 200, fNumber: 1.4, shutter: 1 });
        pass.setProperties(new Properties({ useSceneMetadata: true })); // enable with the scene attached: applies now
        expect(pass.effectiveCamera()).toEqual({ filmSpeed: 400, fNumber: 2.8, shutter: 100 });
        pass.setScene(sceneWith({ filmISO: 800 })); // partial metadata: missing fields fall back to the authored values
        expect(pass.effectiveCamera()).toEqual({ filmSpeed: 800, fNumber: 1.4, shutter: 1 });
        pass.setProperties(new Properties({ useSceneMetadata: false })); // disable: the authored values again
        expect(pass.effectiveCamera()).toEqual({ filmSpeed: 200, fNumber: 1.4, shutter: 1 });
    });

    it("rejects opting in with a scene that has no camera exposure metadata, at either entry point, before any change", () => {
        const late = createPass(kStubDevice, "ToneMapper", new Properties({ useSceneMetadata: true })) as ToneMapper;
        expect(() => late.setScene(sceneWith({}))).toThrow(/no camera exposure metadata/);
        expect(late.scene).toBeNull();

        const attached = createPass(kStubDevice, "ToneMapper", new Properties({ fNumber: 2 })) as ToneMapper;
        attached.setScene(sceneWith({}));
        const before = attached.getProperties().toJSON();
        expect(() => attached.setProperties(new Properties({ useSceneMetadata: true, fNumber: 4 }))).toThrow(/no camera exposure metadata/);
        expect(attached.getProperties().toJSON()).toEqual(before);
        expect(attached.effectiveCamera().fNumber).toBe(2);

        const switching = createPass(kStubDevice, "ToneMapper", new Properties({ useSceneMetadata: true })) as ToneMapper;
        const good = sceneWith({ fNumber: 2.8 });
        switching.setScene(good);
        expect(() => switching.setScene(sceneWith({}))).toThrow(/no camera exposure metadata/);
        expect(switching.scene).toBe(good);
    });

    it("ignores a dictionary exposureValue like native parseProperties; the setter still applies it", () => {
        const ignored = createPass(kStubDevice, "ToneMapper", new Properties({ fNumber: 2, exposureValue: 4 })) as ToneMapper;
        expect(ignored.getProperties().toJSON()["shutter"]).toBeCloseTo(1, 12); // default shutter, not 2^4 / 2^2
        expect(ignored.getProperties().toJSON()["fNumber"]).toBeCloseTo(2, 12);
        expect(() => createPass(kStubDevice, "ToneMapper", new Properties({ exposureValue: 1e9 }))).toThrow(/exposureValue/);
        const aperture = createPass(kStubDevice, "ToneMapper", new Properties({ fNumber: 2 })) as ToneMapper;
        aperture.setExposureValue(4);
        expect(aperture.getProperties().toJSON()["shutter"]).toBeCloseTo(4, 12); // 2^4 / 2^2
        const shutter = createPass(kStubDevice, "ToneMapper", new Properties({ exposureMode: "ShutterPriority", shutter: 4 })) as ToneMapper;
        shutter.setExposureValue(4);
        expect(shutter.getProperties().toJSON()["fNumber"]).toBeCloseTo(2, 12); // sqrt(2^4 / 4)
    });

    it("rejects out-of-range values and unknown operators, leaving the pass unchanged", () => {
        const pass = createPass(kStubDevice, "ToneMapper", new Properties({ operator: "PBRNeutral" }));
        const before = pass.getProperties().toJSON();
        expect(() => pass.setProperties(new Properties({ shutter: 0.004 }))).toThrow(/'shutter' must be a finite number in \[0.1, 10000\]/);
        expect(() => pass.setProperties(new Properties({ operator: "Filmic" }))).toThrow(/'operator' must be one of .*AgX, AgXPunchy, PBRNeutral/);
        expect(() => pass.setProperties(new Properties({ operator: 5 }))).toThrow(/'operator'/);
        expect(pass.getProperties().toJSON()).toEqual(before);
    });

    it("accepts only a 1x1 single-layer single-sample RGBA32Float texture on the 'exposure' input (edges and external bindings alike)", () => {
        const pass = createPass(kStubDevice, "ToneMapper", new Properties({ autoExposure: true }));
        const compileWith = (configure: (field: ReturnType<RenderPassReflection["addInput"]>) => void) => {
            const connectedResources = new RenderPassReflection();
            configure(connectedResources.addInput("exposure", "connected"));
            return () => pass.compile({} as RenderContext, { defaultTexDims: [64, 48], connectedResources });
        };
        expect(compileWith((f) => f.texture2D(1, 1).format(ResourceFormat.RGBA32Float))).not.toThrow();
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA32Float))).toThrow(/1x1 single-layer single-sample RGBA32Float .* got Texture2D 64x48 layers=1 samples=1 RGBA32Float/);
        expect(compileWith((f) => f.texture2D(4, 4).format(ResourceFormat.RGBA32Float))).toThrow(/got Texture2D 4x4 layers=1/);
        expect(compileWith((f) => f.texture2D(1, 1).format(ResourceFormat.RGBA16Float))).toThrow(/got Texture2D 1x1 layers=1 samples=1 RGBA16Float/);
        expect(compileWith((f) => f.texture3D(1, 1, 1).format(ResourceFormat.RGBA32Float))).toThrow(/got Texture3D/);
        // texture2D(width, height, sampleCount, mipCount, arraySize)
        expect(compileWith((f) => f.texture2D(1, 1, 1, 1, 2).format(ResourceFormat.RGBA32Float))).toThrow(/got Texture2D 1x1 layers=2 samples=1/);
        expect(compileWith((f) => f.texture2D(1, 1, 4, 1, 1).format(ResourceFormat.RGBA32Float))).toThrow(/got Texture2D 1x1 layers=1 samples=4/);
        // Without autoExposure there is no 'exposure' input to validate.
        const manual = createPass(kStubDevice, "ToneMapper", new Properties());
        expect(() => manual.compile({} as RenderContext, { defaultTexDims: [8, 8], connectedResources: new RenderPassReflection() })).not.toThrow();
    });

    it("lists the new operators by name", () => {
        for (const operator of ["AgX", "AgXPunchy", "PBRNeutral", "Aces"]) {
            expect(createPass(kStubDevice, "ToneMapper", new Properties({ operator })).getProperties().toJSON()["operator"]).toBe(operator);
        }
    });
});

describe("Auto-exposure nodes", () => {
    for (const type of ["AutoExposureHistogramPass", "AutoExposureMeanPass"]) {
        it(`${type} reads 'color' and writes a 1x1 RGBA32Float 'exposure'`, () => {
            const fields = createPass(kStubDevice, type, new Properties()).reflect(kCompileData).fields;
            expect(fields.filter((f) => f.isInput()).map((f) => f.name_)).toEqual(["color"]);
            const exposure = fields.find((f) => f.name_ === "exposure")!;
            expect([exposure.isOutput(), exposure.width, exposure.height, exposure.format_]).toEqual([true, 1, 1, ResourceFormat.RGBA32Float]);
        });
    }

    it("AutoExposureHistogramPass has the documented defaults", () => {
        expect(createPass(kStubDevice, "AutoExposureHistogramPass", new Properties()).getProperties().toJSON()).toEqual({
            minLogLum: -12,
            maxLogLum: 16,
            lowPercentile: 0.1,
            highPercentile: 0.95,
            minEV: -4,
            maxEV: 12,
            speedUp: 0.05,
            speedDown: 1 / 60,
        });
    });

    it("AutoExposureHistogramPass rejects empty ranges", () => {
        const make = (props: Record<string, number>) => () => createPass(kStubDevice, "AutoExposureHistogramPass", new Properties(props));
        expect(make({ minLogLum: 4, maxLogLum: 4 })).toThrow(/minLogLum .* must be below maxLogLum/);
        expect(make({ lowPercentile: 0.5, highPercentile: 0.5 })).toThrow(/lowPercentile .* must be below highPercentile/);
        expect(make({ minEV: 3, maxEV: 2 })).toThrow(/minEV .* must not exceed maxEV/);
        expect(make({ highPercentile: 1.5 })).toThrow(/'highPercentile' must be a finite number in \[0, 1\]/);
        expect(make({ speedUp: -1 })).toThrow(/'speedUp'/);
    });
});

describe("ToneMapper AgX BlenderOCIO deterministic LUTs & looks (A411)", () => {
    it("defaults to Analytic / None and omits agxMode & agxLook from getProperties() at defaults for frozen v1 compatibility", () => {
        const def = createPass(kStubDevice, "ToneMapper", new Properties({ operator: "AgX" })) as ToneMapper;
        expect(def.agxMode).toBe("Analytic");
        expect(def.agxLook).toBe("None");
        const defJson = def.getProperties().toJSON();
        expect("agxMode" in defJson).toBe(false);
        expect("agxLook" in defJson).toBe(false);

        def.setProperties(new Properties({ agxMode: "BlenderOCIO", agxLook: "HighContrast" }));
        expect(def.agxMode).toBe("BlenderOCIO");
        expect(def.agxLook).toBe("HighContrast");
        const activeJson = def.getProperties().toJSON();
        expect(activeJson["agxMode"]).toBe("BlenderOCIO");
        expect(activeJson["agxLook"]).toBe("HighContrast");

        expect(() => def.setProperties(new Properties({ agxMode: "UnknownMode" }))).toThrow(/'agxMode'/);
        expect(() => def.setProperties(new Properties({ agxLook: "UnknownLook" }))).toThrow(/'agxLook'/);
        expect(def.getProperties().toJSON()).toEqual(activeJson);

        def.agxMode = "Analytic";
        def.agxLook = "None";
        expect("agxMode" in def.getProperties().toJSON()).toBe(false);
        expect("agxLook" in def.getProperties().toJSON()).toBe(false);
    });

    it("synthesizes 57^3 and 37^3 RGBA16Float LUTs matching Blender 4.4.3 within <= 1/255 across all 10 looks", () => {
        const { baseSrgb57, lumComp37 } = getAgXLutTables();
        expect(baseSrgb57.length).toBe(kAgXBaseLutSize ** 3 * 4);
        expect(lumComp37.length).toBe(kAgXLumCompLutSize ** 3 * 4);

        const fixturePath = path.resolve(kRepoRoot, "tests/gpu/assets/colour/blender-view-transforms.json");
        const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf8")) as {
            samples: [number, number, number][];
            AgXLooks: Record<string, [number, number, number][]>;
        };
        const srgbEnc = (v: number): number => {
            const c = Math.min(1, Math.max(0, v));
            return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
        };

        for (const [lookKey, blenderLabel] of Object.entries(kAgXBlenderLookLabels) as [AgXLookName, string][]) {
            const ref = fixture.AgXLooks[blenderLabel];
            expect(ref, blenderLabel).toBeDefined();
            let max255 = 0;
            for (let i = 0; i < fixture.samples.length; i++) {
                const lin = evalAgXBlenderOcioCpu(fixture.samples[i]!, lookKey);
                for (let ch = 0; ch < 3; ch++) {
                    const diff255 = Math.abs(srgbEnc(lin[ch]!) - ref![i]![ch]!) * 255;
                    if (diff255 > max255) max255 = diff255;
                }
            }
            expect(max255, `${lookKey} (${blenderLabel}) max255=${max255.toFixed(4)}`).toBeLessThanOrEqual(1.0);
        }
    });

    it("sets agxMode: 'BlenderOCIO' explicitly in v2 item template and Blender-comparison validation graphs", async () => {
        const physicsMod = await import(path.resolve(kRepoRoot, "v2r/examples/physics-replay.mjs"));
        const physIr = physicsMod.physicsRenderGraph();
        const tone = physIr.passes.find((p: { type: string }) => p.type === "ToneMapper");
        expect(tone?.params?.agxMode).toBe("BlenderOCIO");

        for (const rel of [
            "v2r/examples/particle-baffle.mjs",
            "v2r/validation/imported-renderer-controls.mjs",
            "v2r/validation/imported-light-reference.mjs",
        ]) {
            const src = fs.readFileSync(path.resolve(kRepoRoot, rel), "utf8");
            expect(src, rel).toContain('agxMode: "BlenderOCIO"');
        }
    });
});
