/** A435 (G71 / RAIN-c): CPU contract tests for scene-lit RainLayer and SurfaceWetness FrameClock sync. */
import { describe, expect, it } from "vitest";
import { FieldFlags, FieldType, Properties, ResourceFormat, createPass, type CompileData } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";
import { kEnvIrradianceSHBytes } from "../src/RasterLighting/EnvPrefilterPass.js";
import "../src/index.js";

const kCompileData: CompileData = {
    defaultTexDims: [64, 64],
    defaultTexFormat: ResourceFormat.RGBA32Float,
};

describe("A435 G71 RainLayer + SurfaceWetness reflection and property contracts", () => {
    it("RainLayer reflects optional envIrradianceSH, lightingState, clock, and cameraState inputs", () => {
        const pass = createPass(kStubDevice, "RainLayer", new Properties({ lightingMode: "Scene" }));
        const refl = pass.reflect(kCompileData);
        const sh = refl.getField("envIrradianceSH");
        expect(sh).toBeDefined();
        expect(sh!.type_).toBe(FieldType.RawBuffer);
        expect(sh!.width).toBe(kEnvIrradianceSHBytes);
        expect((sh!.flags_ & FieldFlags.Optional) !== 0).toBe(true);

        for (const name of ["lightingState", "clock", "cameraState"] as const) {
            const f = refl.getField(name);
            expect(f, `missing optional input ${name}`).toBeDefined();
            expect((f!.flags_ & FieldFlags.Optional) !== 0).toBe(true);
        }
    });

    it("RainLayer defaults to Unlit and preserves atomic setProperties on invalid lighting params", () => {
        const pass = createPass(kStubDevice, "RainLayer", new Properties());
        const defaults = pass.getProperties();
        expect(defaults.get("lightingMode")).toBe("Unlit");
        expect(defaults.get("scatterAnisotropy")).toBe(0.72);
        expect(defaults.get("ambientScale")).toBe(0.35);
        expect(defaults.get("directScale")).toBe(1.0);

        expect(() => pass.setProperties(new Properties({ lightingMode: "Scene", scatterAnisotropy: 1.5 }))).toThrow(/scatterAnisotropy/);
        expect(pass.getProperties().get("lightingMode")).toBe("Unlit");
    });

    it("SurfaceWetness reflects optional clock input and legacy post-lighting RainWetness is retired", () => {
        const pass = createPass(kStubDevice, "SurfaceWetness", new Properties());
        const refl = pass.reflect(kCompileData);
        const clock = refl.getField("clock");
        expect(clock).toBeDefined();
        expect((clock!.flags_ & FieldFlags.Optional) !== 0).toBe(true);
        expect(() => createPass(kStubDevice, "RainWetness", new Properties())).toThrow();
    });
});
