import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, ResourceFormat, type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import { DeferredLighting, SkyVisibility } from "../src/index.js";

const stubDevice = {} as unknown as Device;
const stubCtx = {} as unknown as RenderContext;

function makeCompileData(connectedFields: string[]): CompileData {
    const reflection = new RenderPassReflection();
    for (const name of connectedFields) {
        const format = name === "vbuffer" ? ResourceFormat.RGBA32Uint : ResourceFormat.RGBA32Float;
        reflection.addInput(name, name).texture2D(64, 64).format(format);
    }
    return {
        defaultTexDims: [64, 64],
        defaultTexFormat: ResourceFormat.RGBA32Float,
        connectedResources: reflection,
    };
}

describe("A382 SkyVisibility.bounces and DeferredLighting.indirectSpecular contracts", () => {
    it("validates SkyVisibility.bounces atomically and omits the default 3 from getProperties (A414)", () => {
        const pass = new SkyVisibility(stubDevice);
        expect(pass.getProperties().has("bounces")).toBe(false);

        pass.setProperties(new Properties({ bounces: 2 }));
        expect(pass.getProperties().get("bounces")).toBe(2);

        for (const bad of [0, 9, 1.5, "3", true]) {
            expect(() => pass.setProperties(new Properties({ bounces: bad }))).toThrow();
        }
        // State stays untouched after failed validation.
        expect(pass.getProperties().get("bounces")).toBe(2);

        pass.setProperties(new Properties({ bounces: 1 }));
        expect(pass.getProperties().get("bounces")).toBe(1);
        pass.setProperties(new Properties({ bounces: 3 }));
        expect(pass.getProperties().has("bounces")).toBe(false);
    });

    it("validates DeferredLighting.indirectSpecular and fails closed at compile() on invalid combinations", () => {
        const pass = new DeferredLighting(stubDevice, new Properties({ shadowMode: "None" }));
        expect(pass.getProperties().has("indirectSpecular")).toBe(false);

        expect(() => pass.setProperties(new Properties({ indirectSpecular: "yes" }))).toThrow();
        expect(pass.getProperties().has("indirectSpecular")).toBe(false);

        pass.setProperties(new Properties({ indirectSpecular: true }));
        expect(pass.getProperties().get("indirectSpecular")).toBe(true);

        // Missing skyBounce edge (even when skyIndirect is connected) -> fail closed at compile().
        expect(() => pass.compile(stubCtx, makeCompileData(["vbuffer"]))).toThrow(/skyBounce/);
        expect(() => pass.compile(stubCtx, makeCompileData(["vbuffer", "skyIndirect"]))).toThrow(/skyBounce/);

        // skyLighting Off -> fail closed even when skyBounce is connected.
        pass.setProperties(new Properties({ skyLighting: "Off", indirectSpecular: true }));
        expect(() => pass.compile(stubCtx, makeCompileData(["vbuffer", "skyIndirect", "skyBounce"]))).toThrow(/sky lighting/i);

        // envSpecularOcclusion Off -> fail closed by name (occluded VNDF rays are not traced).
        pass.setProperties(new Properties({ skyLighting: "SkyVisibility", envSpecularOcclusion: "Off", indirectSpecular: true }));
        expect(() => pass.compile(stubCtx, makeCompileData(["vbuffer", "skyIndirect", "skyBounce"]))).toThrow(/envSpecularOcclusion 'Off'/);

        // Valid configuration with explicit skyBounce edge compiles cleanly.
        pass.setProperties(new Properties({ skyLighting: "SkyVisibility", envSpecularOcclusion: "On", indirectSpecular: true }));
        expect(() => pass.compile(stubCtx, makeCompileData(["vbuffer", "skyIndirect", "skyBounce"]))).not.toThrow();
    });

    it("reflects SkyVisibility.skyBounce as an optional output while keeping skyIndirect unchanged", () => {
        const pass = new SkyVisibility(stubDevice);
        const refl = pass.reflect(makeCompileData(["vbuffer"]));
        expect(refl.getField("skyIndirect")).toBeDefined();
        const bounce = refl.getField("skyBounce");
        expect(bounce).toBeDefined();
        expect(bounce?.format_).toBe(ResourceFormat.RGBA32Float);
    });
});
