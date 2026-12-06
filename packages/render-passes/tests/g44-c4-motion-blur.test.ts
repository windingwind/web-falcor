import { describe, expect, it } from "vitest";
import { FieldType, Properties, ResourceFormat, type Device } from "@web-falcor/falcor";
import { GBufferRaster } from "../src/GBuffer/GBufferRaster.js";
import { GBufferRT } from "../src/GBuffer/GBufferRT.js";
import { MotionBlur } from "../src/MotionBlur/MotionBlur.js";

const fakeDevice = {} as Device;

describe("G44 viewDepth output & C4 MotionBlur contract (A349)", () => {
    it("declares optional R32Float viewDepth output on GBufferRaster and GBufferRT and optional viewDepth input on MotionBlur", () => {
        const compileData = { defaultTexDims: [64, 64] as [number, number] };
        for (const pass of [
            new GBufferRaster(fakeDevice, new Properties()),
            new GBufferRT(fakeDevice, new Properties()),
        ]) {
            const vd = pass.reflect(compileData).getField("viewDepth");
            expect(vd).toBeDefined();
            expect(vd!.isOutput()).toBe(true);
            expect(vd!.isOptional()).toBe(true);
            expect(vd!.type_).toBe(FieldType.Texture2D);
            expect(vd!.format_).toBe(ResourceFormat.R32Float);
        }

        const mbRefl = new MotionBlur(fakeDevice, new Properties()).reflect(compileData);
        const mbVd = mbRefl.getField("viewDepth");
        expect(mbVd).toBeDefined();
        expect(mbVd!.isInput()).toBe(true);
        expect(mbVd!.isOptional()).toBe(true);
    });
});
