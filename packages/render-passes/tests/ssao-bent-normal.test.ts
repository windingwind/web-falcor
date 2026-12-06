import { describe, expect, it } from "vitest";
import { FieldType, Properties, ResourceFormat, type Device } from "@web-falcor/falcor";
import { SSAO } from "../src/SSAO/SSAO.js";
import { DeferredLighting } from "../src/RasterLighting/DeferredLighting.js";

const fakeDevice = {} as Device;

describe("SSAO bentNormal -> DeferredLighting ao edge (A348)", () => {
    it("declares optional RGBA32Float bentNormal output on SSAO compatible with DeferredLighting.bentNormal", () => {
        const compileData = { defaultTexDims: [64, 64] as [number, number] };
        const ssaoRefl = new SSAO(fakeDevice, new Properties()).reflect(compileData);
        const aoOut = ssaoRefl.getField("ao");
        const bentOut = ssaoRefl.getField("bentNormal");
        expect(aoOut).toBeDefined();
        expect(aoOut!.isOutput()).toBe(true);
        expect(bentOut).toBeDefined();
        expect(bentOut!.isOutput()).toBe(true);
        expect(bentOut!.isOptional()).toBe(true);
        expect(bentOut!.type_).toBe(FieldType.Texture2D);
        expect(bentOut!.format_).toBe(ResourceFormat.RGBA32Float);

        const dl = new DeferredLighting(fakeDevice, new Properties({ shadowMode: "None" }));
        const dlRefl = dl.reflect(compileData);
        const dlBent = dlRefl.getField("bentNormal");
        expect(dlBent).toBeDefined();
        expect(dlBent!.isInput()).toBe(true);
        expect(dlBent!.isOptional()).toBe(true);

        // Connecting SSAO.ao + SSAO.bentNormal compiles cleanly on DeferredLighting (SH sky path).
        const connectedResources = new (ssaoRefl.constructor as typeof ssaoRefl)();
        const aoIn = connectedResources.addInput("ao", "SSAO.ao").texture2D(64, 64).format(ResourceFormat.RGBA32Float);
        const bentIn = connectedResources.addInput("bentNormal", "SSAO.bentNormal").texture2D(64, 64).format(ResourceFormat.RGBA32Float);
        expect(aoIn.format_).toBe(ResourceFormat.RGBA32Float);
        expect(bentIn.format_).toBe(ResourceFormat.RGBA32Float);
        expect(() => dl.compile({} as never, { defaultTexDims: [64, 64], connectedResources })).not.toThrow();
    });
});
