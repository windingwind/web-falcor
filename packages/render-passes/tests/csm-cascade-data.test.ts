import { describe, expect, it } from "vitest";
import {
    FieldType,
    Properties,
    RenderPassReflection,
    float4x4,
    type Device,
} from "@web-falcor/falcor";
import {
    CascadedShadowMap,
    kCascadeDataBytes,
    kCascadeDataField,
    kDefaultBlendFraction,
    packCascadeData,
    unpackCascadeData,
    type CascadedShadowMapData,
} from "../src/RasterLighting/CascadedShadowMap.js";
import { DeferredLighting } from "../src/RasterLighting/DeferredLighting.js";
import { StyleShade } from "../src/Stylize/StyleShade.js";
import { VisibilityService } from "../src/RasterLighting/VisibilityService.js";

const fakeDevice = {} as Device;

describe("CascadedShadowMap cascadeData structured buffer", () => {
    it("packs and unpacks active cascade data with exact values", () => {
        const m0 = new float4x4();
        const m1 = new float4x4();
        for (let i = 0; i < 16; i++) {
            m0.data[i] = i * 0.25 + 1;
            m1.data[i] = -i * 0.5 + 2;
        }
        const input: CascadedShadowMapData = {
            lightIndex: 2,
            cascadeCount: 2,
            size: 1024,
            viewProj: [m0, m1],
            splits: [8.5, 42.25],
            texelWorld: [0.015625, 0.0625],
            depthRange: [20, 80],
        };
        const packed = packCascadeData(input);
        expect(packed.byteLength).toBe(kCascadeDataBytes);
        expect(kCascadeDataBytes).toBe(320);

        const got = unpackCascadeData(packed);
        expect(got).not.toBeNull();
        expect(got!.lightIndex).toBe(2);
        expect(got!.cascadeCount).toBe(2);
        expect(got!.size).toBe(1024);
        expect(got!.splits).toEqual([8.5, 42.25]);
        expect(got!.texelWorld).toEqual([0.015625, 0.0625]);
        expect(got!.depthRange[0]).toBeCloseTo(20, 5);
        expect(got!.depthRange[1]).toBeCloseTo(80, 5);
        expect([...got!.viewProj[0]!.data]).toEqual([...m0.data]);
        expect([...got!.viewProj[1]!.data]).toEqual([...m1.data]);
    });

    it("packs null as an inactive header (lightIndex = -1, cascadeCount = 0)", () => {
        const packed = packCascadeData(null);
        expect(packed.byteLength).toBe(kCascadeDataBytes);
        const view = new DataView(packed);
        expect(view.getInt32(0, true)).toBe(-1);
        expect(view.getUint32(4, true)).toBe(0);
        expect(unpackCascadeData(packed)).toBeNull();
    });

    it("declares optional 320 B rawBuffer output on CSM and optional inputs on consumers", () => {
        const compileData = { defaultTexDims: [64, 64] as [number, number] };

        const csmOut = new CascadedShadowMap(fakeDevice, new Properties()).reflect(compileData).getField(kCascadeDataField);
        expect(csmOut).toBeDefined();
        expect(csmOut!.isOutput()).toBe(true);
        expect(csmOut!.isOptional()).toBe(true);
        expect(csmOut!.type_).toBe(FieldType.RawBuffer);
        expect(csmOut!.width).toBe(kCascadeDataBytes);

        for (const pass of [
            new DeferredLighting(fakeDevice, new Properties()),
            new StyleShade(fakeDevice, new Properties()),
        ]) {
            const inp = pass.reflect(compileData).getField(kCascadeDataField);
            expect(inp).toBeDefined();
            expect(inp!.isInput()).toBe(true);
            expect(inp!.isOptional()).toBe(true);
            expect(inp!.type_).toBe(FieldType.RawBuffer);
            expect(inp!.width).toBe(kCascadeDataBytes);
        }

        const visRefl = new RenderPassReflection();
        VisibilityService.addInputs(visRefl);
        const visInp = visRefl.getField(kCascadeDataField);
        expect(visInp).toBeDefined();
        expect(visInp!.isInput()).toBe(true);
        expect(visInp!.isOptional()).toBe(true);
        expect(visInp!.width).toBe(kCascadeDataBytes);
    });
    it("carries blendFraction in the header w word (data default 0, pass default 0.1) and validates the property", () => {
        const m = new float4x4();
        const base: CascadedShadowMapData = {
            lightIndex: 0, cascadeCount: 2, size: 512, viewProj: [m, m], splits: [4, 9], texelWorld: [0.01, 0.02], depthRange: [10, 20],
        };
        expect(unpackCascadeData(packCascadeData(base))!.blendFraction).toBe(0);
        expect(unpackCascadeData(packCascadeData({ ...base, blendFraction: 0.25 }))!.blendFraction).toBe(0.25);
        // Header words 0..2 are unchanged by the new field.
        const view = new DataView(packCascadeData({ ...base, blendFraction: 0.25 }));
        expect([view.getInt32(0, true), view.getUint32(4, true), view.getUint32(8, true)]).toEqual([0, 2, 512]);

        const pass = new CascadedShadowMap(fakeDevice, new Properties({}));
        expect(pass.getProperties().toJSON()).toMatchObject({ blendFraction: kDefaultBlendFraction });
        expect(kDefaultBlendFraction).toBe(0.1);
        pass.setProperties(new Properties({ blendFraction: 0.3 }));
        expect(pass.getProperties().toJSON()).toMatchObject({ blendFraction: 0.3 });
        for (const bad of [-0.1, 0.51, Number.NaN, "0.2"]) {
            expect(() => pass.setProperties(new Properties({ blendFraction: bad as number }))).toThrow(/blendFraction/);
        }
        expect(pass.getProperties().toJSON()).toMatchObject({ blendFraction: 0.3 });
    });
});
