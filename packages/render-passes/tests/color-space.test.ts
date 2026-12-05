/**
 * A220 CPU contract: linear colour-space matrices (ColorSpaces.ts) and ColorSpaceConvertPass.
 *  - matrices are derived from primaries + white points and match the published ones (BT.709 -> XYZ, BT.2087 Rec.709 ->
 *    Rec.2020, Display P3, ACES Rec.709 -> ACEScg / ACES2065-1 with Bradford);
 *  - every pair round-trips, and the white of each space maps to the white of every other;
 *  - the pass declares src -> dst, validates its properties atomically and compile() rejects unusable inputs.
 * Shader results (against the CPU matrices and Blender's OCIO) are in tests/gpu/suites/colour-space.gpu.test.ts.
 */

import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, ResourceFormat, createPass, type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import "../src/index.js";
import { ColorSpace, colorSpaceMatrix, rgbToXyz, type Mat3 } from "../src/ColorSpace/ColorSpaces.js";

const kStubDevice = {} as Device;
const kCompileData: CompileData = { defaultTexDims: [64, 48] };
const spaces = [ColorSpace.Rec709, ColorSpace.Rec2020, ColorSpace.DisplayP3, ColorSpace.ACEScg, ColorSpace.ACES2065_1];

function expectClose(actual: Mat3, expected: readonly number[], tolerance: number) {
    expected.forEach((value, i) => expect(Math.abs(actual[i]! - value), `element ${i}: ${actual[i]} vs ${value}`).toBeLessThanOrEqual(tolerance));
}

describe("colour-space matrices", () => {
    it("Rec.709 -> XYZ is the BT.709 D65 matrix", () => {
        expectClose(rgbToXyz(ColorSpace.Rec709), [0.4124, 0.3576, 0.1805, 0.2126, 0.7152, 0.0722, 0.0193, 0.1192, 0.9505], 2e-4);
    });

    it("matches the published conversions from Rec.709", () => {
        // ITU-R BT.2087 (Rec.709 -> Rec.2020); Display P3 (D65, no adaptation); ACES: Bradford D65 -> ACES white.
        expectClose(colorSpaceMatrix(ColorSpace.Rec709, ColorSpace.Rec2020), [0.6274, 0.3293, 0.0433, 0.0691, 0.9195, 0.0114, 0.0164, 0.088, 0.8956], 5e-4);
        expectClose(colorSpaceMatrix(ColorSpace.Rec709, ColorSpace.DisplayP3), [0.8225, 0.1774, 0, 0.0332, 0.9669, 0, 0.0171, 0.0724, 0.9108], 5e-4);
        expectClose(colorSpaceMatrix(ColorSpace.Rec709, ColorSpace.ACEScg), [0.6131, 0.3395, 0.0474, 0.0702, 0.9164, 0.0134, 0.0206, 0.1096, 0.8698], 5e-4);
        expectClose(colorSpaceMatrix(ColorSpace.Rec709, ColorSpace.ACES2065_1), [0.4397, 0.383, 0.1773, 0.0898, 0.8134, 0.0968, 0.0175, 0.1116, 0.8707], 5e-4);
    });

    it("round-trips every pair", () => {
        for (const a of spaces) {
            for (const b of spaces) {
                const m = colorSpaceMatrix(a, b), back = colorSpaceMatrix(b, a);
                for (let r = 0; r < 3; r++) {
                    for (let c = 0; c < 3; c++) {
                        const v = back[r * 3]! * m[c]! + back[r * 3 + 1]! * m[3 + c]! + back[r * 3 + 2]! * m[6 + c]!;
                        expect(v).toBeCloseTo(r === c ? 1 : 0, 9);
                    }
                }
            }
        }
    });

    it("maps white to white in every pair, and a space to itself is the identity", () => {
        for (const a of spaces) {
            for (const b of spaces) {
                const m = colorSpaceMatrix(a, b);
                for (let r = 0; r < 3; r++) expect(m[r * 3]! + m[r * 3 + 1]! + m[r * 3 + 2]!).toBeCloseTo(1, 6);
            }
            expectClose(colorSpaceMatrix(a, a), [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-12);
        }
    });
});

describe("ColorSpaceConvertPass", () => {
    const make = (props: Record<string, unknown>) => () => createPass(kStubDevice, "ColorSpaceConvertPass", new Properties(props as never));

    it("declares src -> dst in a float format and has Rec709 -> ACEScg defaults", () => {
        const pass = createPass(kStubDevice, "ColorSpaceConvertPass", new Properties());
        const fields = pass.reflect(kCompileData).fields;
        expect(fields.filter((f) => f.isInput()).map((f) => f.name_)).toEqual(["src"]);
        const dst = fields.find((f) => f.name_ === "dst")!;
        expect([dst.isOutput(), dst.width, dst.height, dst.format_]).toEqual([true, 64, 48, ResourceFormat.RGBA16Float]);
        expect(pass.getProperties().toJSON()).toEqual({ from: "Rec709", to: "ACEScg", outputFormat: "RGBA16Float" });
    });

    it("round-trips its properties and rejects unknown, equal and non-float settings", () => {
        const props = { from: "Rec2020", to: "ACES2065_1", outputFormat: "RGBA32Float" };
        const json = createPass(kStubDevice, "ColorSpaceConvertPass", new Properties(props)).getProperties().toJSON();
        expect(json).toEqual(props);
        expect(createPass(kStubDevice, "ColorSpaceConvertPass", new Properties(json as never)).getProperties().toJSON()).toEqual(props);
        expect(make({ gamma: 2.2 })).toThrow(/gamma/);
        expect(make({ from: "ACEScg", to: "ACEScg" })).toThrow(/both ACEScg/);
        expect(make({ from: "Rec709", to: "Rec709" })).toThrow(/both Rec709/);
        expect(make({ from: "Adobe" })).toThrow();
        expect(make({ outputFormat: "RGBA8Unorm" })).toThrow(/RGBA16Float or RGBA32Float/);
        expect(make({ outputFormat: "RGBA8UnormSrgb" })).toThrow(/RGBA16Float or RGBA32Float/);
    });

    it("keeps the previous state when an update throws", () => {
        const pass = createPass(kStubDevice, "ColorSpaceConvertPass", new Properties({ from: "Rec2020", to: "DisplayP3" }));
        const before = pass.getProperties().toJSON();
        expect(() => pass.setProperties(new Properties({ to: "Rec2020" }))).toThrow(/both Rec2020/);
        expect(() => pass.setProperties(new Properties({ from: "Rec709", typo: 1 } as never))).toThrow(/typo/);
        expect(pass.getProperties().toJSON()).toEqual(before);
    });

    it("compile() requires a same-size single-layer single-sample float 2D source", () => {
        const pass = createPass(kStubDevice, "ColorSpaceConvertPass", new Properties());
        const compileWith = (configure: (f: ReturnType<RenderPassReflection["addInput"]>) => unknown) => {
            const connectedResources = new RenderPassReflection();
            configure(connectedResources.addInput("src", "connected"));
            return () => pass.compile({} as RenderContext, { defaultTexDims: [64, 48], connectedResources });
        };
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA16Float))).not.toThrow();
        expect(compileWith((f) => f.texture2D(64, 48).format(ResourceFormat.RGBA32Float))).not.toThrow();
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA8Unorm))).toThrow(/must be a single-layer single-sample float Texture2D .* RGBA8Unorm/);
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA8UnormSrgb))).toThrow(/RGBA8UnormSrgb/);
        expect(compileWith((f) => f.texture2D(32, 24).format(ResourceFormat.RGBA16Float))).toThrow(/32x24 but the output is 64x48/);
        expect(compileWith((f) => f.texture3D(4, 4, 4).format(ResourceFormat.RGBA16Float))).toThrow(/got Texture3D/);
        expect(compileWith((f) => f.texture2D(0, 0, 4, 1, 1).format(ResourceFormat.RGBA16Float))).toThrow(/samples=4/);
        expect(() => pass.compile({} as RenderContext, { defaultTexDims: [64, 48], connectedResources: new RenderPassReflection() })).not.toThrow();
    });
});
