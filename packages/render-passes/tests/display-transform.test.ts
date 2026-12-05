/**
 * A220 CPU contract: DisplayTransform. Declares src -> dst in the chosen format, round-trips its properties, validates them
 * atomically (reserved Rec2100PQ, sRGB-suffixed target only for the sRGB-transfer displays, Linear needs a float target, no
 * dead properties), and compile() rejects sources that would be encoded twice. Shader results are in
 * tests/gpu/suites/display-transform.gpu.test.ts.
 */

import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, ResourceFormat, createPass, type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import "../src/index.js";

const kStubDevice = {} as Device;
const kCompileData: CompileData = { defaultTexDims: [64, 48] };
const make = (props: Record<string, unknown>) => () => createPass(kStubDevice, "DisplayTransform", new Properties(props as never));

describe("DisplayTransform", () => {
    it("declares src -> dst and defaults to sRGB through the sRGB-suffixed target", () => {
        const pass = createPass(kStubDevice, "DisplayTransform", new Properties());
        const fields = pass.reflect(kCompileData).fields;
        expect(fields.filter((f) => f.isInput()).map((f) => f.name_)).toEqual(["src"]);
        const dst = fields.find((f) => f.name_ === "dst")!;
        expect([dst.isOutput(), dst.width, dst.height, dst.format_]).toEqual([true, 64, 48, ResourceFormat.RGBA8UnormSrgb]);
        expect(pass.getProperties().toJSON()).toEqual({ inputSpace: "Rec709", display: "sRGB", outputFormat: "RGBA8UnormSrgb" });
    });

    it("round-trips its properties and rejects unknown ones", () => {
        const props = { inputSpace: "ACEScg", display: "Rec2020", outputFormat: "RGB10A2Unorm" };
        const json = createPass(kStubDevice, "DisplayTransform", new Properties(props)).getProperties().toJSON();
        expect(json).toEqual(props);
        expect(createPass(kStubDevice, "DisplayTransform", new Properties(json as never)).getProperties().toJSON()).toEqual(props);
        expect(make({ referenceWhiteNits: 203 })).toThrow(/referenceWhiteNits/);
        expect(make({ gamma: 2.2 })).toThrow(/gamma/);
        expect(make({ display: "Adobe" })).toThrow();
    });

    it("rejects the reserved PQ display with a clear error", () => {
        expect(make({ display: "Rec2100PQ", outputFormat: "RGBA16Float" })).toThrow(/Rec2100PQ is reserved and not implemented/);
        expect(make({ display: "Rec2100PQ" })).toThrow(/Rec2100PQ is reserved/);
    });

    it("applies the sRGB-suffixed target only to the sRGB-transfer displays and never selects a format silently", () => {
        expect(make({ display: "DisplayP3" })).not.toThrow();
        expect(make({ display: "Rec1886" })).toThrow(/set outputFormat explicitly/);
        expect(make({ display: "Rec2020" })).toThrow(/set outputFormat explicitly/);
        expect(make({ display: "Rec1886", outputFormat: "RGBA8Unorm" })).not.toThrow();
        expect(make({ display: "Linear" })).toThrow(/set outputFormat explicitly/);
        expect(make({ display: "Linear", outputFormat: "RGBA8Unorm" })).toThrow(/needs outputFormat RGBA16Float or RGBA32Float/);
        expect(make({ display: "Linear", outputFormat: "RGBA16Float" })).not.toThrow();
        expect(make({ display: "sRGB", outputFormat: "RGBA8Unorm" })).not.toThrow(); // OETF in the shader
        expect(make({ outputFormat: "R11G11B10Float" })).toThrow(/outputFormat must be one of/);
    });

    it("keeps the previous state when an update throws, and validates the pair as a whole", () => {
        const pass = createPass(kStubDevice, "DisplayTransform", new Properties({ display: "Rec1886", outputFormat: "RGBA8Unorm" }));
        const before = pass.getProperties().toJSON();
        expect(() => pass.setProperties(new Properties({ outputFormat: "RGBA8UnormSrgb" }))).toThrow(/set outputFormat explicitly/);
        expect(() => pass.setProperties(new Properties({ display: "Rec2100PQ" }))).toThrow(/reserved/);
        expect(() => pass.setProperties(new Properties({ inputSpace: "Rec2020", typo: 1 } as never))).toThrow(/typo/);
        expect(pass.getProperties().toJSON()).toEqual(before);
        // switching display and format together is one valid update
        pass.setProperties(new Properties({ display: "sRGB", outputFormat: "RGBA8UnormSrgb" }));
        expect(pass.getProperties().toJSON()).toEqual({ inputSpace: "Rec709", display: "sRGB", outputFormat: "RGBA8UnormSrgb" });
    });

    it("compile() requires a same-size single-layer single-sample linear float 2D source", () => {
        const pass = createPass(kStubDevice, "DisplayTransform", new Properties());
        const compileWith = (configure: (f: ReturnType<RenderPassReflection["addInput"]>) => unknown) => {
            const connectedResources = new RenderPassReflection();
            configure(connectedResources.addInput("src", "connected"));
            return () => pass.compile({} as RenderContext, { defaultTexDims: [64, 48], connectedResources });
        };
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA16Float))).not.toThrow();
        expect(compileWith((f) => f.texture2D(64, 48).format(ResourceFormat.RGBA32Float))).not.toThrow();
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA8UnormSrgb))).toThrow(/encoded twice.*RGBA8UnormSrgb/);
        expect(compileWith((f) => f.texture2D(0, 0).format(ResourceFormat.RGBA8Unorm))).toThrow(/RGBA8Unorm/);
        expect(compileWith((f) => f.texture2D(32, 24).format(ResourceFormat.RGBA16Float))).toThrow(/32x24 but the output is 64x48/);
        expect(compileWith((f) => f.texture3D(4, 4, 4).format(ResourceFormat.RGBA16Float))).toThrow(/got Texture3D/);
        expect(compileWith((f) => f.texture2D(0, 0, 4, 1, 1).format(ResourceFormat.RGBA16Float))).toThrow(/samples=4/);
    });
});
