import { describe, expect, it } from "vitest";
import { Properties, RenderGraph, ResourceFormat, createPass, registerRenderPass, type Device } from "@web-falcor/falcor";
import { MaskBlend } from "../src/index.js";

const device = {} as Device;

describe("MaskBlend", () => {
    it("registers three required inputs and an HDR output through the package entry point", () => {
        const pass = createPass(device, "MaskBlend");
        expect(pass).toBeInstanceOf(MaskBlend);
        const reflection = pass.reflect({ defaultTexDims: [32, 24] });
        expect(reflection.fields.filter((field) => field.isInput() && !field.isOptional()).map((field) => field.name_))
            .toEqual(["a", "b", "mask"]);
        expect(reflection.getField("dst")).toMatchObject({
            width: 32, height: 24, format_: ResourceFormat.RGBA32Float,
        });
        expect(pass.getProperties().toJSON()).toEqual({ mode: "Mix", feather: 0, invert: false });
    });

    it("updates atomically and exports the live properties", () => {
        const pass = createPass(device, "MaskBlend", { feather: 0.5 });
        pass.setProperties(new Properties({ mode: "Multiply", invert: true }));
        const settings = { mode: "Multiply", feather: 0.5, invert: true };
        expect(pass.getProperties().toJSON()).toEqual(settings);
        expect(createPass(device, "MaskBlend", pass.getProperties()).getProperties().toJSON()).toEqual(settings);

        const graph = new RenderGraph(device, "MaskBlendTest");
        graph.addPass(pass, "Blend");
        expect(graph.exportScript()).toContain(`createPass("MaskBlend", {"mode": "Multiply", "feather": 0.5, "invert": True})`);
        expect(() => pass.setProperties(new Properties({ mode: "Add", invret: false }))).toThrow(/unknown property 'invret'/);
        expect(pass.getProperties().toJSON()).toEqual(settings);
    });

    it("keeps the native recipe contract after loading the RPI plugin", async () => {
        await import("../../../v2r/plugins_npr/MaskBlend.js");

        const settings = { mode: "Multiply", feather: 2, invert: true };
        const native = createPass(device, "MaskBlend", settings);
        const legacy = createPass(device, "RPIMaskBlend", { mask: "ao", threshold: 0.25, softness: 0.2 });
        const inputNames = (pass: typeof native) => pass.reflect({ defaultTexDims: [32, 24] })
            .fields.filter((field) => field.isInput()).map((field) => field.name_);
        expect(inputNames(native)).toEqual(["a", "b", "mask"]);
        expect(native.getProperties().toJSON()).toEqual(settings);
        expect(() => registerRenderPass("MaskBlend", () => legacy)).toThrow(/cannot be replaced/);
        expect(createPass(device, "MaskBlend", settings)).toBeInstanceOf(MaskBlend);
        expect(inputNames(legacy)).toEqual(["a", "b", "ao"]);
        expect(legacy.getProperties().toJSON()).toEqual({ mask: "ao", threshold: 0.25, softness: 0.2 });
    });

    it.each([
        [{ strength: 1 }, /unknown property 'strength'/],
        [{ mode: "Screen" }, /property 'mode'/],
        [{ mode: 0 }, /property 'mode'/],
        [{ feather: -1 }, /property 'feather'/],
        [{ feather: 9 }, /property 'feather'/],
        [{ feather: NaN }, /property 'feather'/],
        [{ invert: 1 }, /property 'invert'/],
    ] as const)("rejects invalid properties %j", (properties, error) => {
        expect(() => createPass(device, "MaskBlend", properties)).toThrow(error);
    });
});
