/**
 * A221 review fix B4 (written, not yet run): changing Composite/CrossFade outputFormat through setProperties after the first
 * frame recompiles the graph, so the "out" texture changes format, and the property is not overwritten by execute().
 */

import { Properties, RenderGraph, ResourceFormat, createPass, type Device } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";

const kSize = 8;

/** (Readback is skipped: the texture is half float after the update and the shared helpers read float32.) */
async function check(device: Device, type: "Composite" | "CrossFade"): Promise<void> {
    const g = new RenderGraph(device, `A221B4${type}`);
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, type, type === "CrossFade" ? { enableAutoFade: false, fadeFactor: 0.5 } : {}), "P");
    const a = new Float32Array(kSize * kSize * 4).fill(0.25);
    const b = new Float32Array(kSize * kSize * 4).fill(0.75);
    g.setInput("P.A", rgbaTexture(device, kSize, kSize, a));
    g.setInput("P.B", rgbaTexture(device, kSize, kSize, b));
    g.markOutput("P.out");

    g.execute(device.renderContext);
    expectEq(g.getOutput("P.out")!.format, ResourceFormat.RGBA32Float, `${type}: first frame format`);

    g.getPass("P")!.setProperties(new Properties({ outputFormat: "RGBA16Float" }));
    g.execute(device.renderContext);
    expectEq(g.getOutput("P.out")!.format, ResourceFormat.RGBA16Float, `${type}: format after setProperties`);
    expectEq(g.getPass("P")!.getProperties().toJSON().outputFormat, "RGBA16Float", `${type}: property kept after execute`);
}

gpuTest("A221B4.compositeOutputFormatUpdate", async ({ device }) => check(device, "Composite"));
gpuTest("A221B4.crossFadeOutputFormatUpdate", async ({ device }) => check(device, "CrossFade"));
