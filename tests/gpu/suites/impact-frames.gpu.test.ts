/** Impact windows and silhouette coverage are checked against exact pixel values. */
import { Properties, RenderGraph } from "@web-falcor/falcor";
import { ImpactFrames } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

gpuTest("ImpactFrames.eventWindowAndWhiteFlash", async ({ device }) => {
    const width = 13,
        height = 9;
    const data = Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 3 ? 0.37 : (index % 11) / 16));
    const source = rgbaTexture(device, width, height, data);
    const pass = new ImpactFrames(device, new Properties({ eventFrame: 6, durationFrames: 2 }));
    const graph = new RenderGraph(device, "ImpactWindow");
    graph.onResize(width, height);
    graph.addPass(pass, "Impact");
    graph.setInput("Impact.src", source);
    graph.markOutput("Impact.dst");
    for (const frame of [0, 5, 8, 20]) {
        pass.setProperties(new Properties({ frameIndex: frame }));
        graph.execute(device.renderContext);
        expectEq(bitwiseEqual(await read(device, graph.getOutput("Impact.dst")!), data), true, "outside event copies all source bits");
    }
    pass.setProperties(new Properties({ frameIndex: 7 }));
    graph.execute(device.renderContext);
    const flash = await read(device, graph.getOutput("Impact.dst")!);
    for (let index = 0; index < flash.length; index++)
        expectEq(flash[index], index % 4 === 3 ? data[index] : 1, "white RGB, preserved alpha");
    pass.setProperties(new Properties({ intensity: 0 }));
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Impact.dst")!), data), true, "zero strength is identity inside the event");
});

gpuTest("ImpactFrames.geometrySilhouetteAndAtomicControls", async ({ device }) => {
    const width = 13,
        height = 9;
    const sourceData = new Float32Array(width * height * 4).fill(0.25);
    const coverage = Float32Array.from({ length: width * height * 4 }, (_, index) =>
        index % 4 === 3 && Math.floor(index / 4) % width < 6 ? 1 : 0,
    );
    const pass = new ImpactFrames(device, new Properties({ mode: "BlackOnWhite" }));
    const graph = new RenderGraph(device, "ImpactSilhouette");
    graph.onResize(width, height);
    graph.addPass(pass, "Impact");
    graph.setInput("Impact.src", rgbaTexture(device, width, height, sourceData));
    graph.setInput("Impact.posW", rgbaTexture(device, width, height, coverage));
    graph.markOutput("Impact.dst");
    graph.execute(device.renderContext);
    const result = await read(device, graph.getOutput("Impact.dst")!);
    for (let index = 0; index < result.length; index++) {
        const expected = index % 4 === 3 ? 0.25 : Math.floor(index / 4) % width < 6 ? 0 : 1;
        expectEq(result[index], expected, "coverage creates a flat silhouette");
    }
    let rejected = false;
    try {
        pass.setProperties(new Properties({ intensity: 0, mode: "invalid" }));
    } catch {
        rejected = true;
    }
    expectEq(rejected, true, "invalid mode rejected");
    expectEq(pass.getProperties().get("intensity", 0), 1, "a rejected update changes nothing");
    const matte = Float32Array.from(coverage, (_value, index) => (index % 4 === 0 && Math.floor(index / 4) % width >= 6 ? 1 : 0));
    graph.setInput("Impact.mask", rgbaTexture(device, width, height, matte));
    graph.execute(device.renderContext);
    const masked = await read(device, graph.getOutput("Impact.dst")!);
    expectEq(masked[0], 1, "explicit matte overrides full-scene position coverage");
    expectEq(masked[12 * 4], 0, "matte selects the intended foreground");
});
