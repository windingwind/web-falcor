/** Light leaks preserve alpha, respect event boundaries and replay explicit time. */
import { Properties, RenderGraph } from "@web-falcor/falcor";
import { FilmLightLeak } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

gpuTest("FilmLightLeak.identityEdgeAndReplay", async ({ device }) => {
    const width = 65,
        height = 33;
    const data = Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 3 ? 0.4 : 0.1));
    const pass = new FilmLightLeak(device, new Properties({ startTime: 1, duration: 2, seed: 17 }));
    const graph = new RenderGraph(device, "LeakReplay");
    graph.onResize(width, height);
    graph.addPass(pass, "Leak");
    graph.setInput("Leak.src", rgbaTexture(device, width, height, data));
    graph.markOutput("Leak.dst");
    for (const time of [0, 1, 3, 4]) {
        pass.setProperties(new Properties({ time }));
        graph.execute(device.renderContext);
        expectEq(bitwiseEqual(await read(device, graph.getOutput("Leak.dst")!), data), true, "outside envelope is exact identity");
    }
    pass.setProperties(new Properties({ time: 2 }));
    graph.execute(device.renderContext);
    const target = await read(device, graph.getOutput("Leak.dst")!);
    let left = 0,
        right = 0;
    for (let pixel = 0; pixel < width * height; pixel++) {
        expectEq(target[pixel * 4 + 3], data[pixel * 4 + 3], "alpha preserved");
        if (pixel % width < width / 4) left += target[pixel * 4]!;
        if (pixel % width > (width * 3) / 4) right += target[pixel * 4]!;
    }
    expectEq(left > right * 1.5, true, "light enters from the requested edge");
    for (const time of [2.8, 1.2, 2]) {
        pass.setProperties(new Properties({ time }));
        graph.execute(device.renderContext);
    }
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Leak.dst")!), target), true, "time reordering leaves no history");
    pass.setProperties(new Properties({ seed: 19 }));
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Leak.dst")!), target), false, "seed changes the light shape");
});
