/** Scatter is tested by an impulse's spread, channel energy and uniform fields. */
import { Properties, RenderGraph, type Device } from "@web-falcor/falcor";
import { FilmHalation } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

/** Independent input fixture: a constant or isolated HDR point, never an effect reference. */
function makeGraph(
    device: Device,
    data: Float32Array,
    width: number,
    height: number,
    properties: Properties,
): { graph: RenderGraph; pass: FilmHalation } {
    const pass = new FilmHalation(device, properties);
    const graph = new RenderGraph(device, "HalationFixture");
    graph.onResize(width, height);
    graph.addPass(pass, "Halo");
    graph.setInput("Halo.src", rgbaTexture(device, width, height, data));
    graph.markOutput("Halo.dst");
    return { graph, pass };
}

gpuTest("FilmHalation.impulseSpreadAndEnergy", async ({ device }) => {
    const width = 65,
        height = 65;
    const data = Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 3 ? 0.7 : 0));
    const center = (32 * width + 32) * 4;
    data[center] = data[center + 1] = data[center + 2] = 8;
    const { graph } = makeGraph(device, data, width, height, new Properties({ radiusPixels: 2, threshold: 1, strength: 0.5 }));
    graph.execute(device.renderContext);
    const result = await read(device, graph.getOutput("Halo.dst")!);
    const beside = center + 4;
    expectEq(
        result[beside]! > result[beside + 1]! && result[beside + 1]! > result[beside + 2]!,
        true,
        "warm energy reaches neighbouring pixels",
    );
    expectEq(result[center]! < data[center]!, true, "the source core donates energy");
    for (let channel = 0; channel < 3; channel++) {
        let sum = 0;
        for (let pixel = 0; pixel < width * height; pixel++) sum += result[pixel * 4 + channel]!;
        expectEq(Math.abs(sum - 8) < 2e-4, true, "interior impulse energy is redistributed, not added");
    }
    expectEq(
        result.every((value, index) => index % 4 !== 3 || value === data[index]),
        true,
        "alpha is unchanged",
    );
});

gpuTest("FilmHalation.identityUniformAndLiveUpdate", async ({ device }) => {
    const width = 13,
        height = 9;
    const data = Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 3 ? 0.4 : 5));
    const { graph, pass } = makeGraph(device, data, width, height, new Properties({ strength: 0 }));
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Halo.dst")!), data), true, "zero strength copies exactly");
    pass.setProperties(new Properties({ strength: 1, radiusPixels: 3 }));
    graph.execute(device.renderContext);
    expectEq(
        (await read(device, graph.getOutput("Halo.dst")!)).every((value, index) => Math.abs(value - data[index]!) < 2e-5),
        true,
        "uniform HDR field is a fixed point",
    );
    pass.setProperties(new Properties({ threshold: 6 }));
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Halo.dst")!), data), true, "below-threshold field is untouched");
    pass.setProperties(new Properties({ threshold: 0 }));
    graph.setInput("Halo.mask", rgbaTexture(device, width, height, new Float32Array(width * height * 4)));
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Halo.dst")!), data), true, "empty extraction mask is identity");
});

gpuTest("FilmHalation.resizeAndColdReplay", async ({ device }) => {
    const width = 17;
    const height = 11;
    const data = Float32Array.from({ length: width * height * 4 }, (_, index) => {
        if (index % 4 === 3) return 0.8;
        return Math.floor(index / 4) % 7 === 0 ? 4 : 0.1;
    });
    const properties = new Properties({ strength: 0.7, radiusPixels: 1.5, threshold: 1 });
    const cold = makeGraph(device, data, width, height, properties);
    cold.graph.execute(device.renderContext);
    const target = await read(device, cold.graph.getOutput("Halo.dst")!);
    const reused = makeGraph(device, new Float32Array(9 * 7 * 4).fill(8), 9, 7, properties);
    reused.graph.execute(device.renderContext);
    // A new extent must allocate fresh graph scratch; every texel is overwritten.
    reused.graph.onResize(width, height);
    reused.graph.setInput("Halo.src", rgbaTexture(device, width, height, data));
    reused.graph.execute(device.renderContext);
    expectEq(
        bitwiseEqual(await read(device, reused.graph.getOutput("Halo.dst")!), target),
        true,
        "resized reused graph equals cold output",
    );
    let rejected = false;
    try {
        reused.pass.setProperties(new Properties({ strength: 0.1, radiusPixels: 100 }));
    } catch {
        rejected = true;
    }
    expectEq(rejected, true, "invalid radius is rejected");
    reused.graph.execute(device.renderContext);
    expectEq(
        bitwiseEqual(await read(device, reused.graph.getOutput("Halo.dst")!), target),
        true,
        "rejected update retains the complete prior state",
    );
});
