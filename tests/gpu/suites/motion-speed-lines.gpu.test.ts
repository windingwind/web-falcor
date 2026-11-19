/** Explicit-frame seeded lines must leave the centre clear and replay exactly. */
import { Properties, RenderGraph } from "@web-falcor/falcor";
import { MotionSpeedLines } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

gpuTest("MotionSpeedLines.radialEnvelopeAndReplay", async ({ device }) => {
    const width = 129,
        height = 97;
    const data = Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 3 ? 0.31 : 0.05));
    const pass = new MotionSpeedLines(device, new Properties({ eventFrame: 6, seed: 17, lineCount: 40, innerRadius: 0.2 }));
    const graph = new RenderGraph(device, "SpeedReplay");
    graph.onResize(width, height);
    graph.addPass(pass, "Lines");
    graph.setInput("Lines.src", rgbaTexture(device, width, height, data));
    graph.markOutput("Lines.dst");
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Lines.dst")!), data), true, "before event is identity");
    pass.setProperties(new Properties({ frameIndex: 6 }));
    graph.execute(device.renderContext);
    const target = await read(device, graph.getOutput("Lines.dst")!);
    const centerPixel = (48 * width + 64) * 4;
    expectEq(target[centerPixel], data[centerPixel], "focal centre is untouched");
    expectEq(
        target.some((value, index) => index % 4 !== 3 && value > 0.2),
        true,
        "visible rays occur outside the centre",
    );
    expectEq(
        target.every((value, index) => index % 4 !== 3 || value === data[index]),
        true,
        "alpha is retained",
    );
    for (const frameIndex of [8, 40, 7, 6]) {
        pass.setProperties(new Properties({ frameIndex }));
        graph.execute(device.renderContext);
    }
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Lines.dst")!), target), true, "reordered frames reproduce the target");
    pass.setProperties(new Properties({ seed: 18 }));
    graph.execute(device.renderContext);
    expectEq(bitwiseEqual(await read(device, graph.getOutput("Lines.dst")!), target), false, "line selection varies with seed");
});

gpuTest("MotionSpeedLines.directionalMotionInput", async ({ device }) => {
    const width = 65,
        height = 65;
    const source = rgbaTexture(device, width, height, new Float32Array(width * height * 4).fill(0.1));
    const motionX = rgbaTexture(
        device,
        width,
        height,
        Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 0 ? 0.1 : 0)),
    );
    const motionY = rgbaTexture(
        device,
        width,
        height,
        Float32Array.from({ length: width * height * 4 }, (_, index) => (index % 4 === 1 ? 0.1 : 0)),
    );
    const pass = new MotionSpeedLines(device, new Properties({ mode: "Directional", lineCount: 12, seed: 3 }));
    const graph = new RenderGraph(device, "SpeedDirection");
    graph.onResize(width, height);
    graph.addPass(pass, "Lines");
    graph.setInput("Lines.src", source);
    graph.setInput("Lines.motion", motionX);
    graph.markOutput("Lines.dst");
    graph.execute(device.renderContext);
    const horizontal = await read(device, graph.getOutput("Lines.dst")!);
    graph.setInput("Lines.motion", motionY);
    graph.execute(device.renderContext);
    const vertical = await read(device, graph.getOutput("Lines.dst")!);
    expectEq(bitwiseEqual(horizontal, vertical), false, "UV motion vectors steer directional streaks");
    pass.setProperties(new Properties({ intensity: 0 }));
    graph.execute(device.renderContext);
    expectEq(
        (await read(device, graph.getOutput("Lines.dst")!)).every((value) => Math.abs(value - 0.1) < 1e-7),
        true,
        "live zero intensity restores source",
    );
});
