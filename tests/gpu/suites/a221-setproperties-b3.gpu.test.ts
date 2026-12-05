/**
 * A221 review B3: AccumulatePass.setProperties after the first frame takes effect like the UI handlers:
 * outputSize recompiles the graph (half-res output), outputFormat changes the output texture format and rebuilds the kernel,
 * precisionMode rebuilds the kernel and resets accumulation.
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, type Device } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

const kSize = 8;

function constantImage(device: Device, value: number) {
    const data = new Float32Array(kSize * kSize * 4).fill(value);
    return device.createTexture2D(kSize, kSize, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
}

async function setup(device: Device, props: Record<string, string | number | boolean>) {
    const graph = new RenderGraph(device, "AccSetProps");
    const acc = createPass(device, "AccumulatePass", new Properties(props));
    graph.addPass(acc, "Acc");
    graph.markOutput("Acc.output");
    graph.setInput("Acc.input", constantImage(device, 1));
    await graph.init();
    graph.onResize(kSize, kSize);
    graph.execute(device.renderContext);
    const read = async () => new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("Acc.output")!)).buffer);
    return { graph, acc, read };
}

gpuTest("A221B3.outputSizeViaSetPropertiesRecompiles", async ({ device }) => {
    const { graph, acc } = await setup(device, {});
    expectEq(graph.getOutput("Acc.output")!.width, kSize, "full-size output before the update");
    acc.setProperties(new Properties({ outputSize: "Half" }));
    graph.setInput("Acc.input", constantImage(device, 1));
    graph.execute(device.renderContext);
    expectEq(graph.getOutput("Acc.output")!.width, kSize / 2, "half-size output after setProperties");
});

gpuTest("A221B3.outputFormatViaSetPropertiesChangesOutput", async ({ device }) => {
    const { graph, acc, read } = await setup(device, {});
    expectEq(graph.getOutput("Acc.output")!.format, ResourceFormat.RGBA32Float, "default RGBA32Float output");
    acc.setProperties(new Properties({ outputFormat: "R32Float" }));
    graph.setInput("Acc.input", constantImage(device, 1));
    graph.execute(device.renderContext);
    expectEq(graph.getOutput("Acc.output")!.format, ResourceFormat.R32Float, "R32Float output after setProperties");
    const out = await read();
    expectEq(out[0], 1, "R32Float output carries the accumulated value");
});

gpuTest("A221B3.precisionViaSetPropertiesRebuildsAndResets", async ({ device }) => {
    const { graph, acc, read } = await setup(device, {});
    // Frame 2 with a different input: Single accumulation averages 1 and 3.
    graph.setInput("Acc.input", constantImage(device, 3));
    graph.execute(device.renderContext);
    expectEq(Math.abs((await read())[0]! - 2) < 1e-5, true, "running mean of 1 and 3 is 2");

    const kernelBefore = (acc as unknown as { pass: unknown }).pass;
    acc.setProperties(new Properties({ precisionMode: "SingleCompensated" }));
    expectEq((acc as unknown as { pass: unknown }).pass, null, "kernel dropped so the new entry point is built");
    graph.setInput("Acc.input", constantImage(device, 5));
    graph.execute(device.renderContext);
    const kernelAfter = (acc as unknown as { pass: unknown }).pass;
    expectEq(kernelAfter !== null && kernelAfter !== kernelBefore, true, "a new kernel was created for the new precision");
    // reset() restarted accumulation, so the output is exactly the new input rather than a blend with the old frames.
    expectEq(Math.abs((await read())[0]! - 5) < 1e-5, true, "accumulation restarted after the precision change");
});
