import { Properties, RenderGraph, ResourceFormat, createPass } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
import { bitwiseEqual, log, makeScene, readAll, readOut, runGraph } from "./stylize-helpers.js";

gpuTest("MaskBlend.coverageAndModes", async ({ device }) => {
    const coverage = [-1, 0, 0.25, 1, 2];
    const a = [2, -2, 0.25, 0.5];
    const b = [4, -4, 0.5, 1];
    const width = coverage.length;
    const graph = new RenderGraph(device, "MaskBlendCoverage");
    const blend = createPass(device, "MaskBlend");
    graph.addPass(blend, "Blend");
    graph.markOutput("Blend.dst");
    const texA = device.createTexture2D(width, 1, ResourceFormat.RGBA32Float, 1, 1,
        new Float32Array(coverage.flatMap(() => a)));
    const texB = device.createTexture2D(width, 1, ResourceFormat.RGBA32Float, 1, 1,
        new Float32Array(coverage.flatMap(() => b)));
    const mask = device.createTexture2D(width, 1, ResourceFormat.R32Float, 1, 1, new Float32Array(coverage));
    graph.setInput("Blend.a", texA);
    graph.setInput("Blend.b", texB);
    graph.setInput("Blend.mask", mask);

    const modes = [
        ["Mix", b],
        ["Add", [6, -6, 0.75, 1]],
        ["Multiply", [8, 8, 0.125, 1]],
    ] as const;
    for (const [mode, target] of modes) {
        blend.setProperties(new Properties({ mode }));
        graph.execute(device.renderContext);
        expectEq(graph.getOutput("Blend.dst")!.width, width, "output takes size from a");
        const output = await readOut(device, graph, "Blend.dst");
        for (let x = 0; x < width; ++x) {
            const factor = Math.min(1, Math.max(0, coverage[x]!));
            for (let channel = 0; channel < 4; ++channel) {
                const expected = a[channel]! * (1 - factor) + target[channel]! * factor;
                expectEq(output[x * 4 + channel], expected, `${mode} pixel ${x} channel ${channel}`);
            }
        }
    }

    blend.setProperties(new Properties({ mode: "Mix", feather: 1.5, invert: true }));
    graph.execute(device.renderContext);
    const output = await readOut(device, graph, "Blend.dst");
    // Radius 1.5: weights [0.5, 1, 1, 1, 0.5], with clamped sample coordinates.
    const expectedCoverage = [0.03125, 0.1875, 0.4375, 0.6875, 0.90625];
    for (let x = 0; x < width; ++x) {
        expectClose(output[x * 4]!, 4 - 2 * expectedCoverage[x]!, 1e-6, `feather + invert at x=${x}`);
    }

    graph.setInput("Blend.mask", texB);
    graph.compile(device.renderContext); // RGBA masks also use red.
    graph.setInput("Blend.mask", device.createTexture2D(1, 1, ResourceFormat.R32Float, 1, 1, new Float32Array([1])));
    let sizeError = "";
    try {
        graph.compile(device.renderContext);
    } catch (error) {
        sizeError = String(error);
    }
    expectEq(sizeError.includes("'mask' must have the same size as 'a'"), true, sizeError);
});

gpuTest("MaskBlend.DEVSubjectFocus", async ({ device }) => {
    await import("../../../v2r/plugins_npr/MaskBlend.js");
    const graph = await runGraph(device, makeScene(device), [
        ["StyleAovs", "Style"],
        ["WorldRevealMask", "Subject", { radius: 100, idMode: "only", ids: [1], idChannel: 1, edgeWidth: 0 }],
        ["GaussianBlur", "Blur", { kernelWidth: 9, sigma: 3 }],
        ["MaskBlend", "Focus"],
    ], [
        ["G.vbuffer", "Style.vbuffer"], ["G.posW", "Subject.posW"], ["Style.ids", "Subject.ids"],
        ["G.diffuseOpacity", "Subject.a"], ["G.diffuseOpacity", "Subject.b"],
        ["G.diffuseOpacity", "Blur.src"],
        ["Blur.dst", "Focus.a"], ["G.diffuseOpacity", "Focus.b"], ["Subject.mask", "Focus.mask"],
    ], ["Blur.dst", "G.diffuseOpacity", "Subject.mask", "Style.ids", "Focus.dst"]);
    const [before, sharp, mask, ids, after] = await readAll(device, graph,
        ["Blur.dst", "G.diffuseOpacity", "Subject.mask", "Style.ids", "Focus.dst"]);
    let subject = 0;
    let subjectChanged = 0;
    let backgroundChanged = 0;
    for (let i = 0; i < after!.length; i += 4) {
        const selected = ids![i + 3] === 1 && ids![i + 1] === 1;
        expectEq(mask![i], selected ? 1 : 0, `coverage for pixel ${i / 4}`);
        const reference = selected ? sharp! : before!;
        let different = false;
        for (let channel = 0; channel < 4; ++channel) {
            const offset = i + channel;
            expectEq(after![offset], reference[offset], `composite at component ${offset}`);
            different ||= before![offset] !== after![offset];
        }
        if (selected) {
            ++subject;
            if (different) ++subjectChanged;
        } else if (different) ++backgroundChanged;
    }

    graph.getPass("Focus")!.setProperties(new Properties({ feather: 2 }));
    graph.execute(device.renderContext);
    const feathered = await readOut(device, graph, "Focus.dst");
    expectEq(bitwiseEqual(feathered, after!), false, "live feather update softens the boundary");
    log(`DEV subject focus: ${subject} subject pixels, ${subjectChanged} changed vs full-frame blur, ${backgroundChanged} background pixels changed`);
    expectEq(subject > 100 && subjectChanged > 100, true, "visible subject and sharpness recovery");
    expectEq(backgroundChanged, 0, "blurred background preserved");
});
