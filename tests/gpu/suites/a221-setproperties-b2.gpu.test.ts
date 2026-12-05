/**
 * A221 review B2: ImageLoader.setProperties after the first frame must take effect like the UI does: outputSize and
 * outputFormat recompile the graph, and a new filename reloads the image (Fixed output follows the new image size).
 * (ErrorMeasurePass reference reload shares the same code shape and is covered by the CPU test property-fix-b2.)
 */

import { Properties, RenderGraph, ResourceFormat, createPass, type Device } from "@web-falcor/falcor";
import type { ImageLoader } from "@web-falcor/render-passes";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const kImageA = "test_images/smoke_puff.png";
const kImageB = "test_images/monalisa.jpg";

async function bitmapSize(rel: string): Promise<[number, number]> {
    const bmp = await createImageBitmap(await (await fetch(`/Falcor/media/${rel}`)).blob());
    return [bmp.width, bmp.height];
}

gpuTest("A221B2.imageLoaderSetPropertiesAfterFirstFrame", async ({ device }: { device: Device }) => {
    const graph = new RenderGraph(device, "A221B2");
    const pass = createPass(device, "ImageLoader", { filename: kImageA, srgb: false }) as unknown as ImageLoader;
    graph.addPass(pass, "Img");
    graph.markOutput("Img.dst");
    await graph.init();
    graph.onResize(64, 48);
    graph.execute(device.renderContext);
    const first = graph.getOutput("Img.dst")!;
    expectEq([first.width, first.height], [64, 48], "default output size follows the graph");
    expectEq(first.format, ResourceFormat.RGBA32Float, "unknown format takes the graph default");

    // Size and format change after the first frame: recompile, new output.
    pass.setProperties(new Properties({ filename: kImageA, srgb: false, outputSize: "Half", outputFormat: "RGBA16Float" }));
    graph.execute(device.renderContext);
    const half = graph.getOutput("Img.dst")!;
    expectEq([half.width, half.height], [32, 24], "outputSize Half reaches the reflected output");
    expectEq(half.format, ResourceFormat.RGBA16Float, "outputFormat reaches the reflected output");

    // New filename + Fixed: the image is reloaded and the output takes its size.
    pass.setProperties(new Properties({ filename: kImageB, srgb: false, outputSize: "Fixed", outputFormat: "RGBA16Float" }));
    await (pass as unknown as { reloadPromise: Promise<void> }).reloadPromise;
    expectEq((pass as unknown as { lastReloadError: unknown }).lastReloadError, null, "reload succeeded");
    graph.execute(device.renderContext);
    const fixed = graph.getOutput("Img.dst")!;
    const [bw, bh] = await bitmapSize(kImageB);
    expectEq([fixed.width, fixed.height], [bw, bh], "Fixed output = the reloaded image's size");
});

// B9: a failed reload must not silently keep rendering the previous image.
gpuTest("A221B9.imageLoaderFailedReloadThrows", async ({ device }: { device: Device }) => {
    const graph = new RenderGraph(device, "A221B9");
    const pass = createPass(device, "ImageLoader", { filename: kImageA, srgb: false }) as unknown as ImageLoader;
    graph.addPass(pass, "Img");
    graph.markOutput("Img.dst");
    await graph.init();
    graph.onResize(64, 48);
    graph.execute(device.renderContext); // first good frame

    pass.setProperties(new Properties({ filename: "test_images/does_not_exist.png", srgb: false }));
    let rejected: unknown = null;
    try {
        await (pass as unknown as { reloadPromise: Promise<void> }).reloadPromise;
    } catch (e) {
        rejected = e;
    }
    expectEq(rejected !== null, true, "reloadPromise rejects after a failed reload");
    expectEq(String(rejected).includes("filename"), true, "the error names the triggering property");
    let threw = false;
    try {
        graph.execute(device.renderContext);
    } catch {
        threw = true;
    }
    expectEq(threw, true, "execute throws while the reload error is set (no stale image)");
});
