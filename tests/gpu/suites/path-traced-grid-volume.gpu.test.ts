/**
 * PathTracer grid-volume transport (PathTracedGridVolume.slang, docs/path-traced-grid-volumes-design.md).
 *  - volumeFreeSceneUnchanged: a scene without grid volumes renders the same bits as on the engine before grid
 *    volumes were traced (hash recorded on that engine, see kVolumeFreeSceneHash).
 */

import { RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { makeScene, read } from "./stylize-helpers.js";

const kImageSize = 128;

/** FNV-1a over the bit patterns of a float array. */
function fnv1a(values: Float32Array): string {
    const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
    let hash = 0x811c9dc5;
    for (const word of words) {
        for (let shift = 0; shift < 32; shift += 8) {
            hash ^= (word >>> shift) & 0xff;
            hash = Math.imul(hash, 0x01000193) >>> 0;
        }
    }
    return hash.toString(16).padStart(8, "0");
}

/** VBufferRT -> PathTracer at a fixed seed; returns the colour of the last of `frames` frames. */
async function renderPathTracer(device: Device, scene: Scene, properties: Record<string, unknown>, frames = 1): Promise<Float32Array> {
    const graph = new RenderGraph(device, "PathTracedGridVolume");
    graph.onResize(kImageSize, kImageSize);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "V");
    graph.addPass(createPass(device, "PathTracer", { fixedSeed: 1, ...properties }), "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    graph.markOutput("PT.color");
    graph.setScene(scene);
    for (let frame = 0; frame < frames; frame++) graph.execute(device.renderContext);
    return read(device, graph.getOutput("PT.color")!);
}

// FNV-1a of the PathTracer colour of the volume-free stylize test scene (floor, two boxes, directional light, sky),
// 4 spp, 3 bounces, seed 1; recorded on the engine before grid volumes were traced (commit PENDING, run PENDING).
const kVolumeFreeSceneHash = "PENDING";

gpuTest("PathTracedGridVolume.volumeFreeSceneUnchanged", async ({ device }) => {
    const scene = makeScene(device, [0.3, 0.4, 0.6]);
    const color = await renderPathTracer(device, scene, { samplesPerPixel: 4, maxSurfaceBounces: 3 });
    const hash = fnv1a(color);
    let lit = 0;
    for (let i = 0; i < color.length; i += 4) if (color[i]! > 0) lit++;
    console.error(`# volume-free PathTracer hash ${hash}, ${lit} lit pixels`);
    expectEq(lit > kImageSize * kImageSize * 0.9, true, "the scene renders");
    expectEq(hash, kVolumeFreeSceneHash, "a scene without grid volumes renders the same bits as before");
    scene.destroy();
});
