/** Capture two synthetic scenes with the stock and world-space AO passes. */

import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call } from "../examples/physics-replay.mjs";

const [directory] = process.argv.slice(2);
if (!directory) throw new Error("Usage: node v2r/validation/contact-ao.mjs DIRECTORY");

const kSize = 128; // Aligned rows for RGBA32Float readback.
const kRadius = 0.6;
const kPasses = [
    { id: "G", type: "GBufferRaster" },
    { id: "Legacy", type: "SSAO", params: { radius: kRadius, noise: false } },
    { id: "Contact", type: "ContactAO", params: { radius: kRadius, samples: 64 } },
];
const kOutputs = ["G.posW", "Legacy.ao", "Contact.ao"];
const kGraph = {
    passes: kPasses,
    edges: ["G.posW -> Legacy.posW", "G.normW -> Legacy.normW", "G.vbuffer -> Contact.vbuffer"],
    outputs: kOutputs,
};
const cases = {
    slab: { origin: [2.25, 3.25, 3.7], target: [0, 0, 0], fov: 57 },
    corner: { origin: [-2.6, 2.4, 3.8], target: [0, 0, 0], fov: 51 },
};

await mkdir(directory, { recursive: true });
const device = await call("init");
const receipts = [];
for (const [name, camera] of Object.entries(cases)) {
    const scene = await readFile(join(directory, `${name}.glb`));
    await call("loadScene", `data:model/gltf-binary;base64,${scene.toString("base64")}`, null);
    await call("setCamera", camera, 1);
    const sample = () => call("run", kGraph, {
        width: kSize, height: kSize, frames: 1, warmup: 0, readback: kOutputs,
    });
    const first = await sample();
    const second = await sample();
    const bytes = Buffer.from(first.images["Contact.ao"].b64, "base64");
    const repeatBytes = Buffer.from(second.images["Contact.ao"].b64, "base64");
    if (!bytes.equals(repeatBytes)) throw new Error(`${name}: exact repeat changed the AO bytes`);
    for (const output of kOutputs) {
        const image = first.images[output];
        if (image.format !== "rgba32float" || image.w !== kSize || image.h !== kSize) {
            throw new Error(`${output}: unexpected readback layout`);
        }
        await writeFile(join(directory, `${name}-${output}.f32`), Buffer.from(image.b64, "base64"));
    }
    receipts.push({
        scene: name, width: kSize, height: kSize, radius: kRadius,
        exactRepeat: true, hash: createHash("sha256").update(bytes).digest("hex"),
        frameMs: first.msPerFrame, passMs: first.gpuPassMs,
    });
}
await writeFile(join(directory, "replay.json"), JSON.stringify({ device, receipts }, null, 2) + "\n");
