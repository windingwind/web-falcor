import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { physicsRenderGraph } from "../physics-replay.mjs";

const kSpringName = "DevSpringBuffer";
const kSpringTs = "DevSpringBuffer.ts";
const kSpringSlang = "DevSpringBuffer.cs.slang";

export async function readSpringSource() {
    const [ts, slang] = await Promise.all(
        [kSpringTs, kSpringSlang].map((name) => readFile(new URL(name, import.meta.url))),
    );
    return { name: kSpringName, tsFile: kSpringTs, slangFile: kSpringSlang, ts, slang };
}

/** Adds the compatible harness fields to an authored DEV template. */
export async function exportDevTemplate(template, output, springSource) {
    assert.equal(template.schema, "v2r-physics-dev-template/1");
    assert.equal(template.split, "dev");
    for (const variant of [template.control, template.target]) {
        assert.ok(variant.bvh === "gpu" || variant.bvh === "cpu", "An explicit BVH mode is required.");
    }
    const physicsReadback = template.target.graph.outputs;
    assert.deepEqual(template.control.graph.outputs, physicsReadback);
    const renderGraph = physicsRenderGraph({
        exposureCompensation: template.lighting.exposureCompensation,
        lightOptions: template.lighting.options,
        volume: template.lighting.volume,
    });
    const { sampleStep, followupSteps = [], fps } = template.sequence;
    const stepSeconds = 1 / fps;
    const sample = (physicsStep, camera, read = true, cut = true) => ({
        physicsStep,
        time: physicsStep * stepSeconds,
        camera,
        cut,
        readback: read ? renderGraph.outputs : [],
        physicsReadback: read ? physicsReadback : [],
    });
    const samples = [
        sample(0, template.camera, false),
        sample(sampleStep - 1, template.camera, false),
        sample(sampleStep, template.camera, true, false),
        sample(sampleStep, template.camera),
        sample(sampleStep, template.cutCamera),
        sample(sampleStep, template.camera),
        sample(4, template.camera, false),
        sample(sampleStep, template.camera),
        ...followupSteps.map((step) => sample(step, template.camera)),
    ];
    const exported = { ...template, renderGraph, sequence: { ...template.sequence, samples } };
    if (template.customPass) {
        const { name, ts, slang } = springSource ?? (await readSpringSource());
        assert.equal(template.customPass.ts, kSpringTs);
        assert.equal(template.customPass.slang, kSpringSlang);
        const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
        await Promise.all([writeFile(join(output, kSpringTs), ts), writeFile(join(output, kSpringSlang), slang)]);
        exported.customPass = { ...template.customPass, name, tsSha256: digest(ts), slangSha256: digest(slang) };
    }
    await writeFile(join(output, "template.json"), JSON.stringify(exported, null, 2) + "\n");
}
