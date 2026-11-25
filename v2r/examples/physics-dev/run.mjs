import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call, runPhysicsDemo } from "../physics-replay.mjs";
import { writePhysicsScene } from "../physics-scene.mjs";
import { templates } from "./templates.mjs";

async function sha256(path) {
    const hash = createHash("sha256");
    for await (const chunk of createReadStream(path)) hash.update(chunk);
    return hash.digest("hex");
}

async function addSpringPass(graph, step, fps, output) {
    await call("init");
    const name = "DevSpringBuffer";
    const [ts, slang] = await Promise.all([
        readFile(new URL("./DevSpringBuffer.ts", import.meta.url), "utf8"),
        readFile(new URL("./DevSpringBuffer.cs.slang", import.meta.url), "utf8"),
    ]);
    const response = await fetch(new URL("/pass", process.env.V2R_API ?? "http://127.0.0.1:8765"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, ts, slang }),
    });
    const result = await response.json();
    assert.ok(response.ok && !result.error && result.out?.renderPasses?.includes(name), JSON.stringify(result));
    const check = await call("checkPhysics", graph, { finalStep: step, fps });
    assert.equal(check.replayExact, true);
    await writeFile(join(output, "custom-check.json"), JSON.stringify(check, null, 2) + "\n");
}

const [id, output, path] = process.argv.slice(2);
if (!id || !output || !path || !Object.hasOwn(templates, id))
    throw new Error("Usage: physics-dev/run.mjs <template-id> <output-directory> <approved source GLB>");

const recipe = templates[id];
await mkdir(output, { recursive: true });
assert.equal(await sha256(path), recipe.source.sha256, "The DEV scene must match the approved NAS snapshot.");
const { props, lightScale, removeActors, customGraph, makePhysics, makeControlPhysics, ...demo } = recipe.build();
const composedPath = join(output, "scene.glb");
const sceneUrl = await writePhysicsScene(path, composedPath, props, { removeActors, lightScale });
const compositionSha256 = await sha256(composedPath);
if (customGraph) await addSpringPass(customGraph, demo.end, 60, output);

const resolved = {};
await runPhysicsDemo({
    ...demo,
    makePhysics: (n) => (resolved.target = makePhysics(n)),
    makeControlPhysics: (n) => (resolved.control = (makeControlPhysics ?? makePhysics)(n)),
    output,
    sceneUrl,
});
const { source, title, instruction, edit, checks } = recipe;
await writeFile(
    join(output, "template.json"),
    JSON.stringify(
        {
            schema: "v2r-physics-dev-template/1",
            id,
            split: "dev",
            tags: ["physical"],
            title,
            instruction,
            edit,
            checks,
            source,
            compositionSha256,
            sequence: {
                fps: 60,
                width: 512,
                height: 512,
                at: demo.at,
                sampleStep: demo.end,
                followupSteps: demo.followupSteps,
            },
            camera: demo.camera,
            cutCamera: demo.otherCamera,
            lighting: {
                sky: demo.sky,
                exposureCompensation: demo.exposureCompensation,
                lightScale,
                options: demo.lightOptions,
            },
            actorRemovalPattern: removeActors?.source,
            actions: (demo.actions ?? []).map(([pass, action, step = demo.at]) => ({ pass, step, action })),
            customPass: customGraph ? { ts: "DevSpringBuffer.ts", slang: "DevSpringBuffer.cs.slang" } : undefined,
            ...resolved,
        },
        null,
        2,
    ) + "\n",
);
