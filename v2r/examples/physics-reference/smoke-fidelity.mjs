/** Visual comparison in the same two DEV rooms and camera views as the original volume previews. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { smokeTemplates } from "../physics-dev/smoke-templates.mjs";
import { runPhysicsDemo } from "../physics-replay.mjs";
import { writePhysicsScene } from "../physics-scene.mjs";

const [id, mode, output, path] = process.argv.slice(2);
const sources = JSON.parse(await readFile(new URL("../physics-dev/scenes.json", import.meta.url)));
const cases = smokeTemplates(sources, { fidelity: mode === "fine" });
if (!output || !path || !Object.hasOwn(cases, id) || !["original", "fine"].includes(mode))
    throw new Error("Usage: smoke-fidelity.mjs <bistro-plume-wind|replica-burner-cutoff> <original|fine> OUTPUT DEV_SCENE");
const recipe = cases[id];
const hash = createHash("sha256");
for await (const chunk of createReadStream(path)) hash.update(chunk);
assert.equal(hash.digest("hex"), recipe.source.sha256, "The background must match the approved DEV scene.");
const { props, lightScale, removeActors, ...demo } = recipe.build();
const sceneUrl = await writePhysicsScene(path, join(output, "scene.glb"), props, { lightScale, removeActors });
await runPhysicsDemo({ ...demo, output, sceneUrl });
