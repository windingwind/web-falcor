/** Exercise the shared lighting RPC and render IR against a generated glTF scene. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { call } from "../examples/physics-replay.mjs";

const [asset, output] = process.argv.slice(2);
if (!asset || !output) throw new Error("Usage: node scene-light-replay.mjs ASSET.glb RECEIPT.json");
const source = await readFile(asset);
const url = `data:model/gltf-binary;base64,${source.toString("base64")}`;
const outputs = ["Light.diffuse", "G.posW", "G.mvec", "Translucency.dst"];
const graph = {
    passes: [
        { id: "G", type: "GBufferRaster", params: { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } },
        { id: "Env", type: "EnvPrefilterPass", params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
        { id: "Sky", type: "SkyVisibility", params: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "LambertGGX" } },
        { id: "Light", type: "DeferredLighting", params: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "RayTraced", brdf: "LambertGGX" } },
        { id: "Opaque", type: "SceneColorPyramid" },
        { id: "Translucency", type: "ForwardTranslucency", params: { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
    ],
    edges: ["G.vbuffer -> Sky.vbuffer", "G.viewW -> Sky.viewW", "Sky.skyIndirect -> Light.skyIndirect",
        "Env.envPrefiltered -> Sky.envPrefiltered", "Env.envIrradianceSH -> Sky.envIrradianceSH",
        "Env.envPrefiltered -> Light.envPrefiltered", "Env.envIrradianceSH -> Light.envIrradianceSH",
        "Env.envPrefiltered -> Translucency.envPrefiltered", "Env.envIrradianceSH -> Translucency.envIrradianceSH",
        "G.vbuffer -> Light.vbuffer", "G.viewW -> Light.viewW",
        "Light.color -> Opaque.color", "Opaque.pyramid -> Translucency.color",
        "G.depth -> Translucency.depth", "Sky.skyIndirect -> Translucency.skyIndirect"],
    outputs,
};
const camera = { origin: [2.25, 3.25, 3.7], target: [0, 0, 0], fov: 57 };
const size = { width: 96, height: 96 };
const render = async (lighting) => {
    const ir = lighting === undefined ? graph : { ...graph, lighting };
    return (await call("run", ir, { ...size, frames: 1, warmup: 0, readback: outputs })).images;
};
const lightOutput = (images) => images["Light.diffuse"].b64;
const sha = (encoded) => createHash("sha256").update(Buffer.from(encoded, "base64")).digest("hex");
const add = (id, spec) => ({ op: "add_light", light: { id, intensity: 8, ...spec } });
const set = (id, patch) => ({ op: "set_light", light_id: id, patch });
const enable = (id, enabled) => ({ op: "enable_light", light_id: id, enabled });
const remove = (id) => ({ op: "remove_light", light_id: id });
const list = async (lighting) => (await call("listLights", { lighting })).lights;
const types = {
    point: { position: [0.4, 2, 0.25] },
    spot: { position: [0.4, 2, 0.25], direction: [0, -1, 0], innerConeDeg: 20, outerConeDeg: 35 },
    directional: { direction: [0, -1, 0] },
    sun: { direction: [0, -1, 0] },
    rectangle: { position: [0.4, 2, 0.25], direction: [0, -1, 0], up: [0, 0, 1], size: [1.8, 1.2] },
    disc: { position: [0.4, 2, 0.25], direction: [0, -1, 0], up: [0, 0, 1], radius: 0.7 },
    sphere: { position: [0.4, 2, 0.25], radius: 0.45 },
};
if (!process.env.V2R_READY_DEVICE) await call("init");
await call("loadScene", url, null);
await call("setCamera", camera, 1);
const baseline = await list([]);
assert.ok(baseline.some(({ id }) => id === "env:world"));
const empty = lightOutput(await render());
assert.equal(lightOutput(await render([])), empty);
const hashes = {};
for (const [type, spec] of Object.entries(types)) {
    const id = `user:${type}`;
    const added = [add(id, { type, ...spec })];
    const listed = await list(added);
    assert.equal(listed.find((light) => light.id === id)?.type, type);
    const actual = lightOutput(await render(added));
    assert.notEqual(actual, empty, type);
    assert.equal(lightOutput(await render([...added, enable(id, false)])), empty, type);
    assert.equal(lightOutput(await render([...added, remove(id)])), empty, type);
    assert.equal(actual, lightOutput(await render(added)), type);
    assert.equal(lightOutput(await render()), empty, type);
    hashes[type] = sha(actual);
}
const pointId = "user:point";
const point = [add(pointId, { type: "point", ...types.point })];
assert.equal(lightOutput(await render([...point, set(pointId, { range: 0.01 })])), empty);
const shadowed = lightOutput(await render(point));
const unshadowed = lightOutput(await render([...point, set(pointId, { castShadow: false })]));
assert.notEqual(shadowed, unshadowed);
assert.notEqual(shadowed, lightOutput(await render([...point, set(pointId, { position: [-1, 2, 1] })])));
const converted = await list([...point, set(pointId, { type: "spot", ...types.spot, colorTemperatureK: 3200 })]);
assert.equal(converted.find(({ id }) => id === pointId).colorTemperatureK, 3200);
await assert.rejects(list([...point, add(pointId, { type: "point", ...types.point })]), /duplicate ID/);
await assert.rejects(list([...point, remove(pointId), ...point]), /duplicate ID/);
await assert.rejects(list([...point, set(pointId, { type: "spot", direction: [0, -1, 0] })]), /required/);
await assert.rejects(list([...point, set(pointId, {})]), /patch cannot be empty/);
const world = [set("env:world", { color: [0.2, 0.45, 0.8], rotationDeg: [0, 30, 0], enabled: true })];
assert.notEqual(lightOutput(await render(world)), empty);
assert.equal(lightOutput(await render([...world, enable("env:world", false)])), empty);
assert.deepEqual(await list([]), baseline);

await call("beginSeq", { ...graph, lighting: point }, size);
const frame = async (frameIndex, cut) =>
    (await call("stepSeq", { camera, frameIndex, time: frameIndex / 24, cut, readback: outputs })).images;
const first = await frame(0, true);
await assert.rejects(call("beginSeq", { ...graph, lighting: [remove("user:missing")] }, size), /unknown light ID/);
assert.deepEqual(await list([]), baseline);
assert.equal(lightOutput(await frame(8, true)), lightOutput(first));
assert.equal(lightOutput(await render()), empty);
assert.equal(lightOutput(await frame(2, true)), lightOutput(first));
await call("endSeq");
assert.equal(lightOutput(await render()), empty);
await call("loadScene", url, null);
await call("setCamera", camera, 1);
assert.equal(lightOutput(await render(point)), shadowed);
await writeFile(output, JSON.stringify({ hashes, shadowed: sha(shadowed), unshadowed: sha(unshadowed) }, null, 2) + "\n");
