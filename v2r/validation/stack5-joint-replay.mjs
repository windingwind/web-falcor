/** Capture one joint replay for the stack/5 driver gates, using a generated scene. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { call, physicsRenderGraph } from "../examples/physics-replay.mjs";

const [fixture, destination, mode = "joint"] = process.argv.slice(2);
assert.ok(fixture && destination && ["joint", "renderer"].includes(mode),
    "Usage: node stack5-joint-replay.mjs FIXTURE.glb RECEIPT.json [joint|renderer]");
const joint = mode === "joint";

const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
const asset = await readFile(fixture);
const camera = { origin: [2.25, 3.25, 3.7], target: [0, 0.45, 0], fov: 57, projectionShift: [0.1, 0] };
const otherCamera = { ...camera, origin: [-2.25, 3.25, 3.7] };
const light = {
    id: "user:joint-panel", type: "rectangle", name: "Overhead panel",
    position: [0.4, 2.5, 0.25], direction: [0, -1, 0], up: [0, 0, 1], size: [1.8, 1.2], intensity: 4,
};
const graph = physicsRenderGraph({
    lightOptions: { shadowMode: "RayTraced", areaLightGrid: 16 },
    volume: joint ? { lightType: "Scene", steps: 48, shadowSteps: 4, densityScale: 20, ambient: [0.1, 0.1, 0.1] } : undefined,
});
graph.passes.push({ id: "Contact", type: "ContactAO" }, { id: "Sensor", type: "SensorAOV" });
graph.edges.push("G.vbuffer -> Contact.vbuffer", "G.vbuffer -> Sensor.vbuffer", "G.posW -> Sensor.posW");
graph.outputs = [
    "Display.dst", ...(joint ? ["Volume.dst"] : []), "Light.color", "Light.diffuse", "Contact.ao", "G.mvec",
    "Sensor.viewDepth", "Sensor.rayDistance", "Sensor.instanceId", "Sensor.materialId",
];
const solverOutputs = joint ? ["Smoke.cells", "Smoke.domain"] : [];
const physics = {
    graph: {
        passes: [{
            id: "Smoke", type: "SmokeFireGrid", params: {
                width: 16, height: 20, depth: 16, low: [0.6, 0.02, 0.02], cellSize: 0.06,
                source: [1.02, 0.22, 0.46], radius: 0.135, sourceVelocity: [0, 0.5, 0],
                smokeRate: 4, heatRate: 300, pressureIterations: 12,
            },
        }],
        edges: [],
        outputs: solverOutputs,
    },
    bindings: [],
    renderBindings: [{ output: solverOutputs[0], input: "Volume.cells" }, { output: solverOutputs[1], input: "Volume.domain" }],
};
const shape = { width: 128, height: 128, fps: 60, ...(joint && { physics }) };
const action = ["Smoke", 6, { kind: "wind", velocity: [0.7, 0, 0] }];
const end = 16;
if (!process.env.V2R_READY_DEVICE) await call("init");
const adapter = await call("adapterReport");
const catalog = await call("catalog");
await call("loadScene", `data:model/gltf-binary;base64,${asset.toString("base64")}`, null);
graph.lighting = [{ op: "add_light", light }];
const materials = await call("listMaterials");
const floor = materials.find(({ name }) => name === "Floor");
assert.ok(floor?.metalRough);
const materialEdits = [{ index: floor.index, baseColor: [0.5, 0.6, 0.7, 1], roughness: 0.65 }];
await call("setMaterials", materialEdits);
const commands = [];
const frames = {};
const events = [];
let epoch;
async function start() {
    ({ epoch } = await call("beginSeq", graph, shape));
    commands.push({ op: "beginSeq" });
    if (joint) {
        await call("physicsAction", ...action);
        commands.push({ op: "physicsAction", args: action });
    }
}
async function frame(step, pose, cut, label) {
    const args = {
        ...(joint && { physicsStep: step }), frameIndex: step, time: step / shape.fps, camera: pose,
        cut, readback: label ? graph.outputs : [], physicsReadback: label ? solverOutputs : [],
    };
    commands.push({ op: "stepSeq", args, ...(label && { label }) });
    const result = await call("stepSeq", args);
    if (cut) {
        assert.equal(result.epoch, epoch + 1, "cut must advance the history epoch");
        epoch = result.epoch;
    }
    events.push({ command: commands.length - 1, epoch, ...(label && { label }) });
    const { images, physicsImages } = result;
    if (!label) return;
    const channels = {};
    for (const [collection, names] of [[images, graph.outputs], [physicsImages, solverOutputs]]) {
        for (const name of names) {
            const { b64, ...metadata } = collection[name];
            const bytes = Buffer.from(b64, "base64");
            assert.ok(bytes.length > 0, name);
            channels[name] = { ...metadata, byteCount: bytes.length, sha256: hash(bytes) };
            if (name === "G.mvec") {
                assert.equal(bytes.every((byte) => byte === 0), cut, label + " motion history");
            }
        }
    }
    frames[label] = channels;
}
async function stop() {
    await call("endSeq");
    commands.push({ op: "endSeq" });
}

for (const label of ["sequential", "exactRepeat"]) {
    await start();
    for (let step = 0; step < end - 1; step++) await frame(step, camera, step === 0);
    await frame(end - 1, otherCamera, false, label === "sequential" ? "moving" : "movingRepeat");
    await frame(end, camera, true, label);
    await stop();
}
await start();
await frame(end, otherCamera, true, "skipOtherCamera");
await frame(end, camera, true, "cutAfterSkip");
await frame(4, camera, true);
await frame(end, camera, true, "skipAfterRewind");
await stop();
assert.deepEqual(frames.movingRepeat, frames.moving, "moving repeat");
for (const label of ["exactRepeat", "cutAfterSkip", "skipAfterRewind"]) {
    assert.deepEqual(frames[label], frames.sequential, label);
}
for (const name of solverOutputs) assert.deepEqual(frames.skipOtherCamera[name], frames.sequential[name], name);
assert.notEqual(frames.skipOtherCamera["Display.dst"].sha256, frames.sequential["Display.dst"].sha256);
if (joint) assert.notEqual(frames.sequential["Volume.dst"].sha256, frames.sequential["Light.color"].sha256);

const setup = { mode, graph, shape, materialEdits };
const fixtureSha256 = hash(asset);
const commandSha256 = hash(JSON.stringify({ setup, commands }));
await writeFile(destination, JSON.stringify({ fixtureSha256, commandSha256, adapter, catalog, setup, commands, events, frames }, null, 2) + "\n");
