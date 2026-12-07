/** Runs a baffle intervention against the real V2R driver and checks raw replay equality. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { particleSceneUrl } from "./particle-baffle-scene.mjs";

const [output, backgroundPath, solver] = process.argv.slice(2);
if (solver !== undefined && solver !== "xpbd") throw new Error("Unknown particle solver.");
const background = backgroundPath ? await readFile(backgroundPath) : undefined;
const kStepSeconds = 1 / 60;
const kCourtyardZ = 5.8;
const zOffset = background ? kCourtyardZ : 0;
const kBaffle = { center: [0, 0.39, zOffset], halfExtent: [0.09, 0.66, 0.69] };
const kMove = { step: 20, center: [0, 0.39, zOffset + 1.73] };
const kEndStep = 36;
const kCamera = background
    ? { origin: [2.3, 3.65, 11.8], target: [0, 0.65, 3.4], fov: 52 }
    : { origin: [1.6, 2.5, 6.8], target: [0, 0.1, 0], fov: 43 };
const kOtherCamera = background
    ? { origin: [-3.6, 2.82, 10.6], target: [0, 0.57, 4.1], fov: 54 }
    : { origin: [-2.9, 2.3, 6.3], target: [0, 0.1, 0], fov: 46 };
const kSize = 512;
const kRecordOutput = "Physics.records";
const kColorOutput = "Display.dst";
const kReadbacks = [kRecordOutput, kColorOutput];
const kGraph = {
    ir: "v2r-graph/0",
    passes: [
        { id: "G", type: "GBufferRaster", params: { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } },
        { id: "Env", type: "EnvPrefilterPass", params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
        { id: "Sky", type: "SkyVisibility", params: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "Material" } },
        { id: "Light", type: "DeferredLighting", params: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "RayTraced" } },
        { id: "Opaque", type: "SceneColorPyramid" },
        { id: "Translucency", type: "ForwardTranslucency", params: { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
        {
            id: "Physics",
            type: "WorldParticlePhysics",
            params: {
                count: 4096,
                seed: 7429,
                stepSeconds: kStepSeconds,
                origin: [-1.85, 0.39, zOffset],
                velocity: [4.6, 1.0, 0],
                gravity: [0, -4.0, 0],
                baffleCenter: kBaffle.center,
                ...(solver === "xpbd" && { xpbdContact: true, friction: 0.2 }),
                baffleHalfExtent: kBaffle.halfExtent,
            },
        },
        {
            id: "Draw",
            type: "ParticleEmitterBindings",
            params: {
                size: 0.042,
                sizeEnd: 0.042,
                colour: [0.06, 0.52, 1],
                colourEnd: [0.06, 0.52, 1],
                brightness: 0.31,
                fadeIn: 0,
                fadeOut: 0,
            },
        },
        { id: "Merge", type: "DepthComposite", params: { alphaMode: "additive" } },
        { id: "Tone", type: "ToneMapper", params: { autoExposure: false, operator: "Aces", agxMode: "BlenderOCIO", outputFormat: "RGBA32Float" } },
        { id: "Display", type: "DisplayTransform", params: { display: "sRGB" } },
    ],
    edges: [
        "G.vbuffer -> Sky.vbuffer", "G.viewW -> Sky.viewW", "Sky.skyIndirect -> Light.skyIndirect",
        "Env.envPrefiltered -> Sky.envPrefiltered", "Env.envIrradianceSH -> Sky.envIrradianceSH",
        "Env.envPrefiltered -> Light.envPrefiltered", "Env.envIrradianceSH -> Light.envIrradianceSH",
        "Env.envPrefiltered -> Translucency.envPrefiltered", "Env.envIrradianceSH -> Translucency.envIrradianceSH",
        "Light.color -> Opaque.color", "Opaque.pyramid -> Translucency.color",
        "G.depth -> Translucency.depth", "Sky.skyIndirect -> Translucency.skyIndirect",
        "G.vbuffer -> Light.vbuffer",
        "G.viewW -> Light.viewW",
        "Physics.records -> Draw.records",
        "G.posW -> Draw.posW",
        "G.posW -> Merge.posW",
        "Translucency.dst -> Merge.src",
        "Draw.color -> Merge.layer",
        "Draw.depth -> Merge.layerDepth",
        "Merge.dst -> Tone.src",
        "Tone.dst -> Display.src",
    ],
    outputs: kReadbacks,
};

const api = process.env.V2R_API ?? "http://127.0.0.1:8765";

async function call(fn, ...args) {
    const response = await fetch(new URL("/call", api), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fn, args }),
    });
    const result = await response.json();
    if (!response.ok || result.error || result.out?.ok === false || result.out?.errors?.length) {
        throw new Error(fn + ": " + JSON.stringify(result));
    }
    return result.out;
}

async function start(move) {
    await call("loadScene", particleSceneUrl(kBaffle, move, kStepSeconds, kEndStep, background), [0.075, 0.09, 0.11]);
    await call("beginSeq", kGraph, { width: kSize, height: kSize, fps: 60 });
}

async function frame(step, camera, cut = false, readback = []) {
    return call("stepSeq", { physicsStep: step, time: step * kStepSeconds, camera, cut, readback, state: ["Physics"] });
}

function bytes(result, name) {
    return Buffer.from(result.images[name].b64, "base64");
}

function bouncedParticles(result) {
    const records = bytes(result, kRecordOutput);
    assert.equal(records.length % 64, 0);
    let bounced = 0;
    for (let offset = 0; offset < records.length; offset += 64) {
        if (records.readFloatLE(offset + 48) < 0) bounced++;
    }
    return bounced;
}

async function savePreview(filename, result) {
    const { w, h, format } = result.images[kColorOutput];
    assert.match(format, /^rgba8unorm(-srgb)?$/);
    const source = bytes(result, kColorOutput);
    const rowBytes = source.length / h;
    const rgb = Buffer.alloc(w * h * 3);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const start = y * rowBytes + x * 4;
            source.copy(rgb, (y * w + x) * 3, start, start + 3);
        }
    }
    await writeFile(join(output, filename), Buffer.concat([Buffer.from("P6\n" + w + " " + h + "\n255\n"), rgb]));
}

await call("init");
const adapter = await call("adapterReport");
await start(null);
const control = await frame(kEndStep, kCamera, false, kReadbacks);
await call("endSeq");

await start(kMove);
for (let step = 0; step < kMove.step; step++) await frame(step, kCamera);
await call("movePhysicsBaffle", "Physics", kMove.step, kMove.center);
const action = await frame(kMove.step, kCamera);
assert.deepEqual(action.state.Physics.baffleCenter, kMove.center);
for (let step = kMove.step + 1; step < kEndStep; step++) await frame(step, kCamera);
const changed = await frame(kEndStep, kCamera, false, kReadbacks);
await call("endSeq");

await start(kMove);
await call("movePhysicsBaffle", "Physics", kMove.step, kMove.center);
const skipped = await frame(kEndStep, kOtherCamera, false, kReadbacks);
assert.deepEqual(bytes(skipped, kRecordOutput), bytes(changed, kRecordOutput));
assert.notDeepEqual(bytes(skipped, kColorOutput), bytes(changed, kColorOutput));
const cut = await frame(kEndStep, kCamera, true, kReadbacks);
await frame(6, kCamera);
const rewind = await frame(kEndStep, kCamera, false, kReadbacks);
await call("endSeq");

for (const replay of [cut, rewind]) {
    for (const name of kReadbacks) assert.deepEqual(bytes(replay, name), bytes(changed, name));
}
const blocked = bouncedParticles(control);
const moved = bouncedParticles(changed);
assert.ok(blocked > 0 && moved < blocked, "moving the box must change the particle trajectories");
const result = {
    actionStep: kMove.step,
    comparisonStep: kEndStep,
    particles: 4096,
    bounced: { stationaryBaffle: blocked, movedBaffle: moved },
    exactStateReplay: true,
    exactImageAtSameCamera: true,
    adapter,
    sha256: {
        state: createHash("sha256").update(bytes(changed, kRecordOutput)).digest("hex"),
        image: createHash("sha256").update(bytes(changed, kColorOutput)).digest("hex"),
    },
};
if (output) {
    await mkdir(output, { recursive: true });
    await savePreview("stationary.ppm", control);
    await savePreview("moved.ppm", changed);
    await writeFile(join(output, "result.json"), JSON.stringify(result, null, 2) + "\n");
}
console.log(JSON.stringify(result, null, 2));
