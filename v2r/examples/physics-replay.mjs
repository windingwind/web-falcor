import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

export const kStepSeconds = 1 / 60;
export const kCamera = { origin: [2.3, 3.25, 11.8], target: [0, 1.0, 3.9], fov: 51 };
export const kOtherCamera = { origin: [-3.6, 2.82, 10.6], target: [0, 0.9, 4.3], fov: 52 };
const kColor = "Display.dst";
const kMotion = "G.mvec";
const kRay = "Ray.posW";
const kOutputs = [kColor, kMotion, kRay];

const graph = {
    passes: [
        { id: "G", type: "GBufferRaster", params: { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } },
        { id: "Ray", type: "GBufferRT" },
        { id: "Shadow", type: "CascadedShadowMap", params: { mapSize: 512 } },
        { id: "Env", type: "EnvPrefilterPass", params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
        { id: "Sky", type: "SkyVisibility", params: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "Material" } },
        { id: "Light", type: "DeferredLighting", params: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "ShadowMap" } },
        { id: "Opaque", type: "SceneColorPyramid" },
        { id: "Translucency", type: "ForwardTranslucency", params: { requirePrefiltered: true, shadowMode: "ShadowMap", skyLighting: "SkyVisibility" } },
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
        "Shadow.shadowMap -> Translucency.shadowMap", "Shadow.cascadeData -> Translucency.cascadeData",
        "G.vbuffer -> Light.vbuffer",
        "G.viewW -> Light.viewW",
        "Shadow.shadowMap -> Light.shadowMap", "Shadow.cascadeData -> Light.cascadeData",
        "Translucency.dst -> Tone.src",
        "Tone.dst -> Display.src",
    ],
    outputs: [kColor],
};

/** Builds the exact display graph used by the interactive physics demos. */
export function physicsRenderGraph({ exposureCompensation = 0, lightOptions, volume } = {}) {
    const passes = graph.passes.map((pass) => {
        if (pass.id === "Tone") return { ...pass, params: { ...pass.params, exposureCompensation } };
        if (pass.id === "Light" && lightOptions) return { ...pass, params: { ...pass.params, ...lightOptions } };
        return pass;
    });
    const edges = [...graph.edges];
    if (volume) {
        passes.push({ id: "Volume", type: "PlaceableVolume", params: { ...volume, source: "Physics" } });
        const toneInput = edges.indexOf("Translucency.dst -> Tone.src");
        edges.splice(toneInput, 1, "Translucency.dst -> Volume.color", "G.posW -> Volume.posW", "Volume.dst -> Tone.src");
    }
    return { passes, edges, outputs: [...kOutputs] };
}

export async function call(fn, ...args) {
    const api = process.env.V2R_API ?? "http://127.0.0.1:8765";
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

function pixels(result, name) {
    return Buffer.from(result.images[name].b64, "base64");
}

export function stateBytes(result, name) {
    return Buffer.from(result.physicsImages[name].b64, "base64");
}

function digest(bytes) {
    return createHash("sha256").update(bytes).digest("hex");
}

function writePreview(destination, result) {
    const { w, h, format } = result.images[kColor];
    assert.match(format, /^rgba8unorm(-srgb)?$/);
    const rgba = pixels(result, kColor);
    const packed = Buffer.alloc(w * h * 3);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const offset = y * (rgba.length / h) + x * 4;
            rgba.copy(packed, 3 * (y * w + x), offset, offset + 3);
        }
    }
    return writeFile(destination, Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`), packed]));
}

/** Compares live intervention to an untouched control at the same moment, then seeks by two other paths. */
export async function runPhysicsDemo({
    output,
    sceneUrl,
    makePhysics,
    makeControlPhysics = makePhysics,
    at,
    end,
    actions = [],
    partialActions,
    followupSteps = [],
    evaluate,
    camera = kCamera,
    otherCamera = kOtherCamera,
    sky = [0.095, 0.11, 0.13],
    exposureCompensation = 0,
    onSceneLoaded,
    lightOptions,
    volume,
}) {
    await call("init");
    const adapter = await call("adapterReport");
    const { instances, ms } = await call("loadScene", sceneUrl, sky);
    onSceneLoaded?.({ instances, ms });
    const physics = makePhysics(instances);
    const control = makeControlPhysics === makePhysics ? physics : makeControlPhysics(instances);
    if (process.env.V2R_PHYSICS_BVH) {
        physics.bvh = process.env.V2R_PHYSICS_BVH;
        control.bvh = process.env.V2R_PHYSICS_BVH;
    }
    const raw = physics.graph.outputs;
    assert.deepEqual(control.graph.outputs, raw, "controls must expose the same raw outputs");
    const render = physicsRenderGraph({ exposureCompensation, lightOptions, volume });
    const start = (spec = physics) => call("beginSeq", render, { width: 512, height: 512, physics: spec, fps: 60 });
    const frame = (step, pose = camera, read = false, cut = false) =>
        call("stepSeq", {
            physicsStep: step,
            time: step * kStepSeconds,
            camera: pose,
            cut,
            readback: read ? kOutputs : [],
            physicsReadback: read ? raw : [],
        });
    const intervene = async (events = actions) => {
        for (const [pass, action, step = at] of events) await call("physicsAction", pass, step, action);
    };
    await start(control);
    const before = await frame(end, camera, true, true);
    await call("endSeq");
    let partial;
    if (partialActions) {
        await start();
        await intervene(partialActions);
        partial = await frame(end, camera, true, true);
        await call("endSeq");
    }
    await start();
    for (let step = 0; step < at; step++) await frame(step);
    await intervene();
    const timings = [];
    for (let step = at; step < end; step++) {
        const sampled = await frame(step);
        timings.push({ prepare: sampled.physicsPrepareMs, pose: sampled.scenePoseMs, render: sampled.frameMs });
    }
    const after = await frame(end, camera, true);
    const afterCut = await frame(end, camera, true, true);
    const followups = new Map();
    for (const step of followupSteps) {
        assert.ok(step > end && !followups.has(step), "follow-ups must be unique and later than the sample");
        followups.set(step, await frame(step, camera, true, true));
    }
    await call("endSeq");

    await start();
    await intervene();
    const skipped = await frame(end, otherCamera, true, true);
    const cut = await frame(end, camera, true, true);
    await frame(4);
    const rewound = await frame(end, camera, true, true);
    for (const [step, observed] of followups) {
        const replayed = await frame(step, camera, true, true);
        for (const name of raw)
            assert.ok(
                stateBytes(observed, name).equals(stateBytes(replayed, name)),
                name + " follow-up replay mismatch",
            );
        for (const name of kOutputs)
            assert.ok(pixels(observed, name).equals(pixels(replayed, name)), name + " follow-up replay mismatch");
    }
    await call("endSeq");
    const solverCheck = volume
        ? await call("checkPhysics", physics.graph, {
            finalStep: end, fps: 1 / kStepSeconds,
            actions: actions.map(([pass, value, step = at]) => ({ pass, step, value })),
        })
        : undefined;

    for (const name of raw) {
        const sequential = stateBytes(after, name);
        for (const [operation, expected] of Object.entries({ afterCut, skipped, cut, rewound })) {
            const actual = stateBytes(expected, name);
            assert.ok(
                sequential.equals(actual),
                `${name} replay mismatch at ${operation}: ${digest(sequential)} vs ${digest(actual)}`,
            );
        }
    }
    for (const name of [kColor, kRay]) {
        for (const expected of [afterCut, cut, rewound])
            assert.ok(pixels(after, name).equals(pixels(expected, name)), name + " replay mismatch");
        if (volume && name === kRay) {
            assert.ok(pixels(before, name).equals(pixels(after, name)), "volume should preserve opaque ray hits");
        } else {
            assert.ok(!pixels(before, name).equals(pixels(after, name)), name + " must reflect the intervention");
        }
    }
    for (const expected of [cut, rewound])
        assert.ok(pixels(afterCut, kMotion).equals(pixels(expected, kMotion)), "cut motion replay mismatch");
    const motion = pixels(after, kMotion);
    const settled = pixels(afterCut, kMotion);
    assert.ok(
        settled.every((byte) => byte === 0),
        "a physics cut must write exact zero motion",
    );
    if (physics.bindings.some((binding) => binding.previous !== undefined)) {
        assert.ok(!motion.equals(settled), "geometry motion must disappear on a cut");
    }
    assert.ok(!pixels(after, kColor).equals(pixels(skipped, kColor)), "alternate camera must move the projection");
    const metrics = evaluate(before, after, followups, partial);
    const median = (name) =>
        timings.map((record) => record[name]).sort((a, b) => a - b)[Math.floor(timings.length / 2)];
    const total = timings.map(({ prepare, pose, render }) => prepare + pose + render).sort((a, b) => a - b);
    const result = {
        at,
        end,
        metrics,
        adapter,
        exactStateReplay: true,
        exactSameCameraBeautyAndRayHits: true,
        preparationMs: {
            median: median("prepare"),
            coldSeek: skipped.physicsPrepareMs,
        },
        frameTimingMs: {
            poseMedian: median("pose"),
            renderMedian: median("render"),
            totalMedian: total[Math.floor(total.length / 2)],
        },
        sha256: Object.fromEntries([
            ...raw.map((name) => [name, digest(stateBytes(after, name))]),
            ...kOutputs.map((name) => [name, digest(pixels(afterCut, name))]),
            ...Array.from(followups, ([step, sample]) => [
                ...raw.map((name) => [`step${step}/${name}`, digest(stateBytes(sample, name))]),
                ...kOutputs.map((name) => [`step${step}/${name}`, digest(pixels(sample, name))]),
            ]).flat(),
        ]),
    };
    await mkdir(output, { recursive: true });
    if (solverCheck) await writeFile(join(output, "solver-check.json"), JSON.stringify(solverCheck, null, 2) + "\n");
    await writePreview(join(output, "before.ppm"), before);
    await writePreview(join(output, "after.ppm"), after);
    if (partial) await writePreview(join(output, "partial.ppm"), partial);
    for (const [step, sample] of followups) await writePreview(join(output, `step-${step}.ppm`), sample);
    await writeFile(join(output, "result.json"), JSON.stringify(result, null, 2) + "\n");
    console.log(JSON.stringify(result, null, 2));
}
