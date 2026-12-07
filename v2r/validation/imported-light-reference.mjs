/** Compare the direct light contribution with a separately sampled ray-traced reference. */
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call } from "../examples/physics-replay.mjs";

const [out, recipe] = process.argv.slice(2);
if (!out || !recipe) throw new Error("Usage: node imported-light-reference.mjs OUTPUT_DIR SCENE_RECIPE.json");
const config = JSON.parse(await readFile(recipe, "utf8"));
const size = { width: 96, height: 96 };
const gbuffer = { id: "G", type: "GBufferRaster", params: { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } };
const deferred = {
    passes: [gbuffer,
        { id: "Env", type: "EnvPrefilterPass", params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
        { id: "Sky", type: "SkyVisibility", params: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "Material" } },
        { id: "Light", type: "DeferredLighting", params: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "RayTraced" } },
        { id: "Opaque", type: "SceneColorPyramid" },
        { id: "Translucency", type: "ForwardTranslucency", params: { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
        { id: "Tone", type: "ToneMapper", params: { operator: "Aces", agxMode: "BlenderOCIO", autoExposure: false, exposureCompensation: -4, outputFormat: "RGBA32Float" } },
        { id: "Display", type: "DisplayTransform", params: { display: "sRGB" } }],
    edges: ["G.vbuffer -> Sky.vbuffer", "G.viewW -> Sky.viewW", "Sky.skyIndirect -> Light.skyIndirect",
        "Env.envPrefiltered -> Sky.envPrefiltered", "Env.envIrradianceSH -> Sky.envIrradianceSH",
        "Env.envPrefiltered -> Light.envPrefiltered", "Env.envIrradianceSH -> Light.envIrradianceSH",
        "Env.envPrefiltered -> Translucency.envPrefiltered", "Env.envIrradianceSH -> Translucency.envIrradianceSH",
        "G.vbuffer -> Light.vbuffer", "G.viewW -> Light.viewW",
        "Light.color -> Opaque.color", "Opaque.pyramid -> Translucency.color",
        "G.depth -> Translucency.depth", "Sky.skyIndirect -> Translucency.skyIndirect",
        "Translucency.dst -> Tone.src", "Tone.dst -> Display.src"],
    outputs: ["Light.color", "Display.dst"],
};
const reference = {
    passes: [gbuffer, { id: "Trace", type: "MinimalPathTracer", params: { maxBounces: 0, computeDirect: true } },
        { id: "Average", type: "AccumulatePass" }],
    edges: ["G.vbuffer -> Trace.vbuffer", "G.viewW -> Trace.viewW", "Trace.color -> Average.input"],
    outputs: ["Average.output"],
};
const lightAnchor = config.lightPosition ?? config.area?.position ?? [0.1, 2.3, 1.1];
const orientation = { position: lightAnchor, direction: [0, -1, 0] };
const name = `/validation-scenes/${config.key}.glb`;
if (!process.env.V2R_READY_DEVICE) await call("init");
await call("loadScene", name, config.sky);
await call("setCamera", config.camera, 1);
await mkdir(out, { recursive: true });
const { lights } = await call("listLights", {});
const baseline = lights.filter(({ enabled }) => enabled).map(({ id }) =>
    ({ op: "enable_light", light_id: id, enabled: false }));
const light = (type, fields) => ({ op: "add_light", light: { type, id: `user:${type}`, intensity: 120, ...fields } });
const probes = {
    point: light("point", { position: lightAnchor }),
    spot: light("spot", { ...orientation, innerConeDeg: 25, outerConeDeg: 55 }),
    directional: light("directional", { direction: [0.15, -1, 0.1] }),
    sun: light("sun", { direction: [0.15, -1, 0.1], angularDiameterDeg: 3 }),
    rectangle: light("rectangle", { ...orientation, up: [0, 0, 1], size: [1.35, 0.8] }),
    disc: light("disc", { ...orientation, up: [0, 0, 1], radius: 0.55 }),
    sphere: light("sphere", { position: lightAnchor, radius: 0.32 }),
};

async function render(graph, lighting, frames, label) {
    const { images } = await call("run", { ...graph, lighting }, { ...size, frames, warmup: 0, readback: graph.outputs });
    for (const [port, image] of Object.entries(images)) {
        await writeFile(join(out, `${label}-${port}.bin`), Buffer.from(image.b64, "base64"));
    }
    return images[graph.outputs[0]].b64;
}
const off = await render(deferred, baseline, 1, "all-off");
await render(reference, baseline, 31, "all-off");
await render(deferred, [], 1, "imported");
const first = lights.find(({ id, enabled }) => id.startsWith("scene:") && enabled);
if (first) {
    await render(deferred, [{ op: "enable_light", light_id: first.id, enabled: false }], 1, "one-off");
}
for (const type of config.lightTypes ?? Object.keys(probes)) {
    const edit = probes[type];
    const program = [...baseline, edit];
    const first = await render(deferred, program, 1, type);
    assert.notEqual(first, off, `${type} should illuminate the scene`);
    await render(reference, program, 31, type);
}
if (!config.lightTypes || config.lightTypes.includes("point")) {
    const moved = { op: "set_light", light_id: "user:point", patch: { position: [lightAnchor[0] - 1, lightAnchor[1], lightAnchor[2]] } };
    const actual = await render(deferred, [...baseline, probes.point, moved], 1, "point-moved");
    assert.notEqual(actual, (await readFile(join(out, "point-Light.color.bin"))).toString("base64"));
}
const repeatType = (config.lightTypes ?? ["rectangle"]).at(-1);
const repeat = await render(deferred, [...baseline, probes[repeatType]], 1, repeatType + "-repeat");
assert.equal(repeat, (await readFile(join(out, `${repeatType}-Light.color.bin`))).toString("base64"));
await writeFile(join(out, "scene.json"), JSON.stringify({ config, size, lights, probes }, null, 2) + "\n");
