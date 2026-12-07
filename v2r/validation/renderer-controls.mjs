/** Capture finite emitter, material, camera and sensor controls on a synthetic GLB fixture. */
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call } from "../examples/physics-replay.mjs";

const [directory, grid = "16"] = process.argv.slice(2);
if (!directory) throw new Error("Usage: node v2r/validation/renderer-controls.mjs DIRECTORY [AREA_LIGHT_GRID]");

const kSize = 128;
const kPerspective = { origin: [2.25, 3.25, 3.7], target: [0, 0, 0], fov: 57 };
const outputs = [
    "G.posW", "G.diffuseOpacity", "Sensor.viewDepth", "Sensor.rayDistance",
    "Sensor.instanceId", "Sensor.materialId", "Light.diffuse", "Translucency.dst",
];
const graph = {
    passes: [
        { id: "G", type: "GBufferRaster", params: { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } },
        { id: "Sensor", type: "SensorAOV" },
        { id: "Env", type: "EnvPrefilterPass", params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
        { id: "Sky", type: "SkyVisibility", params: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "LambertGGX" } },
        { id: "Light", type: "DeferredLighting", params: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "RayTraced", brdf: "LambertGGX", areaLightGrid: Number(grid) } },
        { id: "Opaque", type: "SceneColorPyramid" },
        { id: "Translucency", type: "ForwardTranslucency", params: { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
    ],
    edges: [
        "G.vbuffer -> Sensor.vbuffer", "G.posW -> Sensor.posW",
        "G.vbuffer -> Sky.vbuffer", "G.viewW -> Sky.viewW", "Sky.skyIndirect -> Light.skyIndirect",
        "Env.envPrefiltered -> Sky.envPrefiltered", "Env.envIrradianceSH -> Sky.envIrradianceSH",
        "Env.envPrefiltered -> Light.envPrefiltered", "Env.envIrradianceSH -> Light.envIrradianceSH",
        "Env.envPrefiltered -> Translucency.envPrefiltered", "Env.envIrradianceSH -> Translucency.envIrradianceSH",
        "G.vbuffer -> Light.vbuffer", "G.viewW -> Light.viewW",
        "Light.color -> Opaque.color", "Opaque.pyramid -> Translucency.color",
        "G.depth -> Translucency.depth", "Sky.skyIndirect -> Translucency.skyIndirect",
    ],
    outputs,
};
const tint = [0.18, 0.52, 0.83, 1];
const rect = { name: "Panel", position: [0.4, 2.0, 0.25], normal: [0, -1, 0], up: [0, 0, 1], radiance: [4, 4, 4] };

const device = await call("init");
const asset = await readFile(join(directory, "material.glb"));
await call("loadScene", `data:model/gltf-binary;base64,${asset.toString("base64")}`, null);
await call("setCamera", kPerspective, 1);
const materials = await call("listMaterials");
const selected = materials.find((entry) => entry.name === "Floor");
assert.ok(selected?.metalRough);

const capture = async (label) => {
    const result = await call("run", graph, { width: kSize, height: kSize, frames: 1, warmup: 0, readback: outputs });
    for (const name of outputs) {
        const image = result.images[name];
        assert.equal(image.w, kSize);
        assert.equal(image.h, kSize);
        assert.equal(image.format, name.endsWith("Id") ? "r32uint" :
            name.startsWith("Sensor.") ? "r32float" : "rgba32float");
        await writeFile(join(directory, `${label}-${name}.bin`), Buffer.from(image.b64, "base64"));
    }
    return result.images;
};

await call("setAreaLights", [{ ...rect, size: [0.12, 0.12] }]);
await capture("small-panel");
await call("setAreaLights", [{ ...rect, size: [1.8, 1.2] }]);
const before = await capture("wide-panel");
await call("setMaterials", [{ index: selected.index, baseColor: tint, metallic: 0.1, roughness: 0.64 }]);
const edited = await call("listMaterials");
assert.deepEqual(edited[selected.index].baseColor.map((value) => Number(value.toFixed(2))), tint);
await capture("material-change");
await call("setMaterials", []);
assert.deepEqual(await call("listMaterials"), materials);
const restored = await capture("material-restored");
for (const name of outputs) assert.equal(restored[name].b64, before[name].b64, name);

await call("setCamera", { ...kPerspective, projectionShift: [0.25, 0], focalDistance: 4.2, apertureRadius: 0.008 }, 1);
await capture("camera-shift");
await call("setCamera", { ...kPerspective, depthRange: [0.1, 1] }, 1);
await capture("camera-clipped");
await call("setCamera", kPerspective, 1);
const centered = await capture("camera-restored");
for (const name of outputs) assert.equal(centered[name].b64, before[name].b64, name);
await writeFile(join(directory, "controls.json"), JSON.stringify({ device, materials, selected: selected.index }, null, 2) + "\n");
