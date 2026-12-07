/** Capture renderer controls in the licensed ReplicaCAD and Bistro development scenes. */
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call } from "../examples/physics-replay.mjs";

const [directory, recipe] = process.argv.slice(2);
if (!directory || !recipe) throw new Error("Usage: node imported-renderer-controls.mjs DIRECTORY SCENE_RECIPE.json");
const config = JSON.parse(await readFile(recipe, "utf8"));
const { camera, key, size, sky } = config;
await mkdir(directory, { recursive: true });
const device = await call(process.env.V2R_READY_DEVICE ? "adapterReport" : "init");
const scene = config.media
    ? await call("loadSceneAny", config.media, sky, 1)
    : await call("loadScene", `/validation-scenes/${key}.glb`, sky);
const outputs = [
    "G.posW", "G.normW", "G.faceNormalW", "G.diffuseOpacity", "Contact.ao", "Legacy.ao",
    "Sensor.viewDepth", "Sensor.rayDistance", "Sensor.instanceId", "Sensor.materialId",
    "Light.diffuse", "Display.dst",
];
const graph = {
    passes: [
        { id: "G", type: "GBufferRaster", params: { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } },
        { id: "Contact", type: "ContactAO", params: { radius: config.radius, samples: 64 } },
        { id: "Legacy", type: "SSAO", params: { radius: config.radius, power: 2, noise: true, maxPixelRadius: 64, ...config.legacy } },
        { id: "Sensor", type: "SensorAOV" },
        { id: "Env", type: "EnvPrefilterPass", params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
        { id: "Sky", type: "SkyVisibility", params: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "LambertGGX" } },
        { id: "Light", type: "DeferredLighting", params: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "RayTraced", brdf: "LambertGGX", areaLightGrid: config.area ? 16 : 4 } },
        { id: "Opaque", type: "SceneColorPyramid" },
        { id: "Translucency", type: "ForwardTranslucency", params: { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
        { id: "Tone", type: "ToneMapper", params: { autoExposure: false, operator: config.operator ?? "Aces", agxMode: "BlenderOCIO", ...(config.agxLook ? { agxLook: config.agxLook } : {}), exposureCompensation: config.exposure ?? 0, outputFormat: "RGBA32Float" } },
        { id: "Display", type: "DisplayTransform", params: { display: "sRGB" } },
    ],
    edges: [
        "G.vbuffer -> Contact.vbuffer", "G.posW -> Legacy.posW", "G.normW -> Legacy.normW",
        "G.vbuffer -> Sensor.vbuffer", "G.posW -> Sensor.posW",
        "G.vbuffer -> Sky.vbuffer", "G.viewW -> Sky.viewW", "Sky.skyIndirect -> Light.skyIndirect",
        "Env.envPrefiltered -> Sky.envPrefiltered", "Env.envIrradianceSH -> Sky.envIrradianceSH",
        "Env.envPrefiltered -> Light.envPrefiltered", "Env.envIrradianceSH -> Light.envIrradianceSH",
        "Env.envPrefiltered -> Translucency.envPrefiltered", "Env.envIrradianceSH -> Translucency.envIrradianceSH",
        "G.vbuffer -> Light.vbuffer", "G.viewW -> Light.viewW",
        "Light.color -> Opaque.color", "Opaque.pyramid -> Translucency.color",
        "G.depth -> Translucency.depth", "Sky.skyIndirect -> Translucency.skyIndirect",
        "Translucency.dst -> Tone.src", "Tone.dst -> Display.src",
    ],
    outputs,
};

async function writeImages(label, images) {
    for (const [name, image] of Object.entries(images)) {
        await writeFile(join(directory, `${label}-${name}.bin`), Buffer.from(image.b64, "base64"));
    }
}
async function still(ir, pose, label) {
    await call("setCamera", pose, 1);
    const result = await call("run", ir, { width: size, height: size, frames: 1, warmup: 0, time: config.time ?? 0, readback: ir.outputs });
    if (label) await writeImages(label, result.images);
    return result.images;
}

const before = await still(graph, camera, "base");
const repeated = await still(graph, camera);
for (const name of graph.outputs) assert.equal(before[name].b64, repeated[name].b64, name);
const materials = await call("listMaterials");
let selected;
if (config.material) {
    const ids = Buffer.from(before["Sensor.materialId"].b64, "base64");
    const counts = new Map();
    for (let off = 0; off < ids.length; off += 4) {
        const id = ids.readUInt32LE(off) - 1;
        if (materials[id]?.metalRough) counts.set(id, (counts.get(id) ?? 0) + 1);
    }
    selected = [...counts].sort((a, b) => b[1] - a[1])[0]?.[0];
    assert.ok(Number.isInteger(selected), "No visible metallic-roughness material");
    await call("setMaterials", [{ index: selected, baseColor: [0.10, 0.43, 0.83, 1], metallic: 0.1, roughness: 0.65 }]);
    const after = await still(graph, camera, "material");
    assert.equal(before["Sensor.materialId"].b64, after["Sensor.materialId"].b64);
    await call("setMaterials", []);
    assert.deepEqual(await call("listMaterials"), materials);
    const restored = await still(graph, camera);
    for (const name of graph.outputs) assert.equal(before[name].b64, restored[name].b64, name);
}

if (config.lens) {
    const lensGraph = {
        passes: [
            ...graph.passes.filter(({ id }) => !["Legacy", "Contact", "Sensor"].includes(id)),
            { id: "Focus", type: "SpatialFocusField" },
            { id: "Bokeh", type: "ApertureBokeh", params: { maxCoC: 16 } },
        ],
        edges: [
            "G.vbuffer -> Sky.vbuffer", "G.viewW -> Sky.viewW", "Sky.skyIndirect -> Light.skyIndirect",
            "Env.envPrefiltered -> Sky.envPrefiltered", "Env.envIrradianceSH -> Sky.envIrradianceSH",
            "Env.envPrefiltered -> Light.envPrefiltered", "Env.envIrradianceSH -> Light.envIrradianceSH",
            "Env.envPrefiltered -> Translucency.envPrefiltered", "Env.envIrradianceSH -> Translucency.envIrradianceSH",
            "G.vbuffer -> Light.vbuffer", "G.viewW -> Light.viewW",
            "Light.color -> Opaque.color", "Opaque.pyramid -> Translucency.color",
            "G.depth -> Translucency.depth", "Sky.skyIndirect -> Translucency.skyIndirect",
            "G.posW -> Focus.posW", "Focus.cocField -> Bokeh.cocField",
            "Translucency.dst -> Bokeh.color", "Bokeh.dst -> Tone.src", "Tone.dst -> Display.src",
        ],
        outputs: ["G.posW", "G.mvec", "Focus.cocField", "Display.dst"],
    };
    await still(lensGraph, { ...camera, apertureRadius: 0 }, "pinhole");
    for (const view of ["near", "far"]) {
        await still(lensGraph, { ...camera, apertureRadius: config.lens.aperture, focalDistance: config.lens[view] }, view);
    }
    const shifted = { ...camera, projectionShift: [0.12, 0] };
    await call("beginSeq", lensGraph, { width: size, height: size, fps: 24 });
    const frame = (pose, frameIndex, cut = false) =>
        call("stepSeq", { camera: pose, frameIndex, time: frameIndex / 24, cut, readback: ["G.mvec", "Display.dst"] });
    await frame(camera, 0, true);
    const sliding = await frame(shifted, 1);
    const cut = await frame(camera, 2, true);
    assert.ok(Number.isInteger(cut.epoch));
    assert.ok(Buffer.from(cut.images["G.mvec"].b64, "base64").every((value) => value === 0));
    assert.ok(Buffer.from(sliding.images["G.mvec"].b64, "base64").some((value) => value !== 0));
    await writeImages("sliding", sliding.images);
    await writeImages("cut", cut.images);
    await call("endSeq");
}

if (config.area) {
    const areaGraph = {
        passes: graph.passes.filter(({ id }) => !["Legacy", "Contact", "Sensor"].includes(id)),
        edges: graph.edges.filter((edge) => !/ (Legacy|Contact|Sensor)\./.test(edge)),
        outputs: ["G.posW", "G.normW", "G.faceNormalW", "G.diffuseOpacity", "Light.diffuse", "Display.dst"],
    };
    const noPanel = await still(areaGraph, camera, "unlit");
    const { radiance, name, position, normal: direction, up, size: panelSize } = config.area;
    const intensity = Math.max(...radiance);
    const light = {
        id: "user:panel", type: "rectangle", name, position, direction, up, size: panelSize,
        intensity, color: radiance.map((value) => intensity ? value / intensity : 1),
    };
    const program = { ...areaGraph, lighting: [{ op: "add_light", light }] };
    const panel = await still(program, camera, "panel");
    const repeat = await still(program, camera);
    assert.equal(panel["Light.diffuse"].b64, repeat["Light.diffuse"].b64);
    assert.notEqual(panel["Light.diffuse"].b64, noPanel["Light.diffuse"].b64);
}
await writeFile(join(directory, "scene-receipt.json"), JSON.stringify({ config, scene, device, selected, materials }, null, 2) + "\n");
