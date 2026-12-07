/**
 * A387: punctual lights on glossy metal and shadow rays through KHR_materials_unlit surfaces (Cycles 4.4.3 COMPAT oracle).
 *
 * 1. Glossy metal: a metal plane lit by one delta point light. Upstream Falcor makes every roughness below 0.08 a
 *    perfect mirror (kMinGGXAlpha), which analytic point lights cannot light, so the plane went black; Cycles keeps
 *    the GGX lobe. Checked against Cycles CPU sums (constants, 512 SPP) and an analytic GGX evaluation.
 * 2. Unlit: Blender's glTF importer mixes Emission and Transparent by Light Path "Is Camera Ray", so an unlit
 *    surface is seen by the camera but is invisible to shadow rays and bounces. It must not shadow a receiver.
 */
import {
    LightType, Properties, RenderGraph, Scene, TextureManager, createPass, float2, float3, float4,
    type Device,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

// ---- 1. glossy metal under a point light ----

const kGlossSize = 256;
const kFovY = (40 * Math.PI) / 180;
const kCamera = new float3(0, 2.0, 2.2);
const kLight = new float3(0, 1.2, -0.6);
const kIntensity = 50;
const kBase = [0.9, 0.7, 0.4];

/**
 * Cycles 4.4.3 CPU (COMPAT import, 512 SPP, no denoise, Standard view) of the same scene: sum over the 256x256 RGB
 * image of a metallic 2x2 plane, base colour (0.9, 0.7, 0.4), roughness r, one 50 cd point light at (0, 1.2, -0.6),
 * camera (0, 2, 2.2) looking at the origin, vertical field of view 40 degrees, black world.
 */
const kCyclesSum: Record<string, number> = { "0.03": 168764.66, "0.05": 564578.94, "0.1": 697762.9 };

function plane(materialID: number) {
    return {
        materialID,
        vertices: [new float3(-1, 0, -1), new float3(1, 0, -1), new float3(1, 0, 1), new float3(-1, 0, 1)].map((position) => ({
            position, normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
    };
}

async function glossyScene(device: Device, roughness: number) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [...kBase, 1], metallicFactor: 1, roughnessFactor: roughness } },
    ], [], manager);
    const scene = new Scene(device, [plane(0)], materials, [{ type: LightType.Point, posW: kLight, intensity: new float3(kIntensity, kIntensity, kIntensity) }], manager);
    scene.camera.setPosition(kCamera);
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFocalLength((0.5 * scene.camera.frameHeight) / Math.tan(0.5 * kFovY));
    return scene;
}

async function renderGlossy(device: Device, roughness: number) {
    const scene = await glossyScene(device, roughness);
    const graph = new RenderGraph(device, "A387-glossy");
    graph.onResize(kGlossSize, kGlossSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    const pt = graph.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 1, samplesPerPixel: 1, useRussianRoulette: false, fixedSeed: 1 }), "Trace");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.markOutput("Trace.color");
    graph.setScene(scene);
    pt.setProperties(new Properties({ useNEE: true }));
    graph.execute(device.renderContext);
    return readOutput(device, graph, "Trace.color");
}

/** Analytic radiance of the plane under the delta light at pixel (x, y): GGX D, Smith-correlated G, Schlick F with F0 = base colour. */
function analyticSum(roughness: number): number {
    const alpha = roughness * roughness;
    const a2 = alpha * alpha;
    const tanHalf = Math.tan(0.5 * kFovY);
    const fwd = norm(sub(new float3(0, 0, 0), kCamera));
    const right = norm(cross(fwd, new float3(0, 1, 0)));
    const up = cross(right, fwd);
    let sum = 0;
    for (let y = 0; y < kGlossSize; y++) {
        for (let x = 0; x < kGlossSize; x++) {
            const px = ((x + 0.5) / kGlossSize * 2 - 1) * tanHalf;
            const py = (1 - (y + 0.5) / kGlossSize * 2) * tanHalf;
            const dir = norm(add(add(scale(right, px), scale(up, py)), fwd));
            if (dir.y >= 0) continue;
            const t = -kCamera.y / dir.y;
            const p = add(kCamera, scale(dir, t));
            if (Math.abs(p.x) > 1 || Math.abs(p.z) > 1) continue;
            const wo = scale(dir, -1);
            const toLight = sub(kLight, p);
            const d2 = dot(toLight, toLight);
            const wi = scale(toLight, 1 / Math.sqrt(d2));
            const cosO = wo.y, cosI = wi.y;
            if (cosO <= 0 || cosI <= 0) continue;
            const h = norm(add(wi, wo));
            const cosH = h.y;
            const dd = (cosH * cosH * (a2 - 1) + 1);
            const D = a2 / (Math.PI * dd * dd);
            const lambdaO = Math.sqrt(a2 + (1 - a2) * cosO * cosO), lambdaI = Math.sqrt(a2 + (1 - a2) * cosI * cosI);
            const G = 0.5 / (cosI * lambdaO + cosO * lambdaI) * (4 * cosI * cosO);
            const vh = Math.min(1, Math.max(0, dot(wo, h)));
            const w5 = Math.pow(1 - vh, 5);
            let rgb = 0;
            for (const f0 of kBase) rgb += f0 + (1 - f0) * w5;
            sum += (rgb * D * G * 0.25 / cosO) * (kIntensity / d2);
        }
    }
    return sum;
}

async function checkGlossy(device: Device, r: number) {
    const out = await renderGlossy(device, r);
    let sum = 0;
    for (let i = 0; i < out.length; i += 4) sum += out[i]! + out[i + 1]! + out[i + 2]!;
    const cycles = kCyclesSum[String(r)]!;
    const analytic = analyticSum(r);
    console.log(`# A387_GLOSSY r=${r} engine=${sum} cycles=${cycles} analytic=${analytic}`);
    expectEq(Math.abs(sum / cycles - 1) < 0.06, true, "image energy matches Cycles CPU within 6%");
    expectEq(Math.abs(sum / analytic - 1) < 0.08, true, "image energy matches the analytic GGX evaluation within 8%");
}

// Literal names: devrender's --test-set matches gpuTest names in the source text.
gpuTest("A387.glossyMetalPointLight.roughness0.03", async ({ device }) => checkGlossy(device, 0.03));
gpuTest("A387.glossyMetalPointLight.roughness0.05", async ({ device }) => checkGlossy(device, 0.05));
gpuTest("A387.glossyMetalPointLight.roughness0.1", async ({ device }) => checkGlossy(device, 0.1));

// ---- 2. KHR_materials_unlit is camera-only ----

const kSize = 16;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;

function panel(z: number, x: number, radius: number, materialID: number) {
    return {
        materialID,
        vertices: [
            new float3(x - radius, -radius, z), new float3(x + radius, -radius, z),
            new float3(x + radius, radius, z), new float3(x - radius, radius, z),
        ].map((position, index) => ({
            position, normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

type Blocker = "none" | "unlit" | "opaque";

async function shadowScene(device: Device, blocker: Blocker) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 } },
        { extensions: { KHR_materials_unlit: {} }, doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1] } },
        { doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 1 } },
    ], [], manager);
    const meshes = [panel(0, 0, 2, 0)];
    // Between the receiver's centre (0, 0, 0) and the light at (3, 0, 3); the camera ray along -z does not cross it.
    if (blocker !== "none") meshes.push(panel(1, 1, 0.35, blocker === "unlit" ? 1 : 2));
    const scene = new Scene(device, meshes, materials, [{ type: LightType.Point, posW: new float3(3, 0, 3), intensity: new float3(20, 20, 20) }], manager);
    scene.camera.setPosition(new float3(0, 0, 3.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

async function receiverCenter(device: Device, type: "PathTracer" | "MinimalPathTracer", blocker: Blocker) {
    const scene = await shadowScene(device, blocker);
    const graph = new RenderGraph(device, `A387-${type}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, type, type === "PathTracer" ? { maxSurfaceBounces: 2, useRussianRoulette: false } : { maxBounces: 2 }), "Trace");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.markOutput("Trace.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return (await readOutput(device, graph, "Trace.color"))[kCenter]!;
}

async function checkUnlitShadow(device: Device, type: "PathTracer" | "MinimalPathTracer") {
    const clear = await receiverCenter(device, type, "none");
    const unlit = await receiverCenter(device, type, "unlit");
    const opaque = await receiverCenter(device, type, "opaque");
    console.log(`# A387_UNLIT_SHADOW ${type} clear=${clear} unlit=${unlit} opaque=${opaque}`);
    expectEq(clear > 0.01, true, "the unobstructed receiver is lit");
    expectEq(Math.abs(unlit / clear - 1) < 0.01, true, "an unlit panel on the shadow ray leaves the receiver lit (Cycles: transparent to non-camera rays)");
    expectEq(opaque / clear < 0.01, true, "a lit opaque panel on the same ray shadows the receiver (control)");
}

gpuTest("A387.PathTracer.unlitDoesNotShadow", async ({ device }) => checkUnlitShadow(device, "PathTracer"));
gpuTest("A387.MinimalPathTracer.unlitDoesNotShadow", async ({ device }) => checkUnlitShadow(device, "MinimalPathTracer"));

gpuTest("A387.unlitIsVisibleToTheCamera", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { extensions: { KHR_materials_unlit: {} }, doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.5, 0.25, 0.125, 1] } },
    ], [], manager);
    const scene = new Scene(device, [panel(0, 0, 2, 0)], materials, [], manager);
    scene.camera.setPosition(new float3(0, 0, 3.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A387-unlit-camera");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 2, useRussianRoulette: false }), "Trace");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.markOutput("Trace.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const out = await readOutput(device, graph, "Trace.color");
    const rgb = [out[kCenter]!, out[kCenter + 1]!, out[kCenter + 2]!];
    console.log(`# A387_UNLIT_CAMERA rgb=${rgb.join(",")}`);
    expectEq(Math.abs(rgb[0]! - 0.5) < 0.01 && Math.abs(rgb[1]! - 0.25) < 0.01 && Math.abs(rgb[2]! - 0.125) < 0.01, true, "the camera sees the unlit base colour");
});

// ---- vector helpers ----
function add(a: float3, b: float3) { return new float3(a.x + b.x, a.y + b.y, a.z + b.z); }
function sub(a: float3, b: float3) { return new float3(a.x - b.x, a.y - b.y, a.z - b.z); }
function scale(a: float3, s: number) { return new float3(a.x * s, a.y * s, a.z * s); }
function dot(a: float3, b: float3) { return a.x * b.x + a.y * b.y + a.z * b.z; }
function cross(a: float3, b: float3) { return new float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
function norm(a: float3) { return scale(a, 1 / Math.sqrt(dot(a, a))); }
