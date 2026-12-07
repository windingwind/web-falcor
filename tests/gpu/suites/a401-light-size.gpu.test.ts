/**
 * A401 step 3: light size. A point/spot light with a radius is a sphere light; a directional light with an angle is a cone-sampled
 * sun. Both the path tracer (cone / solid-angle sampled sphere) and the deferred pass (ray-traced visibility over the light's
 * shape, the same samples as area lights) must give Cycles' penumbra; zero size must be the old delta light.
 *
 * Scene (built also as glTF by reports/v2r/2026-12-07-A401-light-size/step3/mkscene.py for the Cycles 4.4.3 CPU references): a 6 x 6 m
 * floor (albedo 0.8), a 0.5 x 0.5 m plate (albedo 0.2) at y = 1, a point light at (-1.5, 2, 0) or a sun travelling along
 * (0.6, -0.8, 0). A camera at (1.5, 4, 0.6) looking at (1.5, 0, 0) sees the plate's shadow on the floor; the metric is the
 * luminance profile along x of the central rows (16 rows, 64 bins of 4 columns), normalised by the lit plateau.
 */
import {
    LightType, Properties, RenderGraph, Scene, SpotFalloff, TextureManager, createPass, float2, float3, float4,
    type AnalyticLight, type Device,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";
import { kCyclesProfiles } from "./a401-light-size-cycles.js";

const kSize = 256;
const kFovY = (40 * Math.PI) / 180;
const kBins = 64;

function quad(vertices: float3[], normal: float3, materialID: number, indices: number[]) {
    return {
        materialID,
        vertices: vertices.map((position) => ({ position, normal, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) })),
        indices: new Uint32Array(indices),
    };
}

type Kind = "point" | "spot" | "sun";

function light(kind: Kind, size: number): AnalyticLight {
    if (kind === "point") return { type: LightType.Point, posW: new float3(-1.5, 2, 0), intensity: new float3(50, 50, 50), radius: size };
    if (kind === "spot") {
        const d = new float3(1.75, -1, 0);
        const l = Math.hypot(d.x, d.y, d.z);
        return {
            type: LightType.Point, posW: new float3(-1.5, 2, 0), dirW: new float3(d.x / l, d.y / l, d.z / l), intensity: new float3(60, 60, 60),
            openingAngle: (35 * Math.PI) / 180, penumbraAngle: (15 * Math.PI) / 180, spotFalloff: SpotFalloff.Khronos, radius: size,
        };
    }
    // `size` is the sun's full angular diameter in radians (the Cycles reference keys); the light takes it in degrees (LightSize.ts).
    return { type: LightType.Directional, dirW: new float3(0.6, -0.8, 0), intensity: new float3(3, 3, 3), angularDiameterDeg: (size * 180) / Math.PI };
}

async function penumbraScene(device: Device, kind: Kind, size: number, extra: Partial<AnalyticLight> = {}, withoutSize = false) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 }, doubleSided: true },
        { pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 0.2, 1], metallicFactor: 0, roughnessFactor: 1 }, doubleSided: true },
    ], [], manager);
    const up = new float3(0, 1, 0);
    const floor = quad([new float3(-3, 0, -3), new float3(3, 0, -3), new float3(3, 0, 3), new float3(-3, 0, 3)], up, 0, [0, 2, 1, 0, 3, 2]);
    const plate = quad([new float3(-0.25, 1, -0.25), new float3(0.25, 1, -0.25), new float3(0.25, 1, 0.25), new float3(-0.25, 1, 0.25)], up, 1, [0, 2, 1, 0, 3, 2]);
    const l = { ...light(kind, size), ...extra };
    if (withoutSize) {
        delete l.radius;
        delete l.angularDiameterDeg;
    }
    const scene = new Scene(device, [floor, plate], materials, [l], manager);
    scene.camera.setPosition(new float3(1.5, 4, 0.6));
    scene.camera.setTarget(new float3(1.5, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFocalLength((0.5 * scene.camera.frameHeight) / Math.tan(0.5 * kFovY));
    return scene;
}

type Renderer = "PathTracer" | "DeferredRayTraced" | "DeferredShadowMap";

async function render(device: Device, scene: Scene, renderer: Renderer): Promise<Float32Array> {
    const graph = new RenderGraph(device, `A401-${renderer}`);
    graph.onResize(kSize, kSize);
    if (renderer === "PathTracer") {
        graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
        graph.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 3, samplesPerPixel: 16, useRussianRoulette: false, useNEE: true }), "Trace");
        graph.addEdge("V.vbuffer", "Trace.vbuffer");
        graph.markOutput("Trace.color");
        graph.setScene(scene);
        // 16 SPP is the pass maximum per frame; the frame-varying seed gives 8 independent frames (128 SPP), averaged.
        const sum = new Float32Array(kSize * kSize * 4);
        for (let frame = 0; frame < 8; frame++) {
            graph.execute(device.renderContext);
            const out = await readOutput(device, graph, "Trace.color");
            for (let i = 0; i < sum.length; i++) sum[i] += out[i]! / 8;
        }
        return sum;
    }
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    const mode = renderer === "DeferredRayTraced" ? "RayTraced" : "ShadowMap";
    graph.addPass(createPass(device, "DeferredLighting", { brdf: "Material", shadowMode: mode, envLighting: false }), "DL");
    graph.addEdge("G.vbuffer", "DL.vbuffer");
    if (mode === "ShadowMap") {
        graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 1, mapSize: 1024 }), "CSM");
        graph.addEdge("CSM.shadowMap", "DL.shadowMap");
        graph.addEdge("CSM.cascadeData", "DL.cascadeData");
    }
    graph.markOutput("DL.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return readOutput(device, graph, "DL.color");
}

/** 64-bin luminance profile along x of rows 120..135. */
function profile(img: Float32Array): number[] {
    const bins = new Array<number>(kBins).fill(0);
    for (let y = 120; y < 136; y++) {
        for (let x = 0; x < kSize; x++) {
            const i = (y * kSize + x) * 4;
            bins[x >> 2]! += 0.2126 * img[i]! + 0.7152 * img[i + 1]! + 0.0722 * img[i + 2]!;
        }
    }
    return bins.map((b) => b / (16 * 4));
}

/** The lit level: the median of the 8 brightest bins (robust to noise). */
function plateau(p: number[]): number {
    const s = [...p].sort((a, b) => b - a).slice(0, 8);
    return s[4]!;
}

function compare(name: string, eng: number[], ref: readonly number[], tol: { rms: number; max: number; level: number }) {
    const le = plateau(eng), lr = plateau([...ref]);
    let se = 0, mx = 0;
    for (let i = 0; i < kBins; i++) {
        const d = eng[i]! / le - ref[i]! / lr;
        se += d * d;
        mx = Math.max(mx, Math.abs(d));
    }
    const rms = Math.sqrt(se / kBins);
    console.log(`# A401_PROFILE ${name} level=${le} cycles=${lr} ratio=${le / lr} rms=${rms} max=${mx}`);
    expectEq(Math.abs(le / lr - 1) < tol.level, true, `${name}: lit level within ${tol.level} of Cycles`);
    expectEq(rms < tol.rms, true, `${name}: normalised profile rms ${rms} < ${tol.rms}`);
    expectEq(mx < tol.max, true, `${name}: normalised profile max deviation ${mx} < ${tol.max}`);
}

/**
 * The effect of the size: (sized - delta) profiles, each normalised by its own plateau, against Cycles'. Used where the delta light
 * itself differs from Cycles for a reason unrelated to size (the spot cone model), so the size's penumbra is isolated.
 */
function compareEffect(name: string, sized: number[], zero: number[], refSized: readonly number[], refZero: readonly number[], tol: { rms: number; max: number }) {
    const [ls, lz, rs, rz] = [plateau(sized), plateau(zero), plateau([...refSized]), plateau([...refZero])];
    let se = 0, mx = 0;
    for (let i = 0; i < kBins; i++) {
        const d = (sized[i]! / ls - zero[i]! / lz) - (refSized[i]! / rs - refZero[i]! / rz);
        se += d * d;
        mx = Math.max(mx, Math.abs(d));
    }
    const rms = Math.sqrt(se / kBins);
    console.log(`# A401_EFFECT ${name} rms=${rms} max=${mx} levelSized=${ls / rs} levelZero=${lz / rz}`);
    expectEq(rms < tol.rms, true, `${name}: size effect rms ${rms} < ${tol.rms}`);
    expectEq(mx < tol.max, true, `${name}: size effect max ${mx} < ${tol.max}`);
}

// ---- 1. zero size is the old delta light ----

async function checkZero(device: Device, kind: Kind) {
    const a = await render(device, await penumbraScene(device, kind, 0, {}, true), "PathTracer");
    const b = await render(device, await penumbraScene(device, kind, 0), "PathTracer");
    let diff = 0;
    for (let i = 0; i < a.length; i++) diff = Math.max(diff, Math.abs(a[i]! - b[i]!));
    console.log(`# A401_ZERO ${kind} maxdiff=${diff}`);
    expectEq(diff, 0, "radius 0 / angle 0 renders identically to a light without them");
}

// Literal names: devrender's --test-set matches gpuTest names in the source text.
gpuTest("A401.zeroSizeIsBitExact.point", async ({ device }) => checkZero(device, "point"));
gpuTest("A401.zeroSizeIsBitExact.spot", async ({ device }) => checkZero(device, "spot"));
gpuTest("A401.zeroSizeIsBitExact.sun", async ({ device }) => checkZero(device, "sun"));

// ---- 2. Cycles-anchored penumbra, path tracer ----

gpuTest("A401.PathTracer.pointRadius0.05", async ({ device }) => compare("pt-point-0.05", profile(await render(device, await penumbraScene(device, "point", 0.05), "PathTracer")), kCyclesProfiles["point_r0.05"]!, { rms: 0.04, max: 0.1, level: 0.06 }));
gpuTest("A401.PathTracer.pointRadius0.15", async ({ device }) => compare("pt-point-0.15", profile(await render(device, await penumbraScene(device, "point", 0.15), "PathTracer")), kCyclesProfiles["point_r0.15"]!, { rms: 0.04, max: 0.1, level: 0.06 }));
gpuTest("A401.PathTracer.spotRadius0.12", async ({ device }) => compareEffect("pt-spot-0.12", profile(await render(device, await penumbraScene(device, "spot", 0.12), "PathTracer")), profile(await render(device, await penumbraScene(device, "spot", 0), "PathTracer")), kCyclesProfiles["spot_r0.12"]!, kCyclesProfiles["spot_r0"]!, { rms: 0.03, max: 0.1 }));
gpuTest("A401.PathTracer.sunAngle0.14", async ({ device }) => compare("pt-sun-0.14", profile(await render(device, await penumbraScene(device, "sun", 0.14), "PathTracer")), kCyclesProfiles["sun_a0.14"]!, { rms: 0.04, max: 0.1, level: 1 }));
gpuTest("A401.PathTracer.sunAngle0.35", async ({ device }) => compare("pt-sun-0.35", profile(await render(device, await penumbraScene(device, "sun", 0.35), "PathTracer")), kCyclesProfiles["sun_a0.35"]!, { rms: 0.04, max: 0.1, level: 1 }));

// ---- 3. Cycles-anchored penumbra, deferred (route B: ray-traced visibility over the light's shape) ----

gpuTest("A401.DeferredLighting.pointRadius0.15", async ({ device }) => compare("dl-point-0.15", profile(await render(device, await penumbraScene(device, "point", 0.15), "DeferredRayTraced")), kCyclesProfiles["point_r0.15"]!, { rms: 0.06, max: 0.14, level: 0.1 }));
gpuTest("A401.DeferredLighting.spotRadius0.12", async ({ device }) => compareEffect("dl-spot-0.12", profile(await render(device, await penumbraScene(device, "spot", 0.12), "DeferredRayTraced")), profile(await render(device, await penumbraScene(device, "spot", 0), "DeferredRayTraced")), kCyclesProfiles["spot_r0.12"]!, kCyclesProfiles["spot_r0"]!, { rms: 0.03, max: 0.1 }));
gpuTest("A401.DeferredLighting.sunAngle0.14RayTraced", async ({ device }) => compare("dl-sun-0.14", profile(await render(device, await penumbraScene(device, "sun", 0.14), "DeferredRayTraced")), kCyclesProfiles["sun_a0.14"]!, { rms: 0.06, max: 0.14, level: 1 }));
// ShadowMap mode: the cascaded shadow map only covers suns without a size; the sized sun is cone sampled with rays.
gpuTest("A401.DeferredLighting.sunAngle0.14ShadowMap", async ({ device }) => compare("dl-sm-sun-0.14", profile(await render(device, await penumbraScene(device, "sun", 0.14), "DeferredShadowMap")), kCyclesProfiles["sun_a0.14"]!, { rms: 0.06, max: 0.14, level: 1 }));

// ---- 4. far field: a radius does not change the light's intensity ----

gpuTest("A401.farFieldIntensityIsUnchanged", async ({ device }) => {
    const sum = (img: Float32Array) => { let s = 0; for (let i = 0; i < img.length; i += 4) s += img[i]! + img[i + 1]! + img[i + 2]!; return s; };
    // Light 40 m away from a small floor: the sphere's solid angle is tiny, so its energy equals the point light's.
    const far = async (radius: number) => {
        const scene = await penumbraScene(device, "point", radius, { posW: new float3(-30, 40, 0), intensity: new float3(20000, 20000, 20000) });
        return sum(await render(device, scene, "PathTracer"));
    };
    const delta = await far(0), sized = await far(0.5);
    console.log(`# A401_FARFIELD delta=${delta} sized=${sized} ratio=${sized / delta}`);
    expectEq(Math.abs(sized / delta - 1) < 0.02, true, "a radius-0.5 light 50 m away carries the point light's energy within 2%");
});
