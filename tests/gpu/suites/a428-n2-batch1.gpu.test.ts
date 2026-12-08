import {
    AlphaMode,
    EnvMap,
    MaterialType,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type SceneMaterialDesc,
    type SceneMeshDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function makeBatch1Scene(device: Device): Scene {
    const wall: SceneMeshDesc = {
        materialID: 0,
        vertices: [
            new float3(-2, -2, -1),
            new float3(2, -2, -1),
            new float3(2, 2, -1),
            new float3(-2, 2, -1),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const fg: SceneMeshDesc = {
        materialID: 1,
        vertices: [
            new float3(-0.6, -0.6, 0.5),
            new float3(0.6, -0.6, 0.5),
            new float3(0.6, 0.6, 0.5),
            new float3(-0.6, 0.6, 0.5),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const mats: SceneMaterialDesc[] = [
        {
            name: "Bg",
            header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
            basic: { baseColor: new float4(0.3, 0.5, 0.8, 1), emissive: new float3(0.35, 0.55, 0.75), emissiveFactor: 1 },
        },
        {
            name: "Fg",
            header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
            basic: { baseColor: new float4(0.9, 0.4, 0.2, 1), emissive: new float3(0.9, 0.45, 0.2), emissiveFactor: 1 },
        },
    ];
    const scene = new Scene(device, [wall, fg], mats, [], new TextureManager());
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.1, 0.1, 0.1, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function diffL1(a: Float32Array, b: Float32Array): number {
    let s = 0;
    for (let i = 0; i < a.length; i += 4) {
        s += Math.abs(a[i]! - b[i]!) + Math.abs(a[i + 1]! - b[i + 1]!) + Math.abs(a[i + 2]! - b[i + 2]!);
    }
    return s / Math.max(1, (a.length / 4) * 3);
}

gpuTest("A428.batch1OutlinePosteriseXdogLutRenderFiniteAndDistinct", async ({ device }) => {
    const size = 64;
    const scene = makeBatch1Scene(device);

    const g = new RenderGraph(device, "A428-batch1");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "Outline", { threshold: 0.05, thickness: 2, opacity: 1.0, color: 0.0 }), "Out");
    g.addPass(createPass(device, "Posterise", { levels: 3, softness: 0.02 }), "Post");
    g.addPass(createPass(device, "Xdog", { sigma: 1.2, threshold: 0.01, strength: 0.9 }), "Xdog");
    g.addPass(createPass(device, "Lut", { name: "sepia", strength: 1.0 }), "Lut");

    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("L.color", "Out.src");
    g.addEdge("G.linearZ", "Out.depth");
    g.addEdge("G.normW", "Out.normal");
    g.addEdge("L.color", "Post.src");
    g.addEdge("L.color", "Xdog.src");
    g.addEdge("L.color", "Lut.src");

    g.markOutput("L.color");
    g.markOutput("Out.dst");
    g.markOutput("Post.dst");
    g.markOutput("Xdog.dst");
    g.markOutput("Lut.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const base = await readOutput(device, g, "L.color", size, size);
    const out = await readOutput(device, g, "Out.dst", size, size);
    const post = await readOutput(device, g, "Post.dst", size, size);
    const xdog = await readOutput(device, g, "Xdog.dst", size, size);
    const lut = await readOutput(device, g, "Lut.dst", size, size);

    for (const [name, buf] of [["Outline", out], ["Posterise", post], ["Xdog", xdog], ["Lut", lut]] as const) {
        const d = diffL1(base, buf);
        if (!(d > 0.005)) {
            throw new Error(`Expected ${name} to visibly modify rendered image (diffL1=${d.toFixed(5)})`);
        }
    }
});

gpuTest("A428.batch1LutCubeDataMatchesCpuReference", async ({ device }) => {
    const size = 32;
    const scene = makeBatch1Scene(device);
    const swapRB = [
        'TITLE "SwapRB"',
        "LUT_3D_SIZE 2",
        "0 0 0",
        "0 0 1",
        "0 1 0",
        "0 1 1",
        "1 0 0",
        "1 0 1",
        "1 1 0",
        "1 1 1",
    ].join("\n");

    const g = new RenderGraph(device, "A428-lut-cube");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "Lut", { cubeData: swapRB, strength: 1.0 }), "CubeLut");
    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("L.color", "CubeLut.src");
    g.markOutput("L.color");
    g.markOutput("CubeLut.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const src = await readOutput(device, g, "L.color", size, size);
    const dst = await readOutput(device, g, "CubeLut.dst", size, size);

    // Center pixel has foreground orange (R > B); after SwapRB LUT, dst.r ~= clamp(src.b) and dst.b ~= clamp(src.r)!
    const mid = ((size >> 1) * size + (size >> 1)) * 4;
    const sr = Math.min(1, Math.max(0, src[mid]!));
    const sg = Math.min(1, Math.max(0, src[mid + 1]!));
    const sb = Math.min(1, Math.max(0, src[mid + 2]!));
    const err = Math.max(
        Math.abs(dst[mid]! - sb),
        Math.abs(dst[mid + 1]! - sg),
        Math.abs(dst[mid + 2]! - sr),
    );
    if (!(err < 1e-3 && Math.abs(sr - sb) > 0.2)) {
        throw new Error(`Expected .cube SwapRB LUT to swap R<->B accurately (src=[${sr.toFixed(3)},${sg.toFixed(3)},${sb.toFixed(3)}], dst=[${dst[mid]!.toFixed(3)},${dst[mid + 1]!.toFixed(3)},${dst[mid + 2]!.toFixed(3)}], err=${err.toFixed(5)})`);
    }
});

gpuTest("A444.lutCinematicGoldenNeutralPresets", async ({ device }) => {
    const size = 32;
    const scene = makeBatch1Scene(device);
    const g = new RenderGraph(device, "A444-lut-presets");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "Lut", { name: "neutral", strength: 1.0 }), "Neutral");
    g.addPass(createPass(device, "Lut", { name: "cinematic", strength: 1.0 }), "Cinematic");
    g.addPass(createPass(device, "Lut", { name: "golden", strength: 1.0 }), "Golden");
    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("L.color", "Neutral.src");
    g.addEdge("L.color", "Cinematic.src");
    g.addEdge("L.color", "Golden.src");
    g.markOutput("L.color");
    g.markOutput("Neutral.dst");
    g.markOutput("Cinematic.dst");
    g.markOutput("Golden.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const src = await readOutput(device, g, "L.color", size, size);
    const neutral = await readOutput(device, g, "Neutral.dst", size, size);
    const cinematic = await readOutput(device, g, "Cinematic.dst", size, size);
    const golden = await readOutput(device, g, "Golden.dst", size, size);

    // Neutral LUT is identity over [0, 1].
    let maxNeutralErr = 0;
    for (let i = 0; i < src.length; i += 4) {
        for (let c = 0; c < 3; c++) {
            const clamped = Math.min(1, Math.max(0, src[i + c]!));
            maxNeutralErr = Math.max(maxNeutralErr, Math.abs(neutral[i + c]! - clamped));
        }
    }
    if (!(maxNeutralErr < 1e-3)) {
        throw new Error(`Expected neutral LUT to be identity over [0,1], maxErr=${maxNeutralErr}`);
    }
    const meanDiff = (a: Float32Array, b: Float32Array) => {
        let s = 0;
        for (let i = 0; i < a.length; i += 4) s += Math.abs(a[i]! - b[i]!) + Math.abs(a[i + 1]! - b[i + 1]!) + Math.abs(a[i + 2]! - b[i + 2]!);
        return s / ((a.length / 4) * 3);
    };
    for (const [label, buf] of [["Cinematic", cinematic], ["Golden", golden]] as const) {
        if (!buf.every(Number.isFinite)) throw new Error(`${label} LUT produced non-finite values`);
        const d = meanDiff(neutral, buf);
        if (d <= 0.01) {
            throw new Error(`Expected ${label} LUT to visibly differ from neutral (diff=${d})`);
        }
    }
    const cgDiff = meanDiff(cinematic, golden);
    if (cgDiff <= 0.01) {
        throw new Error(`Expected cinematic and golden LUTs to be distinct (diff=${cgDiff})`);
    }
});
