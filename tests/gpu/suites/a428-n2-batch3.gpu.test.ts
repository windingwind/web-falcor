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

function makeBatch3Scene(device: Device): Scene {
    const bg: SceneMeshDesc = {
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
            new float3(-0.7, -0.7, 0.5),
            new float3(0.7, -0.7, 0.5),
            new float3(0.7, 0.7, 0.5),
            new float3(-0.7, 0.7, 0.5),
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
            basic: { baseColor: new float4(0.25, 0.35, 0.55, 1), emissive: new float3(0.25, 0.35, 0.55), emissiveFactor: 1 },
        },
        {
            name: "Fg",
            header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
            basic: { baseColor: new float4(0.85, 0.55, 0.3, 1), emissive: new float3(0.85, 0.55, 0.3), emissiveFactor: 1 },
        },
    ];
    const scene = new Scene(device, [bg, fg], mats, [], new TextureManager());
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

gpuTest("A428.batch3PainterlySketchWatercolorColorBalanceCurvesRenderFiniteAndDistinct", async ({ device }) => {
    const size = 64;
    const scene = makeBatch3Scene(device);

    const g = new RenderGraph(device, "A428-batch3");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "Painterly", { length: 10, smooth: 4, texture: 0.7, strength: 1.0 }), "Paint");
    g.addPass(createPass(device, "Sketch", { strokes: 3, jitter: 2.0, threshold: 0.08, wash: 0.3, strength: 1.0 }), "Sk");
    g.addPass(createPass(device, "Watercolor", { wetness: 3.0, edge: 0.8, paper: 0.7, granulation: 0.6, grain_scale: 5.0, strength: 1.0 }), "Wc");
    g.addPass(createPass(device, "ColorBalance", { saturation: 1.6, temperature: 0.35, tint: -0.2 }), "Cb");
    g.addPass(createPass(device, "Curves", { lift: 0.1, gamma: 1.35, gain: 0.85 }), "Crv");

    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("L.color", "Paint.src");
    g.addEdge("G.normW", "Paint.normal");
    g.addEdge("L.color", "Sk.src");
    g.addEdge("G.linearZ", "Sk.depth");
    g.addEdge("G.normW", "Sk.normal");
    g.addEdge("L.color", "Wc.src");
    g.addEdge("G.linearZ", "Wc.depth");
    g.addEdge("G.normW", "Wc.normal");
    g.addEdge("L.color", "Cb.src");
    g.addEdge("L.color", "Crv.src");

    g.markOutput("L.color");
    g.markOutput("Paint.dst");
    g.markOutput("Sk.dst");
    g.markOutput("Wc.dst");
    g.markOutput("Cb.dst");
    g.markOutput("Crv.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const base = await readOutput(device, g, "L.color", size, size);
    const paint = await readOutput(device, g, "Paint.dst", size, size);
    const sk = await readOutput(device, g, "Sk.dst", size, size);
    const wc = await readOutput(device, g, "Wc.dst", size, size);
    const cb = await readOutput(device, g, "Cb.dst", size, size);
    const crv = await readOutput(device, g, "Crv.dst", size, size);

    for (const [name, buf] of [
        ["Painterly", paint],
        ["Sketch", sk],
        ["Watercolor", wc],
        ["ColorBalance", cb],
        ["Curves", crv],
    ] as const) {
        const d = diffL1(base, buf);
        if (!(d > 0.005)) {
            throw new Error(`Expected ${name} to visibly modify rendered image (diffL1=${d.toFixed(5)})`);
        }
    }
});
