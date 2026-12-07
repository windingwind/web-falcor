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

function makeBatch2Scene(device: Device): Scene {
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

gpuTest("A428.batch2GoochHalftoneHatchingKuwaharaRenderFiniteAndDistinct", async ({ device }) => {
    const size = 64;
    const scene = makeBatch2Scene(device);

    const g = new RenderGraph(device, "A428-batch2");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "Gooch", { cool: 0.7, warm: 0.7, strength: 0.85 }), "Gooch");
    g.addPass(createPass(device, "Halftone", { cell: 6, angle: 0.4, strength: 0.9 }), "Half");
    g.addPass(createPass(device, "Hatching", { angle: 0.8, period: 6, strength: 0.8, cross: 0.5 }), "Hatch");
    g.addPass(createPass(device, "Kuwahara", { radius: 12 }), "Kuw");

    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("L.color", "Gooch.src");
    g.addEdge("L.color", "Gooch.shading");
    g.addEdge("L.color", "Half.src");
    g.addEdge("L.color", "Hatch.src");
    g.addEdge("Hatch.dst", "Kuw.src");

    g.markOutput("L.color");
    g.markOutput("Gooch.dst");
    g.markOutput("Half.dst");
    g.markOutput("Hatch.dst");
    g.markOutput("Kuw.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const base = await readOutput(device, g, "L.color", size, size);
    const gooch = await readOutput(device, g, "Gooch.dst", size, size);
    const half = await readOutput(device, g, "Half.dst", size, size);
    const hatch = await readOutput(device, g, "Hatch.dst", size, size);
    const kuw = await readOutput(device, g, "Kuw.dst", size, size);

    for (const [name, ref, buf] of [
        ["Gooch", base, gooch],
        ["Halftone", base, half],
        ["Hatching", base, hatch],
        ["Kuwahara", hatch, kuw],
    ] as const) {
        const d = diffL1(ref, buf);
        if (!(d > 0.005)) {
            throw new Error(`Expected ${name} to visibly modify rendered image (diffL1=${d.toFixed(5)})`);
        }
    }
});
