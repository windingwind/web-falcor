/**
 * A444 piece 2: Hardware WebGPU verification that the 5 rerouted effects (pixel-art -> PixelateV2,
 * bloom -> SimplePostFX.bloomAmount, chromatic-aberration -> SimplePostFX.chromaticAberrationAmount,
 * film-grain -> SensorNoise, vignette -> SimplePostFX.vignetteAmount) execute cleanly on engine nodes
 * and produce finite, visibly distinct outputs.
 */
import {
    EnvMap,
    LightType,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    generateTangents,
    type Device,
    type StaticVertex,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const kSize = 64;

function makeScene(device: Device): Scene {
    const n = new float3(0, 0, 1);
    const t0 = new float4(0, 0, 0, 0);
    const makeQuad = (cx: number, cy: number, z: number, half: number): { vertices: StaticVertex[]; indices: Uint32Array } => {
        const vertices: StaticVertex[] = [
            { position: new float3(cx - half, cy - half, z), normal: n, tangent: t0, texCrd: new float2(0, 0) },
            { position: new float3(cx + half, cy - half, z), normal: n, tangent: t0, texCrd: new float2(1, 0) },
            { position: new float3(cx - half, cy + half, z), normal: n, tangent: t0, texCrd: new float2(0, 1) },
            { position: new float3(cx + half, cy + half, z), normal: n, tangent: t0, texCrd: new float2(1, 1) },
        ];
        const indices = new Uint32Array([0, 1, 2, 1, 3, 2]);
        generateTangents(vertices, indices);
        return { vertices, indices };
    };
    const meshes = [
        { ...makeQuad(0, 0, -2, 3.0), materialID: 0 },
        { ...makeQuad(0, 0, -1, 0.55), materialID: 1 },
    ];
    const mats = [
        { basic: { baseColor: new float4(0.35, 0.45, 0.6, 1), specular: new float4(0, 0.8, 0, 0) } },
        { basic: { baseColor: new float4(1.0, 0.6, 0.15, 1), emissive: new float3(3.0, 2.0, 0.5), specular: new float4(0, 0.4, 0, 0) } },
    ];
    const scene = new Scene(device, meshes, mats, [
        { type: LightType.Directional, dirW: new float3(0.2, -0.5, -0.85), intensity: new float3(2.5, 2.5, 2.5) },
    ]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.2, 0.25, 0.35, 1]) }));
    scene.camera.setPosition(new float3(0, 0, 2.2));
    scene.camera.setTarget(new float3(0, 0, -1.5));
    scene.camera.setAspectRatio(1);
    return scene;
}

function meanRgbDiff(a: Float32Array, b: Float32Array): number {
    let s = 0;
    for (let i = 0; i < a.length; i += 4) {
        s += Math.abs(a[i]! - b[i]!) + Math.abs(a[i + 1]! - b[i + 1]!) + Math.abs(a[i + 2]! - b[i + 2]!);
    }
    return s / ((a.length / 4) * 3);
}

gpuTest("A444.fiveReroutedEffectsRunOnConformingEngineNodes", async ({ device }) => {
    const scene = makeScene(device);
    const g = new RenderGraph(device, "A444-reroute-5");
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "PixelateV2", { block: 6, mode: "nearest" }), "Pix");
    g.addPass(createPass(device, "SimplePostFX", { bloomAmount: 0.6 }), "Bloom");
    g.addPass(createPass(device, "SimplePostFX", { chromaticAberrationAmount: 0.6 }), "CA");
    g.addPass(createPass(device, "SensorNoise", { readNoise: 0.04, shotNoise: 0.08, chroma: 0 }), "Grain");
    g.addPass(createPass(device, "SimplePostFX", { vignetteAmount: 0.7 }), "Vig");

    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("G.viewW", "L.viewW");
    for (const id of ["Pix", "Bloom", "CA", "Grain", "Vig"] as const) {
        g.addEdge("L.color", `${id}.src`);
        g.markOutput(`${id}.dst`);
    }
    g.markOutput("L.color");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);

    const read = async (out: string) =>
        new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput(out)!)).buffer);
    const base = await read("L.color");
    for (const [label, out] of [
        ["pixel-art (PixelateV2)", "Pix.dst"],
        ["bloom (SimplePostFX)", "Bloom.dst"],
        ["chromatic-aberration (SimplePostFX)", "CA.dst"],
        ["film-grain (SensorNoise)", "Grain.dst"],
        ["vignette (SimplePostFX)", "Vig.dst"],
    ] as const) {
        const buf = await read(out);
        expectEq(buf.every(Number.isFinite), true, `${label} output is finite`);
        const diff = meanRgbDiff(base, buf);
        expectEq(diff > 1e-3, true, `${label} visibly modifies the image (diff=${diff})`);
    }
});
