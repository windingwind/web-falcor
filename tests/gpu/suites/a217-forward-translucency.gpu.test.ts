import {
    AlphaMode, EnvMap, MaterialType, RenderGraph, ResourceBindFlags, ResourceFormat, ResourceType, Scene, Texture,
    createPass, float2, float3, float4, type Device, type SceneMaterialDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const size = 16;
const center = (8 * size + 8) * 4;

function plane(z: number, materialID: number) {
    return {
        materialID,
        vertices: [
            new float3(-2, -2, z), new float3(2, -2, z),
            new float3(2, 2, z), new float3(-2, 2, z),
        ].map((position, index) => ({
            position, normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

interface Furnace {
    thin: boolean;
    background: number;
    roughness?: number;
}

async function render(device: Device, blend: boolean, weight: number, blocked = false, furnace?: Furnace) {
    const glass: SceneMaterialDesc = {
        header: { materialType: MaterialType.Standard, thinSurface: furnace?.thin ?? true, ior: furnace ? 1.5 : 1, alphaMode: AlphaMode.Opaque, alphaBlend: blend },
        basic: {
            baseColor: new float4(0, 0, 0, 0.5), applyBaseColorFactor: true,
            transmission: new float3(1, furnace ? 1 : 0, furnace ? 1 : 0), specularTransmission: weight,
            specular: new float4(0, furnace?.roughness ?? 0, 0, 0),
        },
    };
    const scene = new Scene(device, [plane(1, 0), plane(blocked ? 1.5 : 0, 1)], [glass, { basic: {} }], []);
    if (furnace) scene.setEnvMap(new EnvMap(device, {
        width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]),
    } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A217 forward translucency");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", furnace
        ? { skyLighting: "SkyVisibility", envSpecularOcclusion: "Off" }
        : {}), "T");
    graph.addEdge("P.pyramid", "T.color");
    graph.addEdge("G.depth", "T.depth");
    function constantTexture(rgba: readonly number[]) {
        const texture = new Texture(device, {
            type: ResourceType.Texture2D, width: size, height: size, format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.ShaderResource,
        });
        const pixels = new Float32Array(size * size * 4);
        for (let pixel = 0; pixel < pixels.length; pixel += 4) pixels.set(rgba, pixel);
        texture.setSubresourceBlob(0, 0, pixels);
        return texture;
    }
    const b = furnace?.background;
    graph.setInput("P.color", constantTexture(b === undefined ? [0.2, 0.6, 0.8, 1] : [b, b, b, 1]));
    if (furnace) graph.setInput("T.skyIndirect", constantTexture([0, 0, 0, 1]));
    graph.markOutput("T.dst");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const result = await readOutput(device, graph, "T.dst");
    return Array.from(result.slice(center, center + 3));
}

gpuTest("A217.ForwardTranslucency.compositesBlendAndTransmissionInOneDrawStage", async ({ device }) => {
    const pureBlend = await render(device, true, 0);
    const pureGlass = await render(device, false, 1);
    const both = await render(device, true, 1);
    const blocked = await render(device, true, 1, true);
    console.log(`# A217_FORWARD blend=${pureBlend} glass=${pureGlass} both=${both} blocked=${blocked}`);
    const cases = [
        [pureBlend, [0.1, 0.3, 0.4]], [pureGlass, [0.2, 0, 0]],
        [both, [0.2, 0.3, 0.4]], [blocked, [0.2, 0.6, 0.8]],
    ] as const;
    for (const [actual, expected] of cases) {
        expectEq(actual.every((value, i) => Math.abs(value - expected[i]!) < 0.002), true, `RGB ${actual} vs ${expected}`);
    }
});


gpuTest("A217.ForwardTranslucency.partitionsDielectricEnvironmentEnergy", async ({ device }) => {
    const f0 = ((1.5 - 1) / (1.5 + 1)) ** 2;
    for (const thin of [false, true]) {
        const reflected = await render(device, false, 1, false, { thin, background: 0 });
        const combined = await render(device, false, 1, false, { thin, background: 1 });
        const expected = thin ? 2 * f0 / (1 + f0) : f0;
        console.log(`# A217_FORWARD_ENERGY thin=${thin} R=${reflected} R+T=${combined}`);
        expectEq(reflected.every(value => Math.abs(value - expected) < 0.005), true, `R ${reflected} vs ${expected}`);
        expectEq(combined.every(value => Math.abs(value - 1) < 0.005), true, `R+T ${combined} vs 1`);
    }
    const rough = await render(device, false, 1, false, { thin: true, background: 1, roughness: 0.45 });
    console.log(`# A217_FORWARD_ENERGY roughThin R+T=${rough}`);
    expectEq(rough.every(value => Math.abs(value - 1) < 0.005), true, `rough R+T ${rough} vs 1`);
});
