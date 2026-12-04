import {
    AlphaMode, MaterialType, RenderGraph, ResourceBindFlags, ResourceFormat, ResourceType, Scene, Texture,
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

async function render(device: Device, blend: boolean, weight: number, blocked = false) {
    const glass: SceneMaterialDesc = {
        header: { materialType: MaterialType.Standard, thinSurface: true, ior: 1, alphaMode: AlphaMode.Opaque, alphaBlend: blend },
        basic: {
            baseColor: new float4(0, 0, 0, 0.5), applyBaseColorFactor: true,
            transmission: new float3(1, 0, 0), specularTransmission: weight,
            specular: new float4(0, 0, 0, 0),
        },
    };
    const scene = new Scene(device, [plane(1, 0), plane(blocked ? 1.5 : 0, 1)], [glass, { basic: {} }], []);
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A217 forward translucency");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", {}), "T");
    graph.addEdge("P.pyramid", "T.color");
    graph.addEdge("G.depth", "T.depth");
    const color = new Texture(device, {
        type: ResourceType.Texture2D, width: size, height: size, format: ResourceFormat.RGBA32Float,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    const rgb = new Float32Array(size * size * 4);
    for (let pixel = 0; pixel < rgb.length; pixel += 4) rgb.set([0.2, 0.6, 0.8, 1], pixel);
    color.setSubresourceBlob(0, 0, rgb);
    graph.setInput("P.color", color);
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
