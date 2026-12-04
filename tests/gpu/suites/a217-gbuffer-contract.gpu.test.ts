import {
    Properties, RenderGraph, Scene, TextureManager, createPass, float2, float3, float4, type Device,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const size = 32;
const pixel = (size / 2) * size + size / 2;

function square(z: number, materialID: number) {
    return {
        materialID,
        vertices: [
            new float3(-0.5, -0.5, z), new float3(0.5, -0.5, z),
            new float3(0.5, 0.5, z), new float3(-0.5, 0.5, z),
        ].map((position, index) => ({
            position, normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

async function makeScene(device: Device) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        {},
        { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 0.5] } },
    ], [], manager);
    const scene = new Scene(device, [square(0, 0), square(1, 1)], materials, [], manager);
    scene.camera.setPosition(new float3(0, 0, 4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

gpuTest("A217.GBuffer.linearZIsViewDepth", async ({ device }) => {
    const scene = await makeScene(device);
    const graph = new RenderGraph(device, "A217 linearZ");
    graph.onResize(size, size);
    for (const type of ["GBufferRaster", "GBufferRT"]) {
        graph.addPass(createPass(device, type, { alphaBlendPolicy: "Exclude" }), type);
        graph.markOutput(`${type}.linearZ`);
    }
    graph.setScene(scene);
    for (const [policy, depth] of [["Exclude", 4], ["Include", 3]] as const) {
        for (const type of ["GBufferRaster", "GBufferRT"]) {
            graph.getPass(type)!.setProperties(new Properties({ alphaBlendPolicy: policy }));
        }
        graph.execute(device.renderContext);
        for (const type of ["GBufferRaster", "GBufferRT"]) {
            const values = await readOutput(device, graph, `${type}.linearZ`);
            const actual = values[pixel * 2]!;
            const derivative = values[pixel * 2 + 1]!;
            expectEq(Math.abs(actual - depth) < 1e-4, true, `${type} ${policy} view depth ${actual} vs ${depth}`);
            expectEq(Math.abs(derivative) < 1e-4, true, `${type} fronto-parallel plane derivative ${derivative}`);
            expectEq(values[0], 0, `${type} miss depth`);
            expectEq(values[1], 0, `${type} miss derivative`);
        }
    }
});

gpuTest("A217.VBuffer.alphaBlendPolicyChangesTheVisibleHit", async ({ device }) => {
    const scene = await makeScene(device);
    for (const type of ["VBufferRaster", "VBufferRT"]) {
        const graph = new RenderGraph(device, type);
        graph.onResize(size, size);
        const pass = graph.addPass(createPass(device, type, { alphaBlendPolicy: "Include" }), "V");
        graph.markOutput("V.vbuffer");
        graph.setScene(scene);
        const read = async () => {
            graph.execute(device.renderContext);
            const bytes = await device.renderContext.readTextureSubresource(graph.getOutput("V.vbuffer")!);
            return Array.from(new Uint32Array(bytes.buffer).subarray(pixel * 4, pixel * 4 + 2));
        };
        const blended = await read();
        pass.setProperties(new Properties({ alphaBlendPolicy: "Exclude" }));
        const solid = await read();
        expectEq(blended[0] !== solid[0], true, `${type} selects a different instance and primitive`);
        pass.setProperties(new Properties({ alphaBlendPolicy: "Include" }));
        expectEq((await read()).join(), blended.join(), `${type} restores the authored blend hit`);
    }
});
