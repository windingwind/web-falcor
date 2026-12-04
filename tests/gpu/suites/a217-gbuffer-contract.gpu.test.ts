import {
    EnvMap, LightType, Properties, RenderGraph, ResourceBindFlags, ResourceFormat, ResourceType, Scene, Texture, TextureManager,
    createPass, float2, float3, float4, type Device,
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

async function makeScene(device: Device, withLight = false) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.6 } },
        { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 0.5] } },
    ], [], manager);
    const lights = withLight
        ? [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(2, 2, 2) }]
        : [];
    const scene = new Scene(device, [square(0, 0), square(1, 1)], materials, lights, manager);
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

gpuTest("A217.DeferredLighting.connectedAOOnlyAttenuatesIndirectLight", async ({ device }) => {
    const scene = await makeScene(device, true);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));

    const render = async (skyLighting: "Off" | "SkyVisibility", visibility?: number) => {
        const graph = new RenderGraph(device, "A217 DeferredLighting AO");
        graph.onResize(size, size);
        graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude" }), "G");
        graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", skyLighting }), "L");
        graph.addEdge("G.vbuffer", "L.vbuffer");
        if (visibility !== undefined) {
            const ao = new Texture(device, {
                type: ResourceType.Texture2D, width: size, height: size, format: ResourceFormat.RGBA32Float,
                bindFlags: ResourceBindFlags.ShaderResource,
            });
            ao.setSubresourceBlob(0, 0, new Float32Array(size * size * 4).fill(visibility));
            graph.setInput("L.ao", ao);
        }
        graph.markOutput("L.color");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        return (await readOutput(device, graph, "L.color"))[pixel * 4]!;
    };
    const direct = await render("Off");
    const open = await render("SkyVisibility");
    const unoccluded = await render("SkyVisibility", 1);
    const half = await render("SkyVisibility", 0.5);
    const blocked = await render("SkyVisibility", 0);
    console.log(`# A217_AO direct=${direct} disconnected=${open} open=${unoccluded} half=${half} blocked=${blocked}`);
    expectEq(direct > 0.01 && open > direct + 0.01, true, "there is both direct and indirect light");
    expectEq(Math.abs(open - unoccluded) < 1e-5, true, "1 is an unoccluded AO input");
    expectEq(Math.abs(half - (open + direct) / 2) < 1e-5, true, "AO scales indirect radiance linearly");
    expectEq(Math.abs(blocked - direct) < 1e-5, true, "AO does not attenuate the direct light");
});
