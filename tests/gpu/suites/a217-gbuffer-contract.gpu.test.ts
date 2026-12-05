import { encode } from "fast-png";
import {
    EnvMap, LightType, Properties, RenderGraph, ResourceBindFlags, ResourceFormat, ResourceType, Scene, Texture, TextureManager,
    createPass, float2, float3, float4, mulMatVec, type Device,
} from "@web-falcor/falcor";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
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

gpuTest("A217.GBuffer.linearZUsesNativeConventions", async ({ device }) => {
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
            const clip = mulMatVec(scene.camera.getData().viewProjMatNoJitter, new float4(0, 0, 4 - depth, 1));
            const expected = type === "GBufferRaster" ? clip.z : clip.w;
            expectClose(actual, expected, 1e-4, `${type} ${policy} native linearZ`);
            expectEq(Math.abs(derivative) < 1e-4, true, `${type} fronto-parallel plane derivative ${derivative}`);
            expectEq(values[0], type === "GBufferRT" ? 100_000_000 : 0, `${type} miss depth`);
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

function constantTexture(device: Device, rgba: readonly number[]) {
    const texture = new Texture(device, {
        type: ResourceType.Texture2D, width: size, height: size, format: ResourceFormat.RGBA32Float,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    const data = new Float32Array(size * size * 4);
    for (let offset = 0; offset < data.length; offset += 4) data.set(rgba, offset);
    texture.setSubresourceBlob(0, 0, data);
    return texture;
}

function lightingGraph(device: Device, scene: Scene, options: {
    skyLighting?: "Off" | "SkyVisibility";
    ao?: number;
    tracedSky?: boolean;
} = {}) {
    const graph = new RenderGraph(device, "A217 DeferredLighting AO");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "DeferredLighting", {
        shadowMode: "None", skyLighting: options.skyLighting ?? "SkyVisibility", envSpecularOcclusion: "Off",
    }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    if (options.ao !== undefined) graph.setInput("L.ao", constantTexture(device, [options.ao, 1, 1, 1]));
    if (options.tracedSky) {
        graph.addPass(createPass(device, "SkyVisibility", {}), "Sky");
        graph.addEdge("G.vbuffer", "Sky.vbuffer");
        graph.addEdge("Sky.skyIndirect", "L.skyIndirect");
    }
    for (const output of ["color", "diffuse", "specular"]) graph.markOutput(`L.${output}`);
    graph.setScene(scene);
    return graph;
}

async function renderLighting(device: Device, graph: RenderGraph) {
    graph.execute(device.renderContext);
    const color = (await readOutput(device, graph, "L.color"))[pixel * 4]!;
    const diffuse = (await readOutput(device, graph, "L.diffuse"))[pixel * 4]!;
    const specular = (await readOutput(device, graph, "L.specular"))[pixel * 4]!;
    return { color, diffuse, specular };
}

function addWhiteSky(device: Device, scene: Scene) {
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
}

gpuTest("A217.DeferredLighting.connectedAOOnlyAttenuatesIndirectLight", async ({ device }) => {
    const scene = await makeScene(device, true);
    addWhiteSky(device, scene);
    const render = (options?: Parameters<typeof lightingGraph>[2]) => renderLighting(device, lightingGraph(device, scene, options));
    const direct = await render({ skyLighting: "Off" });
    const open = await render();
    const unoccluded = await render({ ao: 1 });
    const half = await render({ ao: 0.5 });
    const blocked = await render({ ao: 0 });
    console.log(`# A217_AO direct=${direct.color} disconnected=${open.color} open=${unoccluded.color} half=${half.color} blocked=${blocked.color}`);
    expectEq(direct.color > 0.01 && open.color > direct.color + 0.01, true, "there is both direct and indirect light");
    expectClose(open.color, unoccluded.color, 1e-5, "1 is an unoccluded AO input");
    expectClose(half.diffuse, (open.diffuse + direct.diffuse) / 2, 1e-5, "AO scales indirect diffuse radiance linearly");
    expectClose(blocked.color, direct.color, 1e-5, "AO does not attenuate the direct light");
});

gpuTest("A217.DeferredLighting.combinesScreenAndMaterialOcclusionByMinimum", async ({ device }) => {
    const png = encode({ width: 1, height: 1, channels: 4, depth: 8, data: new Uint8Array([128, 255, 255, 255]) });
    const occlusion = await decodeGltfTextureImage(new Blob([new Uint8Array(png)]));
    async function render(materialAO: boolean, ao?: number) {
        const manager = new TextureManager();
        const material: GltfMaterialInput = {
            pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.6 },
            ...(materialAO && { occlusionTexture: { index: 0 } }),
        };
        const materials = await buildGltfMaterials([material], [occlusion], manager);
        const scene = new Scene(device, [square(0, 0)], materials, [], manager);
        scene.camera.setPosition(new float3(0, 0, 4));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        addWhiteSky(device, scene);
        return (await renderLighting(device, lightingGraph(device, scene, { ao }))).diffuse;
    }
    const open = await render(false);
    const baked = await render(true);
    const overlap = await render(true, 0.75);
    const screenLimited = await render(true, 0.25);
    console.log(`# A217_AO_MIN open=${open} baked=${baked} overlap=${overlap} screenLimited=${screenLimited}`);
    expectEq(open > 0.1, true, "unoccluded diffuse is lit");
    expectClose(baked / open, 128 / 255, 0.002, "glTF occlusionTexture factor");
    expectClose(overlap, baked, 1e-5, "material AO is the smaller visibility");
    expectClose(screenLimited / open, 0.25, 0.002, "screen AO is the smaller visibility");
});

gpuTest("A217.DeferredLighting.usesSpecularAOForAGrazingReflector", async ({ device }) => {
    const manager = new TextureManager();
    const roughness = 0.05;
    const materials = await buildGltfMaterials([{ pbrMetallicRoughness: { metallicFactor: 1, roughnessFactor: roughness } }], [], manager);
    const scene = new Scene(device, [square(0, 0)], materials, [], manager);
    scene.camera.setPosition(new float3(4, 0, 1));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    addWhiteSky(device, scene);
    const open = (await renderLighting(device, lightingGraph(device, scene))).specular;
    const ao = 0.55;
    const occluded = (await renderLighting(device, lightingGraph(device, scene, { ao }))).specular;
    const noV = 1 / Math.sqrt(17);
    const expected = (noV + ao) ** (2 ** (-16 * roughness * roughness - 1)) - 1 + ao;
    console.log(`# A217_AO_SPEC open=${open} occluded=${occluded} ratio=${occluded / open} expected=${expected}`);
    expectEq(open > 0.1, true, "grazing specular is lit");
    expectClose(occluded / open, expected, 0.018, "grazing specular uses the directional AO formula");
});

gpuTest("A217.DeferredLighting.rejectsAnAOEdgeWithoutSHSky", async ({ device }) => {
    const scene = await makeScene(device);
    addWhiteSky(device, scene);
    const traced = await renderLighting(device, lightingGraph(device, scene, { tracedSky: true }));
    expectEq(traced.color > 0.1, true, "the traced sky path renders on its own");
    function expectRejection(graph: RenderGraph, fragment: string) {
        let message = "";
        try {
            graph.execute(device.renderContext);
        } catch (error) {
            message = String(error);
        }
        expectEq(message.includes(fragment), true, message);
    }
    expectRejection(lightingGraph(device, scene, { ao: 0.5, tracedSky: true }), "connect either 'ao'");
    expectRejection(lightingGraph(device, scene, { ao: 0.5, skyLighting: "Off" }), "'ao' requires SH sky lighting");
    const noEnv = await makeScene(device);
    expectRejection(lightingGraph(device, noEnv, { ao: 0.5 }), "'ao' requires an enabled scene environment");
});
