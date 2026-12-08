/**
 * A454: GGX NDF float32 cancellation at small alpha (roughness in [0.01, 0.0156), where alpha >= kDeltaGGXAlpha = 1e-4
 * but alpha^2 < 0.5 * ULP(1.0) = 5.96e-8) and KHR_materials_ior = 0 (dielectricF0 -> 1).
 *
 * Upstream IsotropicGGX.slang computed `d = ((cosTheta * a2 - cosTheta) * cosTheta + 1)`, which cancels to 0 at
 * cosTheta == 1 whenever a2 < 5.96e-8, producing D = +Inf, pdf = +Inf/NaN, and bs.weight = Inf / Inf = NaN.
 * Reproduces in both PathTracer and DeferredLighting sharp-reflection secondary hits (`shadePreparedReflection`).
 */
import {
    EnvMap, RenderGraph, Scene, TextureManager, createPass, float2, float3, float4,
    type Device,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kSky = [2.0, 2.0, 2.0] as const;

function quad(
    materialID: number,
    p0: float3,
    p1: float3,
    p2: float3,
    p3: float3,
    normal: float3,
    tangent: float4,
) {
    return {
        materialID,
        vertices: [p0, p1, p2, p3].map((position) => ({
            position,
            normal,
            tangent,
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

function makeUniformSky(device: Device): EnvMap {
    const data = new Float32Array(4 * 2 * 4);
    for (let i = 0; i < data.length; i += 4) {
        data[i] = kSky[0];
        data[i + 1] = kSky[1];
        data[i + 2] = kSky[2];
        data[i + 3] = 1;
    }
    return new EnvMap(device, { width: 4, height: 2, data });
}

gpuTest("A454.pathTracerSmallAlphaGGXFinite", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        {
            doubleSided: true,
            pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 1, roughnessFactor: 0.01184 },
        },
    ], [], manager);
    const floor = quad(
        0,
        new float3(-2, 0, -2),
        new float3(-2, 0, 2),
        new float3(2, 0, 2),
        new float3(2, 0, -2),
        new float3(0, 1, 0),
        new float4(1, 0, 0, 1),
    );
    const scene = new Scene(device, [floor], materials, [], manager);
    scene.setEnvMap(makeUniformSky(device));
    scene.camera.setPosition(new float3(0, 1.5, 1.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);

    const graph = new RenderGraph(device, "A454-pt-small-alpha");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 2, samplesPerPixel: 4, useRussianRoulette: false, fixedSeed: 1 }), "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    graph.markOutput("PT.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);

    const rgba = await readOutput(device, graph, "PT.color");
    let sum = 0;
    for (let i = 0; i < rgba.length; i += 4) sum += rgba[i]!;
    const meanR = sum / (kSize * kSize);
    if (!(meanR > 1.2 && meanR < 2.2)) {
        throw new Error(`A454 small-alpha PT meanR out of range: ${meanR} (expected ~1.6..1.8 under sky=2)`);
    }
});

gpuTest("A454.deferredSmallAlphaSecondaryReflectionFinite", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        // Primary smooth reflector (mirror-like dielectric, roughness 0.0)
        {
            doubleSided: true,
            pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 0.2, 1], metallicFactor: 0, roughnessFactor: 0.0 },
        },
        // Secondary wall in reflection: roughness 0.01184 (alpha = 1.4e-4, a2 = 1.97e-8 < 0.5*ULP(1)) + ior 0
        {
            doubleSided: true,
            pbrMetallicRoughness: { baseColorFactor: [0.7, 0.7, 0.7, 1], metallicFactor: 0, roughnessFactor: 0.01184 },
            extensions: { KHR_materials_ior: { ior: 0 } },
        },
    ], [], manager);
    const floor = quad(
        0,
        new float3(-2, 0, -2),
        new float3(-2, 0, 2),
        new float3(2, 0, 2),
        new float3(2, 0, -2),
        new float3(0, 1, 0),
        new float4(1, 0, 0, 1),
    );
    const wall = quad(
        1,
        new float3(-2, 0, -1.5),
        new float3(2, 0, -1.5),
        new float3(2, 3, -1.5),
        new float3(-2, 3, -1.5),
        new float3(0, 0, 1),
        new float4(1, 0, 0, 1),
    );
    const scene = new Scene(device, [floor, wall], materials, [], manager);
    scene.setEnvMap(makeUniformSky(device));
    scene.camera.setPosition(new float3(0, 1.2, 1.8));
    scene.camera.setTarget(new float3(0, 0.1, -0.5));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);

    const graph = new RenderGraph(device, "A454-deferred-small-alpha");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", {}), "GB");
    graph.addPass(createPass(device, "CascadedShadowMap", {}), "CSM");
    graph.addPass(createPass(device, "DeferredLighting", {
        brdf: "LambertGGX",
        shadowMode: "ShadowMap",
        envSpecularOcclusion: "Auto",
        skySpecularSamples: 4,
    }), "L");
    graph.addEdge("GB.vbuffer", "L.vbuffer");
    graph.addEdge("GB.viewW", "L.viewW");
    graph.addEdge("CSM.shadowMap", "L.shadowMap");
    graph.addEdge("CSM.cascadeData", "L.cascadeData");
    graph.markOutput("L.color");
    graph.markOutput("L.specular");
    graph.setScene(scene);
    graph.execute(device.renderContext);

    await readOutput(device, graph, "L.color");
    await readOutput(device, graph, "L.specular");
});
