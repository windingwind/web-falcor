/**
 * A186 Step 1 GPU tests: PathTracer & MinimalPathTracer decoupled transmission bounce budget.
 *
 * A 4-interface glass stack (two clear glass panes, IoR = 1.0 so Fresnel = 0 and 100% transmits)
 * sits in front of a uniform white sky (radiance = 1). Even when maxSurfaceBounces / maxBounces
 * is set to 2 (diffuse/specular cap), transmission uses its own maxTransmissionBounces budget
 * (10 in the bright arms), so light passes through all 4 interfaces cleanly instead of terminating black.
 * Lowering maxTransmissionBounces to 2 via setProperties() terminates the path black (V2 non-dead).
 */

import {
    EnvMap,
    MaterialType,
    Properties,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type SceneMaterialDesc,
} from "@web-falcor/falcor";
import { encode } from "fast-png";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 32;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;

function paneAtZ(z: number, materialID: number) {
    return {
        materialID,
        vertices: [new float3(-2, -2, z), new float3(2, -2, z), new float3(2, 2, z), new float3(-2, 2, z)].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

function buildFourLayerGlassScene(device: Device): Scene {
    // Index-matched (IoR = 1.0) smooth thin glass: zero Fresnel reflection, 100% specular transmission.
    // Four stacked planes require 4 transmission bounces before reaching the white sky.
    const glass: SceneMaterialDesc = {
        name: "clear_glass",
        header: {
            materialType: MaterialType.Standard,
            ior: 1.0,
            thinSurface: true,
            doubleSided: true,
        },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            specular: new float4(0, 0, 0, 0),
            specularTransmission: 1,
            transmission: new float3(1, 1, 1),
        },
    };
    const meshes = [paneAtZ(0.8, 0), paneAtZ(0.4, 0), paneAtZ(0.0, 0), paneAtZ(-0.4, 0)];
    const scene = new Scene(device, meshes, [glass], []);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

gpuTest("A186.PathTracer.transmissionBouncesDecoupledFromSurfaceBounces", async ({ device }) => {
    const scene = buildFourLayerGlassScene(device);
    const graph = new RenderGraph(device, "A186PTBounces");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "VBufferRT");
    const pt = graph.addPass(
        createPass(device, "PathTracer", {
            samplesPerPixel: 1,
            maxSurfaceBounces: 2,
            maxTransmissionBounces: 10,
            fixedSeed: 1,
            useRussianRoulette: false,
        }),
        "PathTracer",
    );
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);

    // 4 glass layers with maxSurfaceBounces=2 and maxTransmissionBounces=10 -> sees white sky (~1.0).
    graph.execute(device.renderContext);
    const bright = await readOutput(device, graph, "PathTracer.color");
    expectEq(bright[kCenter]! > 0.9, true, `4-layer glass with maxSurfaceBounces=2 transmits sky: got ${bright[kCenter]}`);

    // Lowering maxTransmissionBounces below 4 via setProperties() terminates the path black (V2 non-dead).
    pt.setProperties(new Properties({ maxTransmissionBounces: 2 }));
    graph.execute(device.renderContext);
    const dark = await readOutput(device, graph, "PathTracer.color");
    expectEq(dark[kCenter]! < 0.05, true, `4-layer glass with maxTransmissionBounces=2 terminates dark: got ${dark[kCenter]}`);
});

gpuTest("A186.MinimalPathTracer.transmissionBouncesDecoupledFromMaxBounces", async ({ device }) => {
    const scene = buildFourLayerGlassScene(device);
    const graph = new RenderGraph(device, "A186MPTBounces");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "VBufferRT");
    const mpt = graph.addPass(
        createPass(device, "MinimalPathTracer", {
            maxBounces: 2,
        }),
        "MinimalPathTracer",
    );
    graph.addEdge("VBufferRT.vbuffer", "MinimalPathTracer.vbuffer");
    graph.markOutput("MinimalPathTracer.color");
    graph.setScene(scene);

    graph.execute(device.renderContext);
    const bright = await readOutput(device, graph, "MinimalPathTracer.color");
    expectEq(bright[kCenter]! > 0.9, true, `MinimalPathTracer 4-layer glass with maxBounces=2 transmits sky: got ${bright[kCenter]}`);

    mpt.setProperties(new Properties({ maxTransmissionBounces: 2 }));
    graph.execute(device.renderContext);
    const dark = await readOutput(device, graph, "MinimalPathTracer.color");
    expectEq(dark[kCenter]! < 0.05, true, `MinimalPathTracer 4-layer glass with maxTransmissionBounces=2 terminates dark: got ${dark[kCenter]}`);
});

gpuTest("A186.GltfImport.perTexelMetallicModulatesTransmissionInPathTracer", async ({ device }) => {
    // 8x1 metallicRoughnessTexture: left 4 texels metallic=0 (glass), right 4 texels metallic=255 (opaque metal),
    // with metallicFactor=1 and transmissionFactor=1, IoR=1.0 (zero Fresnel reflection on glass half).
    const texData = new Uint8Array(8 * 4);
    for (let i = 0; i < 8; i++) {
        texData[i * 4 + 2] = i < 4 ? 0 : 255;
        texData[i * 4 + 3] = 255;
    }
    const png = encode({ width: 8, height: 1, depth: 8, channels: 4, data: texData });
    const decoded = await decodeGltfTextureImage(new Blob([png], { type: "image/png" }));
    const manager = new TextureManager();
    const gltfMat: GltfMaterialInput = {
        name: "half_metal_half_glass",
        doubleSided: true,
        pbrMetallicRoughness: {
            baseColorFactor: [1, 1, 1, 1],
            roughnessFactor: 0,
            metallicFactor: 1,
            metallicRoughnessTexture: { index: 0 },
        },
        extensions: {
            KHR_materials_ior: { ior: 1.0 },
            KHR_materials_transmission: { transmissionFactor: 1 },
        },
    };
    const materials = await buildGltfMaterials([gltfMat], [decoded], manager);
    // Bright white sky behind (-Z), black baseColor on metal half: glass half transmits ~1.0, metal half reflects 0.
    materials[0]!.basic.baseColor = new float4(0, 0, 0, 1);
    materials[0]!.basic.transmission = new float3(1, 1, 1);
    const scene2 = new Scene(device, [paneAtZ(0, 0)], materials, [], manager);
    scene2.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    scene2.camera.setPosition(new float3(0, 0, 2.5));
    scene2.camera.setTarget(new float3(0, 0, 0));
    scene2.camera.setAspectRatio(1);

    const graph = new RenderGraph(device, "A186PerTexelMetal");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 1, fixedSeed: 1, useRussianRoulette: false }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene2);
    graph.execute(device.renderContext);

    const out = await readOutput(device, graph, "PathTracer.color");
    const leftIdx = ((kSize / 2) * kSize + Math.floor(kSize * 0.25)) * 4;
    const rightIdx = ((kSize / 2) * kSize + Math.floor(kSize * 0.75)) * 4;
    expectEq(out[leftIdx]! > 0.9, true, `glass half (metallic=0) transmits sky: got ${out[leftIdx]}`);
    expectEq(out[rightIdx]! < 0.05, true, `metal half (metallic=1) blocks transmission: got ${out[rightIdx]}`);
});

gpuTest("A186.GltfImport.volumeAbsorptionModeCyclesVsGltfSpec", async ({ device }) => {
    const color: [number, number, number] = [0.1, 0.5, 0.9];
    const gltfMat: GltfMaterialInput = {
        name: "absorbing_slab",
        doubleSided: true,
        pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], roughnessFactor: 0, metallicFactor: 0 },
        extensions: {
            KHR_materials_ior: { ior: 1.0 },
            KHR_materials_transmission: { transmissionFactor: 1 },
            KHR_materials_volume: { thicknessFactor: 1.0, attenuationColor: color, attenuationDistance: 1.0 },
        },
    };
    const runMode = async (mode: "Cycles" | "GltfSpec") => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([gltfMat], [], manager, false, {}, { volumeAbsorptionMode: mode });
        // Unit-thickness slab: front face at z = +0.5 (+Z normal), back face at z = -0.5 (-Z normal) -> distance = 1.0.
        const front = paneAtZ(0.5, 0);
        const back = {
            materialID: 0,
            vertices: [new float3(-2, -2, -0.5), new float3(-2, 2, -0.5), new float3(2, 2, -0.5), new float3(2, -2, -0.5)].map((position, i) => ({
                position,
                normal: new float3(0, 0, -1),
                tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(i >= 2 ? 1 : 0, i === 1 || i === 2 ? 1 : 0),
            })),
            indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        };
        const scene = new Scene(device, [front, back], materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 2.5));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);

        const graph = new RenderGraph(device, `A186Absorb_${mode}`);
        graph.onResize(kSize, kSize);
        graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "VBufferRT");
        graph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 1, fixedSeed: 1, useRussianRoulette: false }), "PathTracer");
        graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
        graph.markOutput("PathTracer.color");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const out = await readOutput(device, graph, "PathTracer.color");
        return [out[kCenter]!, out[kCenter + 1]!, out[kCenter + 2]!];
    };

    const cyclesRgb = await runMode("Cycles");
    const specRgb = await runMode("GltfSpec");
    const expectedCycles = color.map((c) => Math.exp(-(1 - c)));
    const expectedSpec = color; // exp(-(-ln c) * 1.0) = c
    for (let c = 0; c < 3; c++) {
        expectEq(Math.abs(cyclesRgb[c]! - expectedCycles[c]!) < 0.02, true, `Cycles mode ch${c}: ${cyclesRgb[c]} vs ${expectedCycles[c]}`);
        expectEq(Math.abs(specRgb[c]! - expectedSpec[c]!) < 0.02, true, `GltfSpec mode ch${c}: ${specRgb[c]} vs ${expectedSpec[c]}`);
    }
});

/** Centre pixel of one frame of a VBufferRT -> pass graph over the 4-pane glass stack. */
async function centreThroughStack(device: Device, type: "MinimalPathTracer" | "PathTracer", props: Record<string, number | boolean>): Promise<number> {
    const scene = buildFourLayerGlassScene(device);
    const graph = new RenderGraph(device, `A186${type}Budget`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "VBufferRT");
    graph.addPass(createPass(device, type, props), type);
    graph.addEdge("VBufferRT.vbuffer", `${type}.vbuffer`);
    graph.markOutput(`${type}.color`);
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return (await readOutput(device, graph, `${type}.color`))[kCenter]!;
}

gpuTest("A186.MinimalPathTracer.stackedGlassAtZeroSurfaceBounces", async ({ device }) => {
    // maxBounces = 0 allows no surface scatter beyond the primary one, but the four transmissions have their own budget.
    const centre = await centreThroughStack(device, "MinimalPathTracer", { maxBounces: 0 });
    expectEq(centre > 0.9, true, `4-pane glass at maxBounces=0 transmits the sky: got ${centre}`);
});

gpuTest("A186.MinimalPathTracer.exactlyNTransmissionsAndNotNPlusOne", async ({ device }) => {
    // The primary hit's scatter is free (upstream MinimalPathTracer, native PathTracer), so the 4-pane stack needs
    // exactly N = 3 transmission bounces. A budget of 3 reaches the sky; a budget of 2 must stop before the last
    // segment is traced, so no sky radiance is added (the old check traced cap + 1 and added it).
    const exact = await centreThroughStack(device, "MinimalPathTracer", { maxBounces: 0, maxTransmissionBounces: 3 });
    const short = await centreThroughStack(device, "MinimalPathTracer", { maxBounces: 0, maxTransmissionBounces: 2 });
    expectEq(exact > 0.9, true, `budget 3 (= N) transmits: got ${exact}`);
    expectEq(short < 0.05, true, `budget 2 (= N - 1) stops before the last segment: got ${short}`);
});

gpuTest("A186.PathTracer.exactlyNTransmissionsAndNotNPlusOne", async ({ device }) => {
    const props = { samplesPerPixel: 1, maxSurfaceBounces: 0, fixedSeed: 1, useRussianRoulette: false };
    const exact = await centreThroughStack(device, "PathTracer", { ...props, maxTransmissionBounces: 3 });
    const short = await centreThroughStack(device, "PathTracer", { ...props, maxTransmissionBounces: 2 });
    expectEq(exact > 0.9, true, `PathTracer budget 3 (= N) transmits: got ${exact}`);
    expectEq(short < 0.05, true, `PathTracer budget 2 (= N - 1) stops: got ${short}`);
});

gpuTest("A186.GltfImport.fractionalConstantMetallicModulatesTransmissionOnce", async ({ device }) => {
    // Constant metallicFactor 0.5 (no texture), transmissionFactor 1, IoR 1, black base colour, white sky behind the pane:
    // the transmitted share is (1 - metallic) = 0.5, applied once (the importer used to pre-multiply too: 0.25).
    const manager = new TextureManager();
    const gltfMat: GltfMaterialInput = {
        name: "half_metallic_glass",
        doubleSided: true,
        pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], roughnessFactor: 0, metallicFactor: 0.5 },
        extensions: { KHR_materials_ior: { ior: 1.0 }, KHR_materials_transmission: { transmissionFactor: 1 } },
    };
    const materials = await buildGltfMaterials([gltfMat], [], manager);
    expectEq(materials[0]!.basic.specularTransmission, 1, "importer packs the unmodulated transmission factor");
    materials[0]!.basic.transmission = new float3(1, 1, 1);
    const scene = new Scene(device, [paneAtZ(0, 0)], materials, [], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A186FractionalMetallic");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "VBufferRT");
    graph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 16, fixedSeed: 1, useRussianRoulette: false }), "PathTracer");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.markOutput("PathTracer.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const out = await readOutput(device, graph, "PathTracer.color");
    // Mean red over the central 8 x 8 pixels (all on the pane): about 0.5, clearly away from 0.25.
    let sum = 0;
    for (let y = 12; y < 20; y++) for (let x = 12; x < 20; x++) sum += out[(y * kSize + x) * 4]!;
    const mean = sum / 64;
    expectEq(mean > 0.42 && mean < 0.58, true, `transmitted share with metallic 0.5 is ~0.5: got ${mean}`);
});
