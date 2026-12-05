import {
    EnvMap, LightType, RenderGraph, Scene, TextureManager, Properties, createPass,
    float2, float3, float4, type Device,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const size = 16;
const center = ((size / 2) * size + size / 2) * 4;

function panel(z: number, x: number, radius: number, materialID: number) {
    return {
        materialID,
        vertices: [
            new float3(x - radius, -radius, z),
            new float3(x + radius, -radius, z),
            new float3(x + radius, radius, z),
            new float3(x - radius, radius, z),
        ].map((position, index) => ({
            position, normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

async function makeScene(device: Device, opacity: number, cameraLayers: boolean, cameraNull = false, shadowLayers = 2) {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 } },
        { alphaMode: "BLEND", doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, opacity], metallicFactor: 0 } },
        { alphaMode: "BLEND", doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 0], metallicFactor: 0 } },
    ], [], manager);
    const meshes = cameraLayers
        ? [panel(0.5, 0, 2, 1), panel(0, 0, 2, 1)]
        : [panel(0, 0, 2, 0), ...[panel(1, 1, 0.35, 1), panel(2, 2, 0.35, 1)].slice(0, shadowLayers)];
    if (cameraNull) meshes.push(panel(0.5, 0, 0.25, 2));
    const lights = cameraLayers
        ? []
        : [{ type: LightType.Point, posW: new float3(3, 0, 3), intensity: new float3(20, 20, 20) }];
    const scene = new Scene(device, meshes, materials, lights, manager);
    if (cameraLayers) {
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    }
    scene.camera.setPosition(new float3(0, 0, 3.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

for (const type of ["PathTracer", "MinimalPathTracer"] as const) {
    function createGraph(device: Device, scene: Scene, total = 2) {
        const graph = new RenderGraph(device, `A217-${type}`);
        graph.onResize(size, size);
        graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
        const properties = type === "PathTracer" ? { maxSurfaceBounces: total, useRussianRoulette: false } : { maxBounces: total };
        const tracer = graph.addPass(createPass(device, type, properties), "Trace");
        graph.addEdge("V.vbuffer", "Trace.vbuffer");
        graph.markOutput("Trace.color");
        graph.setScene(scene);
        const render = async (limit: number) => {
            tracer.setProperties(new Properties({ maxTransparentBounces: limit }));
            graph.execute(device.renderContext);
            return (await readOutput(device, graph, "Trace.color"))[center]!;
        };
        return render;
    }

    gpuTest(`A217.${type}.accumulatesAlphaShadowTransmittance`, async ({ device }) => {
        const clear = await createGraph(device, await makeScene(device, 0, false))(2);
        const render = createGraph(device, await makeScene(device, 0.5, false));
        const blended = await render(2);
        const limited = await render(1);
        console.log(`# A217_${type}_SHADOW clear=${clear} twoLayers=${blended} limited=${limited}`);
        expectEq(clear > 0.01, true, "unattenuated light reaches the receiver");
        expectEq(Math.abs(blended / clear - 0.25) < 0.005, true, "two 50% BLEND layers transmit one quarter of the light");
        expectEq(limited < 1e-5, true, "exhausting the transparent shadow budget blocks the light");
    });

    gpuTest(`A217.${type}.cameraAlphaUsesItsOwnBudget`, async ({ device }) => {
        const render = createGraph(device, await makeScene(device, 0, true), 0);
        const open = await render(2);
        const limited = await render(1);
        console.log(`# A217_${type}_CAMERA open=${open} limited=${limited}`);
        expectEq(open > 0.98, true, "two zero-opacity primary layers pass the camera ray without spending a surface bounce");
        expectEq(limited < 1e-5, true, "the camera ray cannot skip a second layer when only one null event is allowed");
    });
    const cases = [
        { shadowLayers: 0, cap: 0, cycles: 0.00444838 },
        { shadowLayers: 0, cap: 1, cycles: 1 },
        { shadowLayers: 1, cap: 1, cycles: 0.00222419 },
        { shadowLayers: 1, cap: 2, cycles: 0.5 },
        { shadowLayers: 2, cap: 2, cycles: 0.00111210 },
        { shadowLayers: 2, cap: 3, cycles: 0.25 },
    ] as const;
    for (const { shadowLayers, cap, cycles } of cases) {
        gpuTest(`A217.${type}.alphaBudgetBoundaryMatchesCycles.shadow${shadowLayers}.cap${cap}`, async ({ device }) => {
            // Cycles 4.4.3 CPU, 1024 SPP. Normalize by the unobstructed center because the renderers use different point-light units.
            const clear = await createGraph(device, await makeScene(device, 0.5, false, false, 0), 8)(0);
            expectEq(clear > 0.01, true, "unobstructed receiver is lit");
            const render = createGraph(device, await makeScene(device, 0.5, false, true, shadowLayers), 8);
            const relative = await render(cap) / clear;
            console.log(`# A217_ALPHA_BOUNDARY ${type} camera=1 shadow=${shadowLayers} cap=${cap} actual=${relative} cycles=${cycles}`);
            expectEq(Math.abs(relative - cycles) < 0.006, true, "receiver and shadow paths match Cycles at the cap");
        });
    }
}
