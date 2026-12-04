/** Public A217 ThinDielectric validation fixture for the shared A211/A217 implementation. */
import {
    EnvMap, MaterialType, RenderGraph, Scene, createPass, float2, float3, float4, type Device, type SceneMaterialDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 9;
const kCenter = (4 * kSize + 4) * 4;
const kEta = 1.5;
// Matched pre-ThinDielectric furnace on 3018fe11 at 16,384 spp, both view angles.
const kParentFurnace = 1.00635934;

function plane(z: number, normalZ: number, materialID: number, x = 0, halfWidth = 20) {
    return {
        materialID,
        vertices: [
            new float3(x - halfWidth, -20, z), new float3(x + halfWidth, -20, z),
            new float3(x + halfWidth, 20, z), new float3(x - halfWidth, 20, z),
        ].map((position, index) => ({
            position, normal: new float3(0, 0, normalZ), tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array(normalZ > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

async function measure(device: Device, angle: number, lightSide: 1 | 0 | -1, viewSide: 1 | -1 = 1) {
    const glass: SceneMaterialDesc = {
        name: "thin glass",
        header: { materialType: MaterialType.Standard, thinSurface: true, ior: kEta, doubleSided: true },
        basic: {
            baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 0, 0, 0),
            specularTransmission: 1, transmission: new float3(1, 1, 1),
        },
    };
    const emitter: SceneMaterialDesc = {
        name: "white card",
        header: { materialType: MaterialType.Standard, emissive: true },
        basic: { emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    const emitterZ = 4 * lightSide * viewSide;
    // Isolate straight-through transmission at grazing angles. A single-interface refracted ray misses this strip.
    const lightPlanes = lightSide === 0 ? [] : [
        plane(emitterZ, -Math.sign(emitterZ), 1, -4 * Math.tan(angle), lightSide === -1 ? 0.4 : 20),
    ];
    const scene = new Scene(device, [plane(0, 1, 0), ...lightPlanes], [glass, emitter], []);
    if (lightSide === 0) {
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    }
    scene.camera.setPosition(new float3(3 * Math.sin(angle), 0, viewSide * 3 * Math.cos(angle)));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A217 thin dielectric");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(createPass(device, "PathTracer", {
        samplesPerPixel: 16, maxSurfaceBounces: 1, maxTransmissionBounces: 1,
        useRussianRoulette: false, useNEE: false,
    }), "Trace");
    graph.addPass(createPass(device, "AccumulatePass", { enabled: true, precisionMode: "Single" }), "Accumulate");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    graph.addEdge("Trace.color", "Accumulate.input");
    graph.markOutput("Accumulate.output");
    graph.setScene(scene);
    for (let frame = 0; frame < 1024; frame++) {
        graph.execute(device.renderContext);
        if (frame % 32 === 31) await readOutput(device, graph, "Accumulate.output");
    }
    const result = await readOutput(device, graph, "Accumulate.output");
    return result[kCenter]!;
}

function twoInterfaceReflectance(angle: number) {
    const cosine = Math.cos(angle);
    const transmittedCosine = Math.sqrt(1 - (Math.sin(angle) / kEta) ** 2);
    const rs = (cosine - kEta * transmittedCosine) / (cosine + kEta * transmittedCosine);
    const rp = (kEta * cosine - transmittedCosine) / (kEta * cosine + transmittedCosine);
    const fresnel = (rs ** 2 + rp ** 2) / 2;
    return 2 * fresnel / (1 + fresnel);
}

gpuTest("A217.ThinDielectric.reflectionAndTransmission", async ({ device }) => {
    for (const angle of [0, Math.PI / 3]) {
        const reflection = await measure(device, angle, 1);
        const transmission = await measure(device, angle, -1);
        const furnace = await measure(device, angle, 0);
        const expected = twoInterfaceReflectance(angle);
        console.log(`# A217_THIN angle=${angle} R=${reflection} T=${transmission} furnace=${furnace} expectedR=${expected}`);
        expectEq(Math.abs(reflection - expected) < 0.01, true, "two-interface reflection");
        expectEq(Math.abs(transmission - (1 - expected)) < 0.016, true, "two-interface transmission");
        expectEq(Math.abs(furnace - 1) < 0.008, true, "absolute white furnace energy");
        expectEq(Math.abs(furnace - kParentFurnace) < 0.001, true, "the sheet preserves the parent furnace energy");
    }
});

gpuTest("A217.ThinDielectric.backFaceTransmitsWithoutRefraction", async ({ device }) => {
    const angle = Math.PI / 3;
    const transmission = await measure(device, angle, -1, -1);
    const expected = 1 - twoInterfaceReflectance(angle);
    console.log(`# A217_THIN_BACK angle=${angle} T=${transmission} expectedT=${expected}`);
    expectEq(Math.abs(transmission - expected) < 0.016, true, "the back face enters the same thin sheet");
});
