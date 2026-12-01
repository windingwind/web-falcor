/**
 * Two-sided emission in the path tracer (A90): glTF emissive triangles emit from both faces
 * (MaterialHeader.twoSidedEmission; StandardMaterial emitsTowardViewer; Blender Cycles renders and samples emission
 * on both sides). Light sampling (NEE, EmissiveLightSamplerHelpers |cos|) and the light BVH (orientation weight with
 * |cos| under SCENE_HAS_TWO_SIDED_EMISSION) treat back faces as emitters too, so BSDF hits and NEE agree and the MIS
 * sum is unbiased. Check: an emissive quad lighting a diffuse floor converges to the same floor radiance whether its
 * front or its back faces the floor, with every emissive sampler (512 spp: 32 frames x 16).
 */
import { RenderGraph, Scene, TextureManager, createPass, float2, float3, float4, type Device } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { log } from "./stylize-helpers.js";

const kSize = 64;

/** Quad in the plane y = h, half size s; `down` = geometric normal -y (winding), else +y. */
function quadY(materialID: number, h: number, s: number, down: boolean) {
    const p = [new float3(-s, h, -s), new float3(s, h, -s), new float3(s, h, s), new float3(-s, h, s)];
    const n = new float3(0, down ? -1 : 1, 0);
    return {
        materialID,
        vertices: p.map((position, i) => ({ position, normal: n, tangent: new float4(1, 0, 0, 1), texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0) })),
        // (0,1,2) with these positions winds to a -y normal.
        indices: new Uint32Array(down ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

async function floorRadiance(device: Device, lightFacesFloor: boolean, sampler: string): Promise<number> {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { name: "floor", pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 } },
        { name: "emitter", pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 1, roughnessFactor: 1 }, emissiveFactor: [1, 1, 1], doubleSided: false },
    ] as unknown as GltfMaterialInput[], [], manager);
    const scene = new Scene(device, [quadY(0, 0, 4, false), quadY(1, 1, 0.5, lightFacesFloor)], materials, [], manager);
    // Low camera: the floor under the emitter is in view, the emitter itself (y = 1) is above the frustum.
    scene.camera.setPosition(new float3(0, 0.3, 2));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, `TwoSidedEmission${lightFacesFloor ? "Front" : "Back"}${sampler}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "V");
    graph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 16, maxDiffuseBounces: 1, emissiveSampler: sampler }), "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    graph.markOutput("PT.color");
    graph.setScene(scene);
    // 32 frames x 16 spp (PathTracer allows at most 16 per frame; each frame draws new samples).
    let sum = 0, n = 0;
    for (let frame = 0; frame < 32; frame++) {
        graph.execute(device.renderContext);
        const c = new Float32Array((await device.renderContext.readTextureSubresource(graph.getOutput("PT.color")!)).slice().buffer);
        for (let y = kSize / 2 - 8; y < kSize / 2 + 8; y++) for (let x = kSize / 2 - 8; x < kSize / 2 + 8; x++) { sum += c[(y * kSize + x) * 4]!; n++; }
    }
    return sum / n;
}

gpuTest("TwoSidedEmission.backFaceLightsLikeFrontFace", async ({ device }) => {
    for (const sampler of ["LightBVH", "Power", "Uniform"]) {
        const front = await floorRadiance(device, true, sampler);
        const back = await floorRadiance(device, false, sampler);
        log(`${sampler}: floor radiance lit by the emitter front ${front.toFixed(5)}, back ${back.toFixed(5)}`);
        expectEq(front > 1e-3, true, `${sampler}: the emitter lights the floor`);
        expectEq(Math.abs(back - front) / front < 0.03, true, `${sampler}: back face lights the floor like the front face (${front}, ${back})`);
    }
});
