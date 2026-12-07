/**
 * GPU test for A344 (G83 + G84):
 *  - G83: EXT_mesh_gpu_instancing places two instances of one quad mesh (left and right).
 *  - G84: KHR_animation_pointer animates material baseColorFactor (red -> green) and
 *    camera perspective yfov (wide -> zoomed in) across t=0 -> t=1 on GPU.
 */
import { GltfImporter } from "@web-falcor/falcor";
import { gpuTest, expectClose, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { principledEnergy } from "./principled-energy-ref.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kRoughness = 0.8;
// GBuffer.diffuseOpacity reports diffuse reflection albedo under the dielectric specular layer.
// The fixture samples are close to normal incidence, with glTF's default dielectric F0 of 0.04.
const kPrimaryDiffuseAlbedo = principledEnergy(0, [1, 1, 1], [0.04, 0.04, 0.04], kRoughness, 1).diffuseWeight;

function packBuffers(arrays: (Float32Array | Uint16Array)[]): { uri: string; byteLength: number; views: { buffer: number; byteOffset: number; byteLength: number }[] } {
    const total = arrays.reduce((s, a) => s + a.byteLength, 0);
    const merged = new Uint8Array(total);
    const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    let offset = 0;
    for (const arr of arrays) {
        merged.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), offset);
        views.push({ buffer: 0, byteOffset: offset, byteLength: arr.byteLength });
        offset += arr.byteLength;
    }
    let bin = "";
    for (let i = 0; i < merged.length; i++) bin += String.fromCharCode(merged[i]!);
    return { uri: `data:application/octet-stream;base64,${btoa(bin)}`, byteLength: total, views };
}

function makeA344TestGltf(): Uint8Array {
    // Unit quad centered at origin, facing +Z
    const pos = new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]);
    const norm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const idx = new Uint16Array([0, 1, 2, 0, 2, 3]);
    // Two GPU instances: left at (-0.8, 0, 0) and right at (+0.8, 0, 0)
    const instT = new Float32Array([-0.8, 0, 0, 0.8, 0, 0]);
    const times = new Float32Array([0, 1]);
    const baseColors = new Float32Array([1, 0, 0, 1, 0, 1, 0, 1]); // red -> green
    const yfovs = new Float32Array([Math.PI / 2, Math.PI / 4]); // wide -> zoomed in

    const packed = packBuffers([pos, norm, idx, instT, times, baseColors, yfovs]);
    const gltf = {
        asset: { version: "2.0" },
        extensionsUsed: ["EXT_mesh_gpu_instancing", "KHR_animation_pointer"],
        extensionsRequired: ["EXT_mesh_gpu_instancing"],
        scene: 0,
        scenes: [{ nodes: [0, 1] }],
        nodes: [
            { name: "CamNode", camera: 0, translation: [0, 0, 4] },
            {
                name: "InstancedQuads",
                mesh: 0,
                extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION: 3 } } },
            },
        ],
        cameras: [{ name: "AnimCam", type: "perspective", perspective: { yfov: Math.PI / 2, aspectRatio: 1, znear: 0.1, zfar: 50 } }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] }],
        materials: [{ pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 1], metallicFactor: 0, roughnessFactor: kRoughness } }],
        animations: [
            {
                samplers: [
                    { input: 4, output: 5, interpolation: "LINEAR" },
                    { input: 4, output: 6, interpolation: "LINEAR" },
                ],
                channels: [
                    { sampler: 0, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/pbrMetallicRoughness/baseColorFactor" } } } },
                    { sampler: 1, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/cameras/0/perspective/yfov" } } } },
                ],
            },
        ],
        buffers: [{ uri: packed.uri, byteLength: packed.byteLength }],
        bufferViews: packed.views,
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-0.5, -0.5, 0], max: [0.5, 0.5, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5123, count: 6, type: "SCALAR" },
            { bufferView: 3, componentType: 5126, count: 2, type: "VEC3" },
            { bufferView: 4, componentType: 5126, count: 2, type: "SCALAR" },
            { bufferView: 5, componentType: 5126, count: 2, type: "VEC4" },
            { bufferView: 6, componentType: 5126, count: 2, type: "SCALAR" },
        ],
    };
    return new TextEncoder().encode(JSON.stringify(gltf));
}

function countBrightPixels(rgba: Float32Array, channel: number): number {
    let n = 0;
    for (let i = 0; i < kSize * kSize; i++) if (rgba[i * 4 + channel]! > 0.5) n++;
    return n;
}

gpuTest("A344GltfInstancingAnimPointer.gpuInstancingAndMaterialCameraPointerAnimateOnGpu", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, makeA344TestGltf());
    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);

    // At t = 0: both left and right GPU instances are red, wide FOV (yfov = pi/2).
    scene.animate(0);
    graph.execute(device.renderContext);
    const frame0 = await readOutput(device, graph, "G.diffuseOpacity");

    const leftIdx = (32 * kSize + 25) * 4; // x = -0.8 at z=0, eye z=4, tan(pi/4)=1 -> ndc.x = -0.2 -> px ~25.6
    const rightIdx = (32 * kSize + 38) * 4; // ndc.x = +0.2 -> px ~38.4
    expectClose(frame0[leftIdx]!, kPrimaryDiffuseAlbedo, 0.002, "t=0 left instance red diffuse albedo");
    expectClose(frame0[leftIdx + 1]!, 0.0, 0.02, "t=0 left instance G=0");
    expectClose(frame0[rightIdx]!, kPrimaryDiffuseAlbedo, 0.002, "t=0 right instance red diffuse albedo");
    expectClose(frame0[rightIdx + 1]!, 0.0, 0.02, "t=0 right instance G=0");
    const redArea0 = countBrightPixels(frame0, 0);

    // At t = 0.999 (before loop wrap at duration=1.0): KHR_animation_pointer animates material to green and camera yfov to pi/4.
    const zoomTime = 0.999;
    scene.animate(zoomTime);
    graph.execute(device.renderContext);
    const frame1 = await readOutput(device, graph, "G.diffuseOpacity");

    // Zoomed-in positions: x = ±0.8 at z=0, eye z=4, tan(pi/8)=0.4142 -> ndc.x = ±0.483 -> px ~16.5 / 47.5
    const leftZoomIdx = (32 * kSize + 17) * 4;
    const rightZoomIdx = (32 * kSize + 47) * 4;
    expectClose(frame1[leftZoomIdx]!, 0.0, 0.02, "t=1 left instance R=0");
    expectClose(frame1[leftZoomIdx + 1]!, zoomTime * kPrimaryDiffuseAlbedo, 0.002, "t=1 left instance green diffuse albedo");
    expectClose(frame1[rightZoomIdx]!, 0.0, 0.02, "t=1 right instance R=0");
    expectClose(frame1[rightZoomIdx + 1]!, zoomTime * kPrimaryDiffuseAlbedo, 0.002, "t=1 right instance green diffuse albedo");
    const greenArea1 = countBrightPixels(frame1, 1);
    expectEq(greenArea1 > redArea0 * 3, true, `t=1 zoomed-in green area (${greenArea1}) > 3x t=0 wide red area (${redArea0})`);
});
