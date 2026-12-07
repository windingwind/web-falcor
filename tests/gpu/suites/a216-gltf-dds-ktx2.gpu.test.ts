/**
 * GPU tests for A216 Fix 2:
 *  1. GltfImporter loads a .gltf referencing a BC1 .dds texture (MSFT_texture_dds & direct .dds URI)
 *     and uploads native BC1UnormSrgb blocks to WebGPU without CPU decompression.
 *  2. GltfImporter loads a .gltf using KHR_texture_basisu pointing to a KTX 2.0 BC1 texture
 *     and shades accurately on GPU.
 */
import {
    GltfImporter,
    LightType,
    ResourceFormat,
    Scene,
    TextureManager,
    float3,
    kKtx2Identifier,
} from "@web-falcor/falcor";
import { gpuTest, expectEq, expectClose } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { principledEnergy } from "./principled-energy-ref.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kRoughness = 0.8;
// GBuffer.diffuseOpacity reports diffuse reflection albedo under the dielectric specular layer.
// The fixture samples are close to normal incidence, with glTF's default dielectric F0 of 0.04.
const kPrimaryDiffuseAlbedo = principledEnergy(0, [1, 1, 1], [0.04, 0.04, 0.04], kRoughness, 1).diffuseWeight;

function toBase64(bytes: Uint8Array): string {
    let s = "";
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]!);
    return btoa(s);
}

function makeBc1DdsBytes(rgb565: number): Uint8Array {
    const buf = new ArrayBuffer(128 + 8);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true);
    dv.setUint32(4, 124, true);
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000, true);
    dv.setUint32(12, 4, true);
    dv.setUint32(16, 4, true);
    dv.setUint32(28, 1, true);
    dv.setUint32(80, 0x4, true);
    dv.setUint32(84, 0x31545844, true); // DXT1
    dv.setUint16(128, rgb565, true);
    dv.setUint16(130, rgb565, true);
    dv.setUint32(132, 0, true);
    return new Uint8Array(buf);
}

function makeBc1Ktx2Bytes(rgb565: number): Uint8Array {
    const dataOffset = 80 + 24;
    const buf = new ArrayBuffer(dataOffset + 8);
    const bytes = new Uint8Array(buf);
    const dv = new DataView(buf);
    bytes.set(kKtx2Identifier, 0);
    dv.setUint32(12, 131, true); // VK_FORMAT_BC1_RGB_UNORM_BLOCK
    dv.setUint32(16, 1, true);
    dv.setUint32(20, 4, true);
    dv.setUint32(24, 4, true);
    dv.setUint32(36, 1, true);
    dv.setUint32(40, 1, true);
    dv.setBigUint64(80, BigInt(dataOffset), true);
    dv.setBigUint64(88, 8n, true);
    dv.setBigUint64(96, 8n, true);
    dv.setUint16(dataOffset, rgb565, true);
    dv.setUint16(dataOffset + 2, rgb565, true);
    dv.setUint32(dataOffset + 4, 0, true);
    return bytes;
}

/** Builds a minimal glTF 2.0 quad facing +Z with one textured material. */
function makeQuadGltf(textureEntry: Record<string, unknown>, imageBytes: Uint8Array, mimeType: string): Uint8Array {
    const pos = new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
    const norm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const uv = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
    const idx = new Uint16Array([0, 1, 2, 0, 2, 3]);
    const bin = new Uint8Array(pos.byteLength + norm.byteLength + uv.byteLength + idx.byteLength);
    let o = 0;
    bin.set(new Uint8Array(pos.buffer), o); o += pos.byteLength;
    bin.set(new Uint8Array(norm.buffer), o); o += norm.byteLength;
    bin.set(new Uint8Array(uv.buffer), o); o += uv.byteLength;
    bin.set(new Uint8Array(idx.buffer), o);

    const gltf = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
        materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: kRoughness } }],
        textures: [textureEntry],
        images: [{ uri: `data:${mimeType};base64,${toBase64(imageBytes)}`, mimeType }],
        buffers: [{ uri: `data:application/octet-stream;base64,${toBase64(bin)}`, byteLength: bin.byteLength }],
        bufferViews: [
            { buffer: 0, byteOffset: 0, byteLength: pos.byteLength },
            { buffer: 0, byteOffset: pos.byteLength, byteLength: norm.byteLength },
            { buffer: 0, byteOffset: pos.byteLength + norm.byteLength, byteLength: uv.byteLength },
            { buffer: 0, byteOffset: pos.byteLength + norm.byteLength + uv.byteLength, byteLength: idx.byteLength },
        ],
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 3, componentType: 5123, count: 6, type: "SCALAR" },
        ],
    };
    return new TextEncoder().encode(JSON.stringify(gltf));
}

gpuTest("A216GltfDdsKtx2.gltfWithDdsBc1BaseColorRendersOnGpu", async ({ device }) => {
    const dds = makeBc1DdsBytes(0xf800); // pure red (255, 0, 0) in RGB565
    const gltf = makeQuadGltf({ extensions: { MSFT_texture_dds: { source: 0 } } }, dds, "image/vnd-ms.dds");
    const manager = new TextureManager();
    const parsed = await GltfImporter.parseToDescs(gltf, "", manager);
    expectEq(manager.getGpuFormat(0), ResourceFormat.BC1UnormSrgb, "DDS baseColor uploads as native BC1UnormSrgb");

    const scene = new Scene(
        device,
        parsed.meshes,
        parsed.materials,
        [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) }],
        manager,
    );
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);
    graph.execute(device.renderContext);
    const diff = await readOutput(device, graph, "G.diffuseOpacity");
    const c = (32 * kSize + 32) * 4;
    expectClose(diff[c]!, kPrimaryDiffuseAlbedo, 0.002, "BC1 DDS red diffuse albedo");
    expectClose(diff[c + 1]!, 0.0, 0.02, "BC1 DDS red G=0");
    expectClose(diff[c + 2]!, 0.0, 0.02, "BC1 DDS red B=0");
});

gpuTest("A216GltfDdsKtx2.gltfWithKtx2Bc1ContainerRendersOnGpu", async ({ device }) => {
    const ktx2 = makeBc1Ktx2Bytes(0x07e0); // pure green (0, 255, 0) in RGB565
    // Direct KTX 2.0 container (non-BasisU BC1) — does not falsely wrap BC1 inside KHR_texture_basisu (A216 B1).
    const gltf = makeQuadGltf({ source: 0 }, ktx2, "image/ktx2");
    const manager = new TextureManager();
    const parsed = await GltfImporter.parseToDescs(gltf, "", manager);
    expectEq(manager.getGpuFormat(0), ResourceFormat.BC1UnormSrgb, "KTX2 BC1 baseColor uploads as native BC1UnormSrgb");

    const scene = new Scene(
        device,
        parsed.meshes,
        parsed.materials,
        [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) }],
        manager,
    );
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);
    graph.execute(device.renderContext);
    const diff = await readOutput(device, graph, "G.diffuseOpacity");
    const c = (32 * kSize + 32) * 4;
    expectClose(diff[c]!, 0.0, 0.02, "KTX2 BC1 green R=0");
    expectClose(diff[c + 1]!, kPrimaryDiffuseAlbedo, 0.002, "KTX2 BC1 green diffuse albedo");
    expectClose(diff[c + 2]!, 0.0, 0.02, "KTX2 BC1 green B=0");
});
