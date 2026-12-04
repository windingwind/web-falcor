/** CPU unit tests for A216 Fix 2: GltfImporter DDSLoader + KTX2 container + extensionsRequired validation. */
import { describe, expect, it } from "vitest";
import { ResourceFormat } from "../src/Core/API/Formats.js";
import { ddsCompressedPayload, decodeDDSToRGBA, isDdsCpuDecodableFormat } from "../src/Scene/Importer/DDSLoader.js";
import {
    KTX2UnsupportedError,
    Ktx2Supercompression,
    decodeKTX2ToRGBA,
    hasKtx2Signature,
    kKtx2Identifier,
    ktx2CompressedPayload,
    parseKTX2,
} from "../src/Scene/Importer/KTX2Loader.js";
import { hasDdsSignature } from "../src/Scene/Importer/GltfTextureImage.js";
import { buildGltfMaterials } from "../src/Scene/Importer/GltfMaterialTextures.js";
import { GltfImporter, validateGltfExtensionsRequired } from "../src/Scene/Importer/GltfImporter.js";
import { deserializeScene, encodeTextureSources, serializeScene, type CacheableScene } from "../src/Scene/SceneCache.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

/** Builds a minimal valid 4x4 DXT1 (BC1) DDS buffer with a constant RGB565 color. */
function makeBc1Dds(rgb565: number): ArrayBuffer {
    const buf = new ArrayBuffer(128 + 8);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true); // "DDS "
    dv.setUint32(4, 124, true);
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000, true);
    dv.setUint32(12, 4, true);
    dv.setUint32(16, 4, true);
    dv.setUint32(28, 1, true);
    dv.setUint32(80, 0x4, true);
    dv.setUint32(84, 0x31545844, true); // "DXT1"
    dv.setUint16(128, rgb565, true);
    dv.setUint16(130, rgb565, true);
    dv.setUint32(132, 0, true);
    return buf;
}

/** Builds a minimal valid 4x4 DX10 DDS buffer with the given DXGI format and 16-byte block. */
function makeDx10Dds(dxgiFormat: number, blockBytes: Uint8Array): ArrayBuffer {
    const buf = new ArrayBuffer(148 + blockBytes.byteLength);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true);
    dv.setUint32(4, 124, true);
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000, true);
    dv.setUint32(12, 4, true);
    dv.setUint32(16, 4, true);
    dv.setUint32(28, 1, true);
    dv.setUint32(80, 0x4, true);
    dv.setUint32(84, 0x30315844, true); // "DX10"
    dv.setUint32(128, dxgiFormat, true);
    dv.setUint32(132, 3, true); // D3D10_RESOURCE_DIMENSION_TEXTURE2D
    dv.setUint32(140, 1, true); // arraySize
    new Uint8Array(buf, 148).set(blockBytes);
    return buf;
}

/** Builds a minimal valid KTX 2.0 buffer with one mip level. */
function makeKtx2(
    vkFormat: number,
    width: number,
    height: number,
    payload: Uint8Array,
    supercompression = Ktx2Supercompression.None,
    uncompressedByteLength = payload.byteLength,
): ArrayBuffer {
    const dataOffset = 80 + 24;
    const buf = new ArrayBuffer(dataOffset + payload.byteLength);
    const bytes = new Uint8Array(buf);
    const dv = new DataView(buf);
    bytes.set(kKtx2Identifier, 0);
    dv.setUint32(12, vkFormat, true);
    dv.setUint32(16, 1, true);
    dv.setUint32(20, width, true);
    dv.setUint32(24, height, true);
    dv.setUint32(28, 0, true);
    dv.setUint32(32, 0, true);
    dv.setUint32(36, 1, true);
    dv.setUint32(40, 1, true);
    dv.setUint32(44, supercompression, true);
    dv.setBigUint64(80, BigInt(dataOffset), true);
    dv.setBigUint64(88, BigInt(payload.byteLength), true);
    dv.setBigUint64(96, BigInt(uncompressedByteLength), true);
    bytes.set(payload, dataOffset);
    return buf;
}

describe("A216 Fix 2: DDS & KTX2 container support + extensionsRequired validation", () => {
    it("recognizes DDS magic and promotes BC1 sRGB/linear by material slot", async () => {
        const dds = makeBc1Dds(0xf800);
        expect(hasDdsSignature(new Uint8Array(dds))).toBe(true);
        expect(ddsCompressedPayload(dds, true)?.format).toBe(ResourceFormat.BC1UnormSrgb);
        expect(ddsCompressedPayload(dds, false)?.format).toBe(ResourceFormat.BC1Unorm);

        const manager = new TextureManager();
        const dummyBitmap = { width: 4, height: 4 } as unknown as ImageBitmap;
        const pixels = new Uint8Array(4 * 4 * 4).fill(255);
        await buildGltfMaterials(
            [
                {
                    name: "DdsMat",
                    pbrMetallicRoughness: {
                        baseColorTexture: { index: 0 },
                        metallicRoughnessTexture: { index: 0 },
                    },
                },
            ],
            [
                {
                    bitmap: dummyBitmap,
                    pixels,
                    compressed: (srgb) => ddsCompressedPayload(dds, srgb),
                    rawBytes: new Uint8Array(dds),
                    isDds: true,
                },
            ],
            manager,
            false,
            {},
        );
        expect(manager.getGpuFormat(0)).toBe(ResourceFormat.BC1UnormSrgb);
        expect(manager.getGpuFormat(1)).toBe(ResourceFormat.BC1Unorm);
    });

    it("decodes BC2/BC4 and produces non-zero opaque previews for BC7 (B5)", () => {
        // BC4 block with a0=200, a1=200, all indices 0 -> R=G=B=200, A=255
        const bc4 = new Uint8Array(8);
        bc4[0] = 200;
        bc4[1] = 200;
        const bc4Dds = makeDx10Dds(80 /* DXGI_FORMAT_BC4_UNORM */, bc4);
        const bc4Out = decodeDDSToRGBA(bc4Dds, false);
        expect(bc4Out.rgba[0]).toBe(200);
        expect(bc4Out.rgba[3]).toBe(255);

        // BC7 preview must be opaque (alpha=255, non-zero RGB) so alpha analysis is never distorted
        const bc7Dds = makeDx10Dds(98 /* DXGI_FORMAT_BC7_UNORM */, new Uint8Array(16));
        const bc7Out = decodeDDSToRGBA(bc7Dds, false);
        expect(bc7Out.rgba[0]).toBeGreaterThan(0);
        expect(bc7Out.rgba[3]).toBe(255);
    });

    it("parses KTX 2.0 BC1 + ZLIB RGBA8 and preserves full >512 resolution for uncompressed KTX2 (B3)", async () => {
        const bc1Block = new Uint8Array(8);
        const dv = new DataView(bc1Block.buffer);
        dv.setUint16(0, 0x07e0, true);
        dv.setUint16(2, 0x07e0, true);
        const buf = makeKtx2(131, 4, 4, bc1Block);
        expect(hasKtx2Signature(new Uint8Array(buf))).toBe(true);
        const img = await parseKTX2(buf, false);
        expect(ktx2CompressedPayload(img, true)?.format).toBe(ResourceFormat.BC1UnormSrgb);

        // Uncompressed 600x4 RGBA8 KTX2 decoded with maxDim=Infinity must NOT be capped at 512 (B3)
        const bigRaw = new Uint8Array(600 * 4 * 4).fill(180);
        const bigKtx2 = makeKtx2(37, 600, 4, bigRaw);
        const bigImg = await parseKTX2(bigKtx2, false);
        const full = decodeKTX2ToRGBA(bigImg, Infinity);
        expect(full.width).toBe(600);
        expect(full.height).toBe(4);

        // ZLIB supercompression roundtrip
        const raw = new Uint8Array([255, 128, 64, 255, 10, 20, 30, 255, 0, 255, 0, 255, 0, 0, 255, 255]);
        const cs = new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"));
        const compressed = new Uint8Array(await new Response(cs).arrayBuffer());
        const zBuf = makeKtx2(37, 2, 2, compressed, Ktx2Supercompression.ZLIB, raw.byteLength);
        const zImg = await parseKTX2(zBuf, false);
        expect(Array.from(zImg.levels[0]!.data)).toEqual(Array.from(raw));
    });

    it("persists BC and RGBA8 KTX2 flags and bytes through full SceneCache serializeScene -> deserializeScene round-trip (K1)", async () => {
        const bc1Ktx2 = new Uint8Array(makeKtx2(131, 4, 4, new Uint8Array(8)));
        const rgba8Ktx2 = new Uint8Array(makeKtx2(37, 2, 2, new Uint8Array(16).fill(200)));
        const manager = new TextureManager();
        manager.addTexture({ bitmap: { width: 4, height: 4 } as unknown as ImageBitmap, srgb: true, bytes: bc1Ktx2, ktx2: true });
        manager.addTexture({ bitmap: { width: 2, height: 2 } as unknown as ImageBitmap, srgb: false, bytes: rgba8Ktx2, ktx2: true });
        const encoded = await encodeTextureSources(manager);
        expect(encoded.map((e) => e.ktx2)).toEqual([true, true]);

        const scene: CacheableScene = {
            meshes: [],
            materials: [],
            lights: [],
            nodes: [],
            cameras: [],
            selectedCamera: 0,
            animatedCamera: -1,
            textures: encoded,
            curves: [],
            animations: [],
            weightTracks: [],
            sdfGrids: { recipes: [], instances: [] },
            gridVolumes: [],
        };
        const reopened = deserializeScene(serializeScene(scene));
        expect(reopened.textures).toHaveLength(2);
        expect(reopened.textures[0]!.ktx2).toBe(true);
        expect(reopened.textures[0]!.srgb).toBe(true);
        expect(Array.from(reopened.textures[0]!.png)).toEqual(Array.from(bc1Ktx2));
        expect(reopened.textures[1]!.ktx2).toBe(true);
        expect(reopened.textures[1]!.srgb).toBe(false);
        expect(Array.from(reopened.textures[1]!.png)).toEqual(Array.from(rgba8Ktx2));
    });

    it("keeps BLEND alphaMode on BC7 baseColor textures whose CPU preview is non-exact (K2)", async () => {
        const bc7Dds = makeDx10Dds(98 /* DXGI_FORMAT_BC7_UNORM */, new Uint8Array(16));
        expect(isDdsCpuDecodableFormat(ResourceFormat.BC7Unorm)).toBe(false);
        expect(isDdsCpuDecodableFormat(ResourceFormat.BC1Unorm)).toBe(true);
        const manager = new TextureManager();
        const mats = await buildGltfMaterials(
            [
                {
                    name: "Bc7BlendGlass",
                    alphaMode: "BLEND",
                    pbrMetallicRoughness: { baseColorTexture: { index: 0 } },
                },
            ],
            [
                {
                    bitmap: { width: 4, height: 4 } as unknown as ImageBitmap,
                    // Placeholder preview has alpha=255, but previewExact=false MUST keep BLEND intact (K2).
                    pixels: new Uint8Array(4 * 4 * 4).fill(255),
                    compressed: (srgb) => ddsCompressedPayload(bc7Dds, srgb),
                    rawBytes: new Uint8Array(bc7Dds),
                    isDds: true,
                    previewExact: false,
                },
            ],
            manager,
            false,
            {},
        );
        expect(mats[0]!.header?.alphaBlend).toBe(true);
        expect(manager.getSource(0)?.previewExact).toBe(false);
    });

    it("enforces glTF extensionsRequired (rejects KHR_texture_basisu when required) and validates KTX2 truncation (B1/B2/R7)", async () => {
        expect(() => validateGltfExtensionsRequired(["MSFT_texture_dds", "KHR_lights_punctual"])).not.toThrow();
        expect(() => validateGltfExtensionsRequired(["KHR_texture_basisu"])).toThrow(/unsupported required glTF extension.*KHR_texture_basisu/);

        // End-to-end GltfImporter rejects a glTF with KHR_texture_basisu in extensionsRequired
        const gltf = new TextEncoder().encode(
            JSON.stringify({ asset: { version: "2.0" }, extensionsRequired: ["KHR_texture_basisu"] }),
        );
        await expect(GltfImporter.parseToDescs(gltf, "", new TextureManager())).rejects.toThrow(/KHR_texture_basisu/);

        // BasisLZ / VK_FORMAT_UNDEFINED throws KTX2UnsupportedError
        const basisBuf = makeKtx2(0, 4, 4, new Uint8Array(16), Ktx2Supercompression.BasisLZ);
        await expect(parseKTX2(basisBuf, false)).rejects.toThrow(KTX2UnsupportedError);

        // Truncated uncompressed RGBA8 level data throws explicit error (R7)
        const truncBuf = makeKtx2(37, 4, 4, new Uint8Array(8), Ktx2Supercompression.None, 8);
        await expect(parseKTX2(truncBuf, false)).rejects.toThrow(/truncated/);
    });
});
