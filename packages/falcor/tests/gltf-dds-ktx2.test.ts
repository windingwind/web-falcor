/** CPU unit tests for A216 Fix 2: GltfImporter DDSLoader + KTX2Loader (MSFT_texture_dds & KHR_texture_basisu). */
import { describe, expect, it } from "vitest";
import { ResourceFormat } from "../src/Core/API/Formats.js";
import { ddsCompressedPayload } from "../src/Scene/Importer/DDSLoader.js";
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
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

/** Builds a minimal valid 4x4 DXT1 (BC1) DDS buffer with a constant RGB565 color. */
function makeBc1Dds(rgb565: number): ArrayBuffer {
    const buf = new ArrayBuffer(128 + 8);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true); // "DDS "
    dv.setUint32(4, 124, true); // header size
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000, true); // flags
    dv.setUint32(12, 4, true); // height
    dv.setUint32(16, 4, true); // width
    dv.setUint32(28, 1, true); // mipCount
    dv.setUint32(80, 0x4, true); // DDPF_FOURCC
    dv.setUint32(84, 0x31545844, true); // "DXT1"
    // BC1 block: c0 = rgb565, c1 = rgb565, all 16 indices = 0
    dv.setUint16(128, rgb565, true);
    dv.setUint16(130, rgb565, true);
    dv.setUint32(132, 0, true);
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
    const levelIndexSize = 24;
    const dataOffset = 80 + levelIndexSize;
    const buf = new ArrayBuffer(dataOffset + payload.byteLength);
    const bytes = new Uint8Array(buf);
    const dv = new DataView(buf);
    bytes.set(kKtx2Identifier, 0);
    dv.setUint32(12, vkFormat, true);
    dv.setUint32(16, 1, true); // typeSize
    dv.setUint32(20, width, true);
    dv.setUint32(24, height, true);
    dv.setUint32(28, 0, true); // pixelDepth
    dv.setUint32(32, 0, true); // layerCount
    dv.setUint32(36, 1, true); // faceCount
    dv.setUint32(40, 1, true); // levelCount
    dv.setUint32(44, supercompression, true);
    // Level 0 index entry at offset 80
    dv.setBigUint64(80, BigInt(dataOffset), true);
    dv.setBigUint64(88, BigInt(payload.byteLength), true);
    dv.setBigUint64(96, BigInt(uncompressedByteLength), true);
    bytes.set(payload, dataOffset);
    return buf;
}

describe("A216 Fix 2: DDS & KTX2 loaders wired to GltfImporter", () => {
    it("recognizes DDS magic and promotes BC1 sRGB/linear by material slot", async () => {
        const dds = makeBc1Dds(0xf800); // pure red in RGB565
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
        // Texture 0 registered for BaseColor (sRGB), texture 1 for MetalRough (linear)
        expect(manager.getGpuFormat(0)).toBe(ResourceFormat.BC1UnormSrgb);
        expect(manager.getGpuFormat(1)).toBe(ResourceFormat.BC1Unorm);
    });

    it("parses KTX 2.0 BC1 textures and promotes sRGB/linear correctly", async () => {
        const bc1Block = new Uint8Array(8);
        const dv = new DataView(bc1Block.buffer);
        dv.setUint16(0, 0x07e0, true); // pure green in RGB565
        dv.setUint16(2, 0x07e0, true);
        const buf = makeKtx2(131 /* VK_FORMAT_BC1_RGB_UNORM_BLOCK */, 4, 4, bc1Block);
        expect(hasKtx2Signature(new Uint8Array(buf))).toBe(true);

        const img = await parseKTX2(buf, false);
        expect(img.width).toBe(4);
        expect(img.height).toBe(4);
        expect(img.format).toBe(ResourceFormat.BC1Unorm);
        expect(ktx2CompressedPayload(img, true)?.format).toBe(ResourceFormat.BC1UnormSrgb);
        expect(ktx2CompressedPayload(img, false)?.format).toBe(ResourceFormat.BC1Unorm);
        const rgba = decodeKTX2ToRGBA(img);
        expect(rgba.rgba[0]).toBe(0);
        expect(rgba.rgba[1]).toBe(255);
        expect(rgba.rgba[2]).toBe(0);
    });

    it("decompresses ZLIB-supercompressed KTX 2.0 RGBA8 textures via DecompressionStream", async () => {
        const raw = new Uint8Array([255, 128, 64, 255, 10, 20, 30, 255, 0, 255, 0, 255, 0, 0, 255, 255]);
        const cs = new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"));
        const compressed = new Uint8Array(await new Response(cs).arrayBuffer());
        const buf = makeKtx2(37 /* VK_FORMAT_R8G8B8A8_UNORM */, 2, 2, compressed, Ktx2Supercompression.ZLIB, raw.byteLength);

        const img = await parseKTX2(buf, false);
        expect(img.format).toBe(ResourceFormat.RGBA8Unorm);
        expect(ktx2CompressedPayload(img, false)).toBeUndefined();
        expect(Array.from(img.levels[0]!.data)).toEqual(Array.from(raw));
    });

    it("throws KTX2UnsupportedError for BasisLZ / VK_FORMAT_UNDEFINED (P9 no silent fallback)", async () => {
        const dummy = new Uint8Array(16);
        const basisBuf = makeKtx2(0 /* VK_FORMAT_UNDEFINED */, 4, 4, dummy, Ktx2Supercompression.BasisLZ);
        await expect(parseKTX2(basisBuf, false)).rejects.toThrow(KTX2UnsupportedError);

        const uastcBuf = makeKtx2(0 /* VK_FORMAT_UNDEFINED */, 4, 4, dummy, Ktx2Supercompression.None);
        await expect(parseKTX2(uastcBuf, false)).rejects.toThrow(KTX2UnsupportedError);
    });
});
