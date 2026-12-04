/**
 * Khronos KTX 2.0 (.ktx2) texture container parser (https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html)
 * for glTF KHR_texture_basisu and direct .ktx2 material images (A216).
 *
 * Supports:
 * - Direct GPU block-compressed formats: BC1–BC7 (VK_FORMAT_BC1_* through VK_FORMAT_BC7_*)
 * - Direct uncompressed 8-bit formats: R8, RG8, RGB8, RGBA8 (linear and sRGB)
 * - Supercompression: None (0) and ZLIB (3, via standard DecompressionStream("deflate"))
 *
 * Strictly rejects BasisLZ (1), Zstandard (2), and VK_FORMAT_UNDEFINED (BasisU UASTC/ETC1S)
 * with KTX2UnsupportedError rather than silently falling back (P9).
 */

import { ResourceFormat, isCompressedFormat } from "../../Core/API/Formats.js";
import { decodeDDSLevel } from "./DDSLoader.js";

/** Official 12-byte KTX 2.0 file identifier: «KTX 20»\r\n\x1A\n. */
export const kKtx2Identifier = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);

export const enum Ktx2Supercompression {
    None = 0,
    BasisLZ = 1,
    Zstandard = 2,
    ZLIB = 3,
}

/** Thrown when a KTX2 file uses a format or supercompression scheme that requires an external transcoder (e.g. BasisU). */
export class KTX2UnsupportedError extends Error {
    constructor(message: string) {
        super(message);
        this.name = "KTX2UnsupportedError";
    }
}

export interface KTX2Image {
    width: number;
    height: number;
    vkFormat: number;
    format: ResourceFormat;
    /** Mip levels in finest->coarsest order (index 0 = base mip). */
    levels: { data: Uint8Array; width: number; height: number }[];
}

/** True when `bytes` begins with the 12-byte KTX 2.0 file identifier. */
export function hasKtx2Signature(bytes: Uint8Array): boolean {
    if (bytes.byteLength < 12) return false;
    for (let i = 0; i < 12; i++) {
        if (bytes[i] !== kKtx2Identifier[i]) return false;
    }
    return true;
}

/** Maps a Vulkan VkFormat enum value to Falcor's ResourceFormat (promoting color formats to sRGB when requested). */
export function vkFormatToResourceFormat(vkFormat: number, srgb: boolean): ResourceFormat {
    switch (vkFormat) {
        case 0:
            throw new KTX2UnsupportedError("KTX2Loader: VK_FORMAT_UNDEFINED (Basis Universal UASTC/ETC1S) requires a BasisU transcoder");
        // Uncompressed 8-bit formats (converted to RGBA8 on parse)
        case 9: // VK_FORMAT_R8_UNORM
        case 16: // VK_FORMAT_R8G8_UNORM
        case 23: // VK_FORMAT_R8G8B8_UNORM
        case 37: // VK_FORMAT_R8G8B8A8_UNORM
            return srgb ? ResourceFormat.RGBA8UnormSrgb : ResourceFormat.RGBA8Unorm;
        case 29: // VK_FORMAT_R8G8B8_SRGB
        case 43: // VK_FORMAT_R8G8B8A8_SRGB
            return ResourceFormat.RGBA8UnormSrgb;
        // BC1 (RGB & RGBA)
        case 131: // VK_FORMAT_BC1_RGB_UNORM_BLOCK
        case 133: // VK_FORMAT_BC1_RGBA_UNORM_BLOCK
            return srgb ? ResourceFormat.BC1UnormSrgb : ResourceFormat.BC1Unorm;
        case 132: // VK_FORMAT_BC1_RGB_SRGB_BLOCK
        case 134: // VK_FORMAT_BC1_RGBA_SRGB_BLOCK
            return ResourceFormat.BC1UnormSrgb;
        // BC2
        case 135: // VK_FORMAT_BC2_UNORM_BLOCK
            return srgb ? ResourceFormat.BC2UnormSrgb : ResourceFormat.BC2Unorm;
        case 136: // VK_FORMAT_BC2_SRGB_BLOCK
            return ResourceFormat.BC2UnormSrgb;
        // BC3
        case 137: // VK_FORMAT_BC3_UNORM_BLOCK
            return srgb ? ResourceFormat.BC3UnormSrgb : ResourceFormat.BC3Unorm;
        case 138: // VK_FORMAT_BC3_SRGB_BLOCK
            return ResourceFormat.BC3UnormSrgb;
        // BC4 (single-channel data, always linear)
        case 139: // VK_FORMAT_BC4_UNORM_BLOCK
            return ResourceFormat.BC4Unorm;
        case 140: // VK_FORMAT_BC4_SNORM_BLOCK
            return ResourceFormat.BC4Snorm;
        // BC5 (two-channel data, always linear)
        case 141: // VK_FORMAT_BC5_UNORM_BLOCK
            return ResourceFormat.BC5Unorm;
        case 142: // VK_FORMAT_BC5_SNORM_BLOCK
            return ResourceFormat.BC5Snorm;
        // BC6H (HDR float, always linear)
        case 143: // VK_FORMAT_BC6H_UFLOAT_BLOCK
            return ResourceFormat.BC6HU16;
        case 144: // VK_FORMAT_BC6H_SFLOAT_BLOCK
            return ResourceFormat.BC6HS16;
        // BC7
        case 145: // VK_FORMAT_BC7_UNORM_BLOCK
            return srgb ? ResourceFormat.BC7UnormSrgb : ResourceFormat.BC7Unorm;
        case 146: // VK_FORMAT_BC7_SRGB_BLOCK
            return ResourceFormat.BC7UnormSrgb;
        default:
            throw new KTX2UnsupportedError(`KTX2Loader: unsupported VkFormat ${vkFormat}`);
    }
}

function expandUncompressedToRgba8(src: Uint8Array, vkFormat: number, width: number, height: number): Uint8Array {
    const count = width * height;
    const bpp = vkFormat === 9 ? 1 : vkFormat === 16 ? 2 : vkFormat === 23 || vkFormat === 29 ? 3 : 4;
    const expected = count * bpp;
    if (src.byteLength < expected) {
        throw new Error(`KTX2Loader: level data truncated (${src.byteLength} < ${expected} bytes for ${width}x${height} VkFormat ${vkFormat})`);
    }
    if (vkFormat === 37 || vkFormat === 43) return src.byteLength === expected ? src : src.subarray(0, expected);
    const out = new Uint8Array(count * 4);
    if (vkFormat === 9) {
        for (let i = 0; i < count; i++) {
            const v = src[i]!;
            out[i * 4] = v;
            out[i * 4 + 1] = v;
            out[i * 4 + 2] = v;
            out[i * 4 + 3] = 255;
        }
    } else if (vkFormat === 16) {
        for (let i = 0; i < count; i++) {
            out[i * 4] = src[i * 2]!;
            out[i * 4 + 1] = src[i * 2 + 1]!;
            out[i * 4 + 2] = 0;
            out[i * 4 + 3] = 255;
        }
    } else if (vkFormat === 23 || vkFormat === 29) {
        for (let i = 0; i < count; i++) {
            out[i * 4] = src[i * 3]!;
            out[i * 4 + 1] = src[i * 3 + 1]!;
            out[i * 4 + 2] = src[i * 3 + 2]!;
            out[i * 4 + 3] = 255;
        }
    }
    return out;
}

async function decompressZlib(compressed: Uint8Array): Promise<Uint8Array> {
    const stream = new Blob([compressed as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream("deflate"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Parses a KTX 2.0 buffer according to the Khronos KTX 2.0 specification.
 * `srgb` promotes linear color formats (RGBA8, BC1, BC2, BC3, BC7) to their sRGB variants;
 * data formats (BC4, BC5, BC6H) remain linear.
 */
export async function parseKTX2(buffer: ArrayBuffer, srgb: boolean): Promise<KTX2Image> {
    const bytes = new Uint8Array(buffer);
    if (bytes.byteLength < 80 || !hasKtx2Signature(bytes)) {
        throw new Error("KTX2Loader: not a KTX 2.0 file");
    }
    const dv = new DataView(buffer);
    const vkFormat = dv.getUint32(12, true);
    const width = dv.getUint32(20, true);
    const height = Math.max(1, dv.getUint32(24, true));
    const pixelDepth = dv.getUint32(28, true);
    const layerCount = dv.getUint32(32, true);
    const faceCount = dv.getUint32(36, true);
    const levelCount = Math.max(1, dv.getUint32(40, true));
    const supercompressionScheme = dv.getUint32(44, true);

    if (width === 0) throw new Error("KTX2Loader: invalid pixelWidth 0");
    if (pixelDepth > 1 || layerCount > 1 || faceCount > 1) {
        throw new KTX2UnsupportedError(`KTX2Loader: 3D/array/cubemap textures are not supported (depth=${pixelDepth}, layers=${layerCount}, faces=${faceCount})`);
    }
    if (supercompressionScheme === Ktx2Supercompression.BasisLZ) {
        throw new KTX2UnsupportedError("KTX2Loader: BasisLZ supercompression requires a BasisU transcoder");
    }
    if (supercompressionScheme === Ktx2Supercompression.Zstandard) {
        throw new KTX2UnsupportedError("KTX2Loader: Zstandard supercompression is not supported");
    }
    if (supercompressionScheme !== Ktx2Supercompression.None && supercompressionScheme !== Ktx2Supercompression.ZLIB) {
        throw new KTX2UnsupportedError(`KTX2Loader: unsupported supercompressionScheme ${supercompressionScheme}`);
    }

    const format = vkFormatToResourceFormat(vkFormat, srgb);
    const compressed = isCompressedFormat(format);
    const levelIndexEnd = 80 + levelCount * 24;
    if (bytes.byteLength < levelIndexEnd) {
        throw new Error("KTX2Loader: truncated level index");
    }

    const levels: KTX2Image["levels"] = [];
    let w = width;
    let h = height;
    for (let m = 0; m < levelCount; m++) {
        const entry = 80 + m * 24;
        const byteOffset = Number(dv.getBigUint64(entry, true));
        const byteLength = Number(dv.getBigUint64(entry + 8, true));
        const uncompressedByteLength = Number(dv.getBigUint64(entry + 16, true));
        if (byteOffset + byteLength > bytes.byteLength) {
            throw new Error(`KTX2Loader: level ${m} out of bounds (${byteOffset} + ${byteLength} > ${bytes.byteLength})`);
        }
        const slice = bytes.subarray(byteOffset, byteOffset + byteLength);
        const raw = supercompressionScheme === Ktx2Supercompression.ZLIB ? await decompressZlib(slice) : slice;
        if (uncompressedByteLength > 0 && raw.byteLength !== uncompressedByteLength) {
            throw new Error(`KTX2Loader: level ${m} uncompressed size mismatch (${raw.byteLength} !== ${uncompressedByteLength})`);
        }
        const data = compressed ? raw : expandUncompressedToRgba8(raw, vkFormat, w, h);
        levels.push({ data, width: w, height: h });
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
    }

    return { width, height, vkFormat, format, levels };
}

/**
 * Returns the GPU block-compressed mip payload for a parsed KTX2 image with slot-specific sRGB promotion,
 * or undefined if the KTX2 stores an uncompressed format.
 */
export function ktx2CompressedPayload(
    img: KTX2Image,
    srgb: boolean,
): { format: ResourceFormat; width: number; height: number; levels: Uint8Array[] } | undefined {
    const format = vkFormatToResourceFormat(img.vkFormat, srgb);
    if (!isCompressedFormat(format)) return undefined;
    return { format, width: img.width, height: img.height, levels: img.levels.map((l) => l.data) };
}

/** Decodes a bounded mip level of a parsed KTX2 image to RGBA8 for CPU analysis and ImageBitmap fallback. */
export function decodeKTX2ToRGBA(img: KTX2Image, maxDim = 512): { width: number; height: number; rgba: Uint8Array } {
    let level = img.levels[0]!;
    for (const lv of img.levels) {
        if (Math.max(lv.width, lv.height) <= maxDim) {
            level = lv;
            break;
        }
        level = lv;
    }
    if (Math.max(level.width, level.height) > maxDim && img.levels.length > 1) {
        level = img.levels[img.levels.length - 1]!;
    }
    return decodeDDSLevel({ data: level.data, format: img.format, width: level.width, height: level.height });
}
