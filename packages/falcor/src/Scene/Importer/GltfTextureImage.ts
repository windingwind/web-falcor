/**
 * Decode glTF material images (PNG, JPEG, WebP, TGA, DDS, KTX2) while retaining
 * unassociated source RGBA. Browser image surfaces can erase RGB at alpha zero;
 * those bytes still matter for OPAQUE, normal, metallic/roughness and emissive textures.
 */
import type { MaterialTextureSampler } from "../Material/MaterialTextureSampler.js";
import { convertIndexedToRgb, decode, hasPngSignature } from "fast-png";
import type { ResourceFormat } from "../../Core/API/Formats.js";
import { decodeTGA } from "../../Utils/Image/TGADecoder.js";
import { Logger } from "../../Utils/Logger.js";
import { ddsCompressedPayload, decodeDDSToRGBA, isDdsCpuDecodableFormat, parseDDS } from "./DDSLoader.js";
import { decodeKTX2ToRGBA, hasKtx2Signature, ktx2CompressedPayload, parseKTX2 } from "./KTX2Loader.js";

/** GPU block-compressed mip payload (DDS / KTX2). */
export interface GltfCompressedPayload {
    readonly format: ResourceFormat;
    readonly width: number;
    readonly height: number;
    readonly levels: Uint8Array[];
}

/** The bitmap supports material upload; original pixels support exact role baking. */
export interface GltfDecodedTexture {
    readonly sampler?: MaterialTextureSampler;
    readonly bitmap: ImageBitmap;
    readonly pixels: Uint8Array<ArrayBuffer>;
    /** Returns the GPU-native BC1–BC7 mip chain for the given sRGB slot semantics, when backed by DDS or KTX2. */
    readonly compressed?: (srgb: boolean) => GltfCompressedPayload | undefined;
    /** Raw DDS/KTX2 file bytes (retained for SceneCache lossless persistence). */
    readonly rawBytes?: Uint8Array;
    /** True when backed by a DirectDraw Surface (.dds) file. */
    readonly isDds?: boolean;
    /** True when backed by a KTX 2.0 (.ktx2) container file. */
    readonly isKtx2?: boolean;
    /** False when CPU `pixels`/`bitmap` are not exact texels (BC6H/BC7): skip alpha-blend demotion and over-budget fallback (A216 K2). */
    readonly previewExact?: boolean;
}

/** True when `bytes` begins with the 4-byte DirectDraw Surface magic ("DDS "). */
export function hasDdsSignature(bytes: Uint8Array): boolean {
    return bytes.byteLength >= 4 && bytes[0] === 0x44 && bytes[1] === 0x44 && bytes[2] === 0x53 && bytes[3] === 0x20;
}

/** True when `bytes` begins with the 12-byte RIFF/WEBP container header (`RIFF....WEBP`). */
export function hasWebpSignature(bytes: Uint8Array): boolean {
    return (
        bytes.byteLength >= 12 &&
        bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
        bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50
    );
}

const kTgaFooterSignature = "TRUEVISION-XFILE.\0";
const kTgaMimeTypes = new Set(["image/x-tga", "image/tga", "image/x-targa"]);

/** True when `bytes` ends with the TGA 2.0 footer signature ("TRUEVISION-XFILE.\0"). */
export function hasTgaFooterSignature(bytes: Uint8Array): boolean {
    if (bytes.byteLength < 44) return false;
    const start = bytes.byteLength - kTgaFooterSignature.length;
    for (let i = 0; i < kTgaFooterSignature.length; i++) {
        if (bytes[start + i] !== kTgaFooterSignature.charCodeAt(i)) return false;
    }
    return true;
}

/** True when MIME type, filename label, or TGA 2.0 footer identifies a Truevision TGA image. */
export function isTgaImage(bytes: Uint8Array, mimeType?: string, label?: string): boolean {
    const cleanMime = mimeType?.split(";")[0]?.trim().toLowerCase();
    if (cleanMime && kTgaMimeTypes.has(cleanMime)) return true;
    if (label) {
        const cleanLabel = label.split(/[?#]/)[0]!.toLowerCase();
        if (cleanLabel.endsWith(".tga")) return true;
    }
    return hasTgaFooterSignature(bytes);
}

/** Decodes a TGA image into tightly packed top-left RGBA8 without premultiplication. */
export function decodeGltfTgaPixels(bytes: Uint8Array): { width: number; height: number; pixels: Uint8Array<ArrayBuffer> } {
    const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    const tga = decodeTGA(buf);
    const pixels = new Uint8Array(tga.rgba.byteLength);
    pixels.set(tga.rgba);
    return { width: tga.width, height: tga.height, pixels };
}

const kRgbaChannels = 4;
const kByteMaximum = 255;

/** Convert PNG samples to the engine's RGBA8 texture representation, without premultiplication. */
export function decodeGltfPngPixels(bytes: Uint8Array): { width: number; height: number; pixels: Uint8Array<ArrayBuffer> } {
    const png = decode(bytes, { checkCrc: true });
    const indexed = png.palette !== undefined;
    const samples = indexed ? convertIndexedToRgb(png) : png.data;
    const channels = indexed ? png.palette![0]!.length : png.channels;
    const depth = indexed ? 8 : png.depth;
    const maximum = (1 << depth) - 1;
    const pixels = new Uint8Array(png.width * png.height * kRgbaChannels);
    for (let y = 0; y < png.height; y++) {
        for (let x = 0; x < png.width; x++) {
            const pixel = y * png.width + x;
            const offset = pixel * channels;
            let red: number,
                green: number,
                blue: number,
                alpha = maximum;
            if (depth < 8) {
                // Low-depth non-indexed PNGs are packed grayscale, padded by row.
                const rowBytes = Math.ceil((png.width * depth) / 8);
                const bit = x * depth;
                red = (samples[y * rowBytes + Math.floor(bit / 8)]! >> (8 - depth - (bit % 8))) & maximum;
                green = blue = red;
            } else if (channels <= 2) {
                red = green = blue = samples[offset]!;
                if (channels === 2) alpha = samples[offset + 1]!;
            } else {
                red = samples[offset]!;
                green = samples[offset + 1]!;
                blue = samples[offset + 2]!;
                if (channels === 4) alpha = samples[offset + 3]!;
            }
            if (!indexed && png.transparency && (channels === 1 || channels === 3)) {
                const transparent =
                    channels === 1
                        ? red === png.transparency[0]
                        : red === png.transparency[0] && green === png.transparency[1] && blue === png.transparency[2];
                if (transparent) alpha = 0;
            }
            pixels[pixel * kRgbaChannels] = Math.round((red * kByteMaximum) / maximum);
            pixels[pixel * kRgbaChannels + 1] = Math.round((green * kByteMaximum) / maximum);
            pixels[pixel * kRgbaChannels + 2] = Math.round((blue * kByteMaximum) / maximum);
            pixels[pixel * kRgbaChannels + 3] = Math.round((alpha * kByteMaximum) / maximum);
        }
    }
    return { width: png.width, height: png.height, pixels };
}

/** Decodes glTF material images: PNG, JPEG, WebP (EXT_texture_webp), TGA, DDS (MSFT_texture_dds), and KTX2 (KHR_texture_basisu). */
export async function decodeGltfTextureImage(blob: Blob, label = "<unnamed>"): Promise<GltfDecodedTexture> {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let decodeBlob = blob;
    if (hasDdsSignature(bytes)) {
        const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        const parsedDds = parseDDS(buf, false); // validate header eagerly
        const hasCompressed = ddsCompressedPayload(buf, false) !== undefined;
        // Uncompressed DDS uses bitmap as the actual GPU texture — decode full-res mip 0 (never cap at 512, A216 B3).
        const preview = decodeDDSToRGBA(buf, false, hasCompressed ? 512 : Infinity);
        const pixels = new Uint8Array(preview.rgba);
        const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(pixels), preview.width, preview.height), {
            premultiplyAlpha: "none",
            colorSpaceConversion: "none",
        });
        return {
            bitmap,
            pixels,
            compressed: (srgb) => ddsCompressedPayload(buf, srgb),
            rawBytes: bytes,
            isDds: true,
            previewExact: isDdsCpuDecodableFormat(parsedDds.format),
        };
    }
    if (hasKtx2Signature(bytes)) {
        const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        const parsed = await parseKTX2(buf, false);
        const hasCompressed = ktx2CompressedPayload(parsed, false) !== undefined;
        // Uncompressed KTX2 uses bitmap as the actual GPU texture — decode full-res mip 0 (never cap at 512, A216 B3).
        const preview = decodeKTX2ToRGBA(parsed, hasCompressed ? 512 : Infinity);
        const pixels = new Uint8Array(preview.rgba);
        const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(pixels), preview.width, preview.height), {
            premultiplyAlpha: "none",
            colorSpaceConversion: "none",
        });
        return {
            bitmap,
            pixels,
            compressed: (srgb) => ktx2CompressedPayload(parsed, srgb),
            rawBytes: bytes,
            isKtx2: true,
            previewExact: isDdsCpuDecodableFormat(parsed.format),
        };
    }
    if (hasPngSignature(bytes)) {
        let decoded: { width: number; height: number; pixels: Uint8Array<ArrayBuffer> } | undefined;
        try {
            decoded = decodeGltfPngPixels(bytes);
        } catch (err) {
            // Only catch fast-png's specific indexed-palette bounds bug (e.g. sub-8-bit palette PNG in Khronos SheenChair);
            // rethrow all other PNG decode / CRC errors (A199 B3).
            if (err instanceof Error && err.message === "Incorrect index of palette color") {
                Logger.warning(`GltfImporter: fast-png indexed-palette error on PNG '${label}'; falling back to browser PNG decoder`);
            } else {
                throw err;
            }
        }
        if (decoded) {
            const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(decoded.pixels), decoded.width, decoded.height), {
                premultiplyAlpha: "none",
                colorSpaceConversion: "none",
            });
            return { bitmap, pixels: decoded.pixels };
        }
    } else if (isTgaImage(bytes, blob.type, label)) {
        const decoded = decodeGltfTgaPixels(bytes);
        const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(decoded.pixels), decoded.width, decoded.height), {
            premultiplyAlpha: "none",
            colorSpaceConversion: "none",
        });
        return { bitmap, pixels: decoded.pixels };
    } else if (hasWebpSignature(bytes)) {
        // Ensure the browser decoder receives image/webp even when bufferView/server omitted mimeType.
        decodeBlob = blob.type === "image/webp" ? blob : new Blob([bytes], { type: "image/webp" });
    } else if (bytes[0] !== 0xff || bytes[1] !== 0xd8) {
        // JPEG's start-of-image marker is independent of the server's MIME type.
        throw new Error(`glTF material image '${label}' must be PNG, JPEG, WebP, TGA, DDS, or KTX2`);
    }
    const bitmap = await createImageBitmap(decodeBlob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const frame = new VideoFrame(bitmap, { timestamp: 0 });
    try {
        const pixels = new Uint8Array(frame.allocationSize({ format: "RGBA" }));
        await frame.copyTo(pixels, { format: "RGBA" });
        return { bitmap, pixels };
    } finally {
        frame.close();
    }
}
