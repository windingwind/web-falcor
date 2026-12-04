/**
 * Decode core glTF PNG/JPEG images while retaining unassociated source RGBA.
 * Browser image surfaces can erase RGB at alpha zero; those bytes still matter
 * for OPAQUE, normal, metallic/roughness and emissive textures.
 */
import { convertIndexedToRgb, decode, hasPngSignature } from "fast-png";
import { Logger } from "../../Utils/Logger.js";

/** The bitmap supports material upload; original pixels support exact role baking. */
export interface GltfDecodedTexture {
    readonly bitmap: ImageBitmap;
    readonly pixels: Uint8Array<ArrayBuffer>;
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

/** Core glTF images are PNG or JPEG; JPEG has no source alpha to preserve. */
export async function decodeGltfTextureImage(blob: Blob, label = "<unnamed>"): Promise<GltfDecodedTexture> {
    const bytes = new Uint8Array(await blob.arrayBuffer());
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
    } else if (bytes[0] !== 0xff || bytes[1] !== 0xd8) {
        // JPEG's start-of-image marker is independent of the server's MIME type.
        throw new Error("glTF core material images must be PNG or JPEG");
    }
    const bitmap = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const frame = new VideoFrame(bitmap, { timestamp: 0 });
    try {
        const pixels = new Uint8Array(frame.allocationSize({ format: "RGBA" }));
        await frame.copyTo(pixels, { format: "RGBA" });
        return { bitmap, pixels };
    } finally {
        frame.close();
    }
}
