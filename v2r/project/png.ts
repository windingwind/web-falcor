/**
 * Zero-dependency PNG encoder/decoder (Node `node:zlib`) and OWN-output image statistics
 * for D146 project artifacts and the `look` tool.
 *
 * Standing rule (A432): NEVER compute comparison metrics (L1/PSNR/diff) against `refs/`.
 * Stats are strictly single-image summaries of the agent's own output.
 */
import { deflateSync, inflateSync } from "node:zlib";

export interface OwnImageStats {
    readonly width: number;
    readonly height: number;
    readonly finite: boolean;
    readonly nonFiniteCount: number;
    readonly minRgb: readonly [number, number, number];
    readonly maxRgb: readonly [number, number, number];
    readonly meanRgb: readonly [number, number, number];
    readonly meanLuminance: number;
}

const kPngSignature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

const kCrcTable = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) {
            c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        }
        t[n] = c >>> 0;
    }
    return t;
})();

function crc32(buf: Uint8Array): number {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
        c = kCrcTable[(c ^ buf[i]!) & 0xff]! ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, data: Uint8Array): Buffer {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const typeBuf = Buffer.from(type, "ascii");
    const crcInput = Buffer.concat([typeBuf, Buffer.from(data)]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(crcInput), 0);
    return Buffer.concat([len, typeBuf, Buffer.from(data), crc]);
}

function clampByte(v: number): number {
    if (!Number.isFinite(v) || v <= 0) return 0;
    if (v >= 1) return 255;
    return Math.round(v * 255);
}

/** Encodes 8-bit RGBA pixels into a standard PNG buffer. */
export function encodeRgba8ToPng(rgba: Uint8Array, width: number, height: number): Buffer {
    if (rgba.length !== width * height * 4) {
        throw new Error(`encodeRgba8ToPng: expected ${width * height * 4} bytes, got ${rgba.length}`);
    }
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(width, 0);
    ihdr.writeUInt32BE(height, 4);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type RGBA
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;

    const stride = width * 4;
    const raw = Buffer.alloc((stride + 1) * height);
    for (let y = 0; y < height; y++) {
        const rowOff = y * (stride + 1);
        raw[rowOff] = 0; // filter: None
        raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowOff + 1);
    }
    const idat = deflateSync(raw);
    return Buffer.concat([
        kPngSignature,
        makeChunk("IHDR", ihdr),
        makeChunk("IDAT", idat),
        makeChunk("IEND", Buffer.alloc(0)),
    ]);
}

/** Encodes linear/tonemapped RGBA32Float pixels into an 8-bit RGBA PNG buffer. */
export function encodeRgbaFloatToPng(rgba: Float32Array, width: number, height: number): Buffer {
    if (rgba.length !== width * height * 4) {
        throw new Error(`encodeRgbaFloatToPng: expected ${width * height * 4} floats, got ${rgba.length}`);
    }
    const bytes = new Uint8Array(width * height * 4);
    for (let i = 0; i < rgba.length; i += 4) {
        bytes[i] = clampByte(rgba[i]!);
        bytes[i + 1] = clampByte(rgba[i + 1]!);
        bytes[i + 2] = clampByte(rgba[i + 2]!);
        bytes[i + 3] = 255;
    }
    return encodeRgba8ToPng(bytes, width, height);
}

function paethPredictor(a: number, b: number, c: number): number {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

/** Decodes a non-interlaced 8-bit RGB or RGBA PNG buffer into RGBA8 pixels. */
export function decodePngToRgba8(buf: Buffer): { width: number; height: number; data: Uint8Array } {
    if (buf.length < 8 || !buf.subarray(0, 8).equals(kPngSignature)) {
        throw new Error("decodePngToRgba8: invalid PNG signature");
    }
    let width = 0;
    let height = 0;
    let bitDepth = 0;
    let colorType = 0;
    const idatChunks: Buffer[] = [];

    let off = 8;
    while (off + 8 <= buf.length) {
        const len = buf.readUInt32BE(off);
        const type = buf.toString("ascii", off + 4, off + 8);
        const dataStart = off + 8;
        const dataEnd = dataStart + len;
        if (dataEnd + 4 > buf.length) break;
        if (type === "IHDR") {
            width = buf.readUInt32BE(dataStart);
            height = buf.readUInt32BE(dataStart + 4);
            bitDepth = buf[dataStart + 8]!;
            colorType = buf[dataStart + 9]!;
        } else if (type === "IDAT") {
            idatChunks.push(buf.subarray(dataStart, dataEnd));
        } else if (type === "IEND") {
            break;
        }
        off = dataEnd + 4;
    }

    if (width <= 0 || height <= 0 || bitDepth !== 8 || (colorType !== 2 && colorType !== 6)) {
        throw new Error(`decodePngToRgba8: unsupported PNG format (w=${width}, h=${height}, depth=${bitDepth}, colorType=${colorType})`);
    }

    const bpp = colorType === 6 ? 4 : 3;
    const stride = width * bpp;
    const raw = inflateSync(Buffer.concat(idatChunks));
    const recon = new Uint8Array(height * stride);

    for (let y = 0; y < height; y++) {
        const filter = raw[y * (stride + 1)]!;
        const inRow = y * (stride + 1) + 1;
        const outRow = y * stride;
        for (let x = 0; x < stride; x++) {
            const filt = raw[inRow + x]!;
            const a = x >= bpp ? recon[outRow + x - bpp]! : 0;
            const b = y > 0 ? recon[outRow - stride + x]! : 0;
            const c = x >= bpp && y > 0 ? recon[outRow - stride + x - bpp]! : 0;
            let val = filt;
            if (filter === 1) val = (filt + a) & 0xff;
            else if (filter === 2) val = (filt + b) & 0xff;
            else if (filter === 3) val = (filt + ((a + b) >> 1)) & 0xff;
            else if (filter === 4) val = (filt + paethPredictor(a, b, c)) & 0xff;
            else if (filter !== 0) throw new Error(`decodePngToRgba8: unknown PNG filter ${filter}`);
            recon[outRow + x] = val;
        }
    }

    if (bpp === 4) {
        return { width, height, data: recon };
    }
    const rgba = new Uint8Array(width * height * 4);
    for (let i = 0, j = 0; i < recon.length; i += 3, j += 4) {
        rgba[j] = recon[i]!;
        rgba[j + 1] = recon[i + 1]!;
        rgba[j + 2] = recon[i + 2]!;
        rgba[j + 3] = 255;
    }
    return { width, height, data: rgba };
}

/** Computes single-image statistics for OWN rendered output only (never compares to refs/). */
export function computeOwnImageStats(
    rgba: Float32Array | Uint8Array,
    width: number,
    height: number,
): OwnImageStats {
    const scale = rgba instanceof Uint8Array ? 1 / 255 : 1;
    const pixelCount = Math.max(1, width * height);
    let nonFiniteCount = 0;
    let minR = Infinity, minG = Infinity, minB = Infinity;
    let maxR = -Infinity, maxG = -Infinity, maxB = -Infinity;
    let sumR = 0, sumG = 0, sumB = 0;
    let validPixels = 0;

    for (let i = 0; i < rgba.length; i += 4) {
        const r = rgba[i]! * scale;
        const g = rgba[i + 1]! * scale;
        const b = rgba[i + 2]! * scale;
        if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
            nonFiniteCount++;
            continue;
        }
        validPixels++;
        if (r < minR) minR = r;
        if (g < minG) minG = g;
        if (b < minB) minB = b;
        if (r > maxR) maxR = r;
        if (g > maxG) maxG = g;
        if (b > maxB) maxB = b;
        sumR += r;
        sumG += g;
        sumB += b;
    }

    const denom = Math.max(1, validPixels);
    const meanR = sumR / denom;
    const meanG = sumG / denom;
    const meanB = sumB / denom;
    const meanLuminance = 0.2126 * meanR + 0.7152 * meanG + 0.0722 * meanB;

    return {
        width,
        height,
        finite: nonFiniteCount === 0 && validPixels === pixelCount,
        nonFiniteCount,
        minRgb: validPixels > 0 ? [minR, minG, minB] : [0, 0, 0],
        maxRgb: validPixels > 0 ? [maxR, maxG, maxB] : [0, 0, 0],
        meanRgb: [meanR, meanG, meanB],
        meanLuminance,
    };
}
