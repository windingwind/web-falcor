/**
 * DirectDraw Surface (.dds) parser for BC-compressed textures (plus plain
 * 24/32-bit RGB(A) surfaces, converted to RGBA8) — the format
 * used by most game assets (Bistro, Sponza, SunTemple). The browser's
 * createImageBitmap can't decode these; this reads the header and hands the
 * compressed blocks straight to a WebGPU BC-format texture (the device
 * requests 'texture-compression-bc'), so nothing is decompressed on the CPU.
 *
 * Supported FourCC: DXT1 (BC1), DXT3 (BC2), DXT5 (BC3), ATI1/BC4U (BC4),
 * ATI2/BC5U (BC5), BC4S/BC5S, and the DX10 extension header (BC1-BC7 incl.
 * BC6H and the sRGB variants). As natively, an sRGB format stored in the file
 * stays sRGB whatever `srgb` says; the flag only promotes linear color formats.
 */

import { ResourceFormat, getFormatBytesPerBlock, isCompressedFormat } from "../../Core/API/Formats.js";

const DDS_MAGIC = 0x20534444; // "DDS "
const fourCC = (a: string) => a.charCodeAt(0) | (a.charCodeAt(1) << 8) | (a.charCodeAt(2) << 16) | (a.charCodeAt(3) << 24);

export interface DDSImage {
    width: number;
    height: number;
    format: ResourceFormat;
    /** Mip levels, coarsest→finest order preserved (index 0 = base mip). */
    levels: { data: Uint8Array; width: number; height: number }[];
}

/** Block byte size for a BC ResourceFormat (BC1/BC4 = 8, others = 16). */
function blockBytes(format: ResourceFormat): number {
    return format === ResourceFormat.BC1Unorm || format === ResourceFormat.BC1UnormSrgb || format === ResourceFormat.BC4Unorm || format === ResourceFormat.BC4Snorm ? 8 : 16;
}

/**
 * Parses a .dds buffer. `srgb` selects the sRGB BC variant for color textures
 * (BC1/BC3/BC7); BC4/BC5 (single/two-channel data maps) are always linear.
 */
/** D3DFMT values used as FourCC for uncompressed 16/32-bit surfaces (DirectXTex's legacy map). */
const kLegacyFourCC: Record<number, ResourceFormat> = {
    36: ResourceFormat.RGBA16Unorm, // D3DFMT_A16B16G16R16
    111: ResourceFormat.R16Float,
    112: ResourceFormat.RG16Float,
    113: ResourceFormat.RGBA16Float,
    114: ResourceFormat.R32Float,
    115: ResourceFormat.RG32Float,
    116: ResourceFormat.RGBA32Float, // D3DFMT_A32B32G32R32F
};

export function parseDDS(buffer: ArrayBuffer, srgb: boolean): DDSImage {
    const dv = new DataView(buffer);
    if (buffer.byteLength < 128 || dv.getUint32(0, true) !== DDS_MAGIC) throw new Error("DDSLoader: not a DDS file");
    if (dv.getUint32(4, true) !== 124) throw new Error("DDSLoader: invalid header size");

    const height = dv.getUint32(12, true);
    const width = dv.getUint32(16, true);
    const mipCount = Math.max(1, dv.getUint32(28, true));
    const pfFlags = dv.getUint32(80, true);
    const pfFourCC = dv.getUint32(84, true);

    let format: ResourceFormat;
    let dataOffset = 128; // 4 (magic) + 124 (DDS_HEADER)

    // Uncompressed RGB(A) surface (DDPF_RGB without DDPF_FOURCC): swizzle to RGBA8 by the channel masks.
    if ((pfFlags & 0x40) !== 0 && (pfFlags & 0x4) === 0) {
        return parseUncompressed(dv, buffer, width, height, mipCount, pfFlags, srgb);
    }

    if (pfFourCC === fourCC("DX10")) {
        // DDS_HEADER_DXT10 (20 bytes) follows the base header.
        if (buffer.byteLength < 148) throw new Error("DDSLoader: truncated DX10 header");
        const dxgi = dv.getUint32(128, true);
        dataOffset = 148;
        format = dxgiToFormat(dxgi, srgb);
    } else if (pfFourCC === fourCC("DXT1")) {
        format = srgb ? ResourceFormat.BC1UnormSrgb : ResourceFormat.BC1Unorm;
    } else if (pfFourCC === fourCC("DXT3")) {
        format = srgb ? ResourceFormat.BC2UnormSrgb : ResourceFormat.BC2Unorm;
    } else if (pfFourCC === fourCC("DXT5")) {
        format = srgb ? ResourceFormat.BC3UnormSrgb : ResourceFormat.BC3Unorm;
    } else if (pfFourCC === fourCC("ATI1") || pfFourCC === fourCC("BC4U")) {
        format = ResourceFormat.BC4Unorm;
    } else if (pfFourCC === fourCC("ATI2") || pfFourCC === fourCC("BC5U")) {
        format = ResourceFormat.BC5Unorm;
    } else if (pfFourCC === fourCC("BC4S")) {
        format = ResourceFormat.BC4Snorm;
    } else if (pfFourCC === fourCC("BC5S")) {
        format = ResourceFormat.BC5Snorm;
    } else if (kLegacyFourCC[pfFourCC] !== undefined) {
        // Legacy D3DFMT codes stored in the FourCC field (DirectXTex reads them for float surfaces).
        format = kLegacyFourCC[pfFourCC]!;
    } else {
        throw new Error(`DDSLoader: unsupported FourCC 0x${pfFourCC.toString(16)}`);
    }

    const compressed = isCompressedFormat(format);
    const bb = compressed ? blockBytes(format) : getFormatBytesPerBlock(format);
    const levels: DDSImage["levels"] = [];
    let offset = dataOffset;
    let w = width;
    let h = height;
    for (let m = 0; m < mipCount; m++) {
        const size = compressed ? Math.max(1, Math.ceil(w / 4)) * Math.max(1, Math.ceil(h / 4)) * bb : w * h * bb;
        if (offset + size > buffer.byteLength) break; // truncated / no full mip chain
        levels.push({ data: new Uint8Array(buffer, offset, size), width: w, height: h });
        offset += size;
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
    }
    if (levels.length === 0) throw new Error("DDSLoader: no mip data");

    return { width, height, format, levels };
}

/** 24/32-bit RGB(A) surfaces → RGBA8 levels (rows padded to the header pitch on mip 0). */
function parseUncompressed(dv: DataView, buffer: ArrayBuffer, width: number, height: number, mipCount: number, pfFlags: number, srgb: boolean): DDSImage {
    const flags = dv.getUint32(8, true);
    const bitCount = dv.getUint32(88, true);
    if (bitCount !== 24 && bitCount !== 32) throw new Error(`DDSLoader: unsupported uncompressed bit depth ${bitCount}`);
    const masks = [dv.getUint32(92, true), dv.getUint32(96, true), dv.getUint32(100, true), (pfFlags & 0x1) !== 0 ? dv.getUint32(104, true) : 0];
    const shifts = masks.map((m) => (m === 0 ? -1 : 31 - Math.clz32(m & -m)));
    const bytes = bitCount / 8;
    const levels: DDSImage["levels"] = [];
    let offset = 128;
    let w = width;
    let h = height;
    for (let m = 0; m < mipCount; m++) {
        const pitch = m === 0 && (flags & 0x8) !== 0 ? dv.getUint32(20, true) : w * bytes;
        const size = pitch * h;
        if (offset + size > buffer.byteLength) break;
        const rgba = new Uint8Array(w * h * 4);
        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
                let px = 0;
                const o = offset + y * pitch + x * bytes;
                for (let b = 0; b < bytes; b++) px |= dv.getUint8(o + b) << (8 * b);
                const dst = (y * w + x) * 4;
                for (let c = 0; c < 4; c++) {
                    rgba[dst + c] = masks[c]! === 0 ? (c === 3 ? 255 : 0) : ((px & masks[c]!) >>> shifts[c]!) & 0xff;
                }
            }
        }
        levels.push({ data: rgba, width: w, height: h });
        offset += size;
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
    }
    if (levels.length === 0) throw new Error("DDSLoader: no mip data");
    return { width, height, format: srgb ? ResourceFormat.RGBA8UnormSrgb : ResourceFormat.RGBA8Unorm, levels };
}

/** Minimal DXGI_FORMAT → ResourceFormat map for the BC subset. */
function dxgiToFormat(dxgi: number, srgb: boolean): ResourceFormat {
    switch (dxgi) {
        case 71: // BC1_UNORM
            return srgb ? ResourceFormat.BC1UnormSrgb : ResourceFormat.BC1Unorm;
        case 72: // BC1_UNORM_SRGB
            return ResourceFormat.BC1UnormSrgb;
        case 74: // BC2_UNORM
            return srgb ? ResourceFormat.BC2UnormSrgb : ResourceFormat.BC2Unorm;
        case 75: // BC2_UNORM_SRGB
            return ResourceFormat.BC2UnormSrgb;
        case 77: // BC3_UNORM
            return srgb ? ResourceFormat.BC3UnormSrgb : ResourceFormat.BC3Unorm;
        case 78: // BC3_UNORM_SRGB
            return ResourceFormat.BC3UnormSrgb;
        case 80: // BC4_UNORM
            return ResourceFormat.BC4Unorm;
        case 81: // BC4_SNORM
            return ResourceFormat.BC4Snorm;
        case 83: // BC5_UNORM
            return ResourceFormat.BC5Unorm;
        case 84: // BC5_SNORM
            return ResourceFormat.BC5Snorm;
        case 95: // BC6H_UF16
            return ResourceFormat.BC6HU16;
        case 96: // BC6H_SF16
            return ResourceFormat.BC6HS16;
        case 98: // BC7_UNORM
            return srgb ? ResourceFormat.BC7UnormSrgb : ResourceFormat.BC7Unorm;
        case 99: // BC7_UNORM_SRGB
            return ResourceFormat.BC7UnormSrgb;
        // Uncompressed DX10 surfaces (ImageIO.saveToDDS writes these for float data).
        case 2:
            return ResourceFormat.RGBA32Float;
        case 10:
            return ResourceFormat.RGBA16Float;
        case 16:
            return ResourceFormat.RG32Float;
        case 34:
            return ResourceFormat.RG16Float;
        case 41:
            return ResourceFormat.R32Float;
        case 54:
            return ResourceFormat.R16Float;
        case 28:
            return srgb ? ResourceFormat.RGBA8UnormSrgb : ResourceFormat.RGBA8Unorm;
        case 29:
            return ResourceFormat.RGBA8UnormSrgb;
        case 49:
            return ResourceFormat.RG8Unorm;
        case 61:
            return ResourceFormat.R8Unorm;
        case 87:
            return srgb ? ResourceFormat.BGRA8UnormSrgb : ResourceFormat.BGRA8Unorm;
        case 91:
            return ResourceFormat.BGRA8UnormSrgb;
        default:
            throw new Error(`DDSLoader: unsupported DXGI format ${dxgi}`);
    }
}


/**
 * CPU decode of a BC block-compressed level to RGBA8. Used to feed the existing
 * RGBA8 texture-array path (the browser can't decode DDS, and a full BC-array
 * material path is a larger change): pick a capped-size mip so memory stays
 * bounded, decode it, and hand back RGBA8 pixels. BC1/BC3/BC5 cover the common
 * game-asset set (Bistro etc.); other formats throw.
 */

function rgb565(v: number): [number, number, number] {
    const r = (v >> 11) & 0x1f;
    const g = (v >> 5) & 0x3f;
    const b = v & 0x1f;
    return [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)];
}

/** BC1 color block (8 bytes) -> writes RGB (+ 1-bit alpha) for a 4x4 tile. */
function decodeBC1Color(data: Uint8Array, o: number, out: Uint8Array, ox: number, oy: number, w: number, h: number): void {
    const c0 = data[o]! | (data[o + 1]! << 8);
    const c1 = data[o + 2]! | (data[o + 3]! << 8);
    const e0 = rgb565(c0);
    const e1 = rgb565(c1);
    const pal: [number, number, number, number][] = [
        [e0[0], e0[1], e0[2], 255],
        [e1[0], e1[1], e1[2], 255],
        c0 > c1
            ? [(2 * e0[0] + e1[0]) / 3, (2 * e0[1] + e1[1]) / 3, (2 * e0[2] + e1[2]) / 3, 255]
            : [(e0[0] + e1[0]) / 2, (e0[1] + e1[1]) / 2, (e0[2] + e1[2]) / 2, 255],
        c0 > c1 ? [(e0[0] + 2 * e1[0]) / 3, (e0[1] + 2 * e1[1]) / 3, (e0[2] + 2 * e1[2]) / 3, 255] : [0, 0, 0, 0],
    ];
    const bits = data[o + 4]! | (data[o + 5]! << 8) | (data[o + 6]! << 16) | (data[o + 7]! * 0x1000000);
    for (let py = 0; py < 4; py++) {
        for (let px = 0; px < 4; px++) {
            const x = ox + px;
            const y = oy + py;
            if (x >= w || y >= h) continue;
            const idx = (bits >> (2 * (py * 4 + px))) & 3;
            const c = pal[idx]!;
            const d = (y * w + x) * 4;
            out[d] = c[0];
            out[d + 1] = c[1];
            out[d + 2] = c[2];
            out[d + 3] = c[3];
        }
    }
}

/** BC4 single-channel block (8 bytes) -> per-texel value into channel `ch`. */
function decodeBC4Channel(data: Uint8Array, o: number, out: Uint8Array, ox: number, oy: number, w: number, h: number, ch: number): void {
    const a0 = data[o]!;
    const a1 = data[o + 1]!;
    const a: number[] = [a0, a1];
    if (a0 > a1) for (let i = 1; i <= 6; i++) a.push(((7 - i) * a0 + i * a1) / 7);
    else {
        for (let i = 1; i <= 4; i++) a.push(((5 - i) * a0 + i * a1) / 5);
        a.push(0, 255);
    }
    // 16 3-bit indices packed in the 6 bytes after a0,a1.
    let lo = data[o + 2]! | (data[o + 3]! << 8) | (data[o + 4]! << 16);
    let hi = data[o + 5]! | (data[o + 6]! << 8) | (data[o + 7]! << 16);
    for (let t = 0; t < 16; t++) {
        const px = t & 3;
        const py = t >> 2;
        const x = ox + px;
        const y = oy + py;
        const idx = t < 8 ? (lo >> (3 * t)) & 7 : (hi >> (3 * (t - 8))) & 7;
        if (x < w && y < h) out[(y * w + x) * 4 + ch] = Math.round(a[idx]!);
    }
}

/** True when decodeLevelToRGBA decodes exact texels on the CPU (RGBA8, BC1–BC5); false for BC6H/BC7 (A216 K2). */
export function isDdsCpuDecodableFormat(format: ResourceFormat): boolean {
    return (
        format === ResourceFormat.RGBA8Unorm ||
        format === ResourceFormat.RGBA8UnormSrgb ||
        format === ResourceFormat.BC1Unorm ||
        format === ResourceFormat.BC1UnormSrgb ||
        format === ResourceFormat.BC2Unorm ||
        format === ResourceFormat.BC2UnormSrgb ||
        format === ResourceFormat.BC3Unorm ||
        format === ResourceFormat.BC3UnormSrgb ||
        format === ResourceFormat.BC4Unorm ||
        format === ResourceFormat.BC4Snorm ||
        format === ResourceFormat.BC5Unorm ||
        format === ResourceFormat.BC5Snorm
    );
}

/** Decode one BC level to RGBA8 (BC1/BC2/BC3/BC4/BC5; opaque neutral preview for BC6H/BC7 so alpha is never 0). */
function decodeLevelToRGBA(data: Uint8Array, format: ResourceFormat, w: number, h: number): Uint8Array {
    if (format === ResourceFormat.RGBA8Unorm || format === ResourceFormat.RGBA8UnormSrgb) return data; // already RGBA8
    const out = new Uint8Array(w * h * 4);
    const blocksW = Math.max(1, Math.ceil(w / 4));
    const blocksH = Math.max(1, Math.ceil(h / 4));
    const isBC1 = format === ResourceFormat.BC1Unorm || format === ResourceFormat.BC1UnormSrgb;
    const isBC2 = format === ResourceFormat.BC2Unorm || format === ResourceFormat.BC2UnormSrgb;
    const isBC3 = format === ResourceFormat.BC3Unorm || format === ResourceFormat.BC3UnormSrgb;
    const isBC4 = format === ResourceFormat.BC4Unorm || format === ResourceFormat.BC4Snorm;
    const isBC5 = format === ResourceFormat.BC5Unorm || format === ResourceFormat.BC5Snorm;
    if (!isBC1 && !isBC2 && !isBC3 && !isBC4 && !isBC5) {
        // BC6H / BC7: fill opaque neutral gray (128, 128, 128, 255) for CPU preview so alpha=0 never distorts alpha analysis or over-budget fallback (A216 B5).
        for (let i = 0; i < out.length; i += 4) {
            out[i] = 128;
            out[i + 1] = 128;
            out[i + 2] = 128;
            out[i + 3] = 255;
        }
        return out;
    }
    const stride = isBC1 || isBC4 ? 8 : 16;
    for (let by = 0; by < blocksH; by++) {
        for (let bx = 0; bx < blocksW; bx++) {
            const o = (by * blocksW + bx) * stride;
            const ox = bx * 4;
            const oy = by * 4;
            if (isBC1) {
                decodeBC1Color(data, o, out, ox, oy, w, h);
            } else if (isBC2) {
                decodeBC1Color(data, o + 8, out, ox, oy, w, h);
                // BC2 explicit 4-bit alpha block (first 8 bytes, 2 bytes per row).
                for (let py = 0; py < 4; py++) {
                    const rowBits = data[o + py * 2]! | (data[o + py * 2 + 1]! << 8);
                    for (let px = 0; px < 4; px++) {
                        const x = ox + px;
                        const y = oy + py;
                        if (x >= w || y >= h) continue;
                        const a4 = (rowBits >> (px * 4)) & 0xf;
                        out[(y * w + x) * 4 + 3] = (a4 << 4) | a4;
                    }
                }
            } else if (isBC3) {
                decodeBC1Color(data, o + 8, out, ox, oy, w, h); // BC1 color first (sets a=255)
                decodeBC4Channel(data, o, out, ox, oy, w, h, 3); // then 8-byte BC4 alpha block
            } else if (isBC4) {
                decodeBC4Channel(data, o, out, ox, oy, w, h, 0);
                for (let py = 0; py < 4; py++)
                    for (let px = 0; px < 4; px++) {
                        const x = ox + px;
                        const y = oy + py;
                        if (x >= w || y >= h) continue;
                        const d = (y * w + x) * 4;
                        out[d + 1] = out[d]!;
                        out[d + 2] = out[d]!;
                        out[d + 3] = 255;
                    }
            } else if (isBC5) {
                decodeBC4Channel(data, o, out, ox, oy, w, h, 0); // R = normal.x
                decodeBC4Channel(data, o + 8, out, ox, oy, w, h, 1); // G = normal.y
                // Reconstruct B and set alpha for a viewable normal map.
                for (let py = 0; py < 4; py++)
                    for (let px = 0; px < 4; px++) {
                        const x = ox + px;
                        const y = oy + py;
                        if (x >= w || y >= h) continue;
                        const d = (y * w + x) * 4;
                        const nx = out[d]! / 127.5 - 1;
                        const ny = out[d + 1]! / 127.5 - 1;
                        out[d + 2] = Math.round((Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny)) * 0.5 + 0.5) * 255);
                        out[d + 3] = 255;
                    }
            }
        }
    }
    return out;
}

/**
 * Decodes a .dds to RGBA8 at a bounded resolution: parses the header, picks the
 * finest mip whose largest dimension is <= maxDim (keeps memory bounded for
 * texture-heavy scenes), decodes it and returns { width, height, rgba }.
 */
export function decodeDDSToRGBA(buffer: ArrayBuffer, srgb: boolean, maxDim = 512): { width: number; height: number; rgba: Uint8Array } {
    return decodeDDSLevel(ddsAnalysisLevel(buffer, srgb, maxDim));
}

/** The mip decodeDDSToRGBA decodes (its data views `buffer`). */
export interface DDSLevel { data: Uint8Array; format: ResourceFormat; width: number; height: number }

/** Decodes one mip picked by ddsAnalysisLevel to RGBA8. */
export function decodeDDSLevel(level: DDSLevel): { width: number; height: number; rgba: Uint8Array } {
    return { width: level.width, height: level.height, rgba: decodeLevelToRGBA(level.data, level.format, level.width, level.height) };
}

/** The finest mip whose largest dimension is <= maxDim (else the smallest, or the base without mips). */
export function ddsAnalysisLevel(buffer: ArrayBuffer, srgb: boolean, maxDim = 512): DDSLevel {
    const img = parseDDS(buffer, srgb);
    // levels[0] is the base (largest); pick the finest that fits maxDim.
    let level = img.levels[0]!;
    for (const lv of img.levels) {
        if (Math.max(lv.width, lv.height) <= maxDim) {
            level = lv;
            break;
        }
        level = lv; // fall through to the smallest if none fit
    }
    // If even the smallest exceeds maxDim (no mips), use the base.
    if (Math.max(level.width, level.height) > maxDim && img.levels.length > 1) {
        level = img.levels[img.levels.length - 1]!;
    }
    return { data: level.data, format: img.format, width: level.width, height: level.height };
}

/**
 * A block-compressed DDS as a material texture's GPU payload: its full-resolution mip chain in
 * its own BC format (`srgb` picks the sRGB variant like parseDDS). Undefined for uncompressed files.
 */
export function ddsCompressedPayload(buffer: ArrayBuffer, srgb: boolean): { format: ResourceFormat; width: number; height: number; levels: Uint8Array[] } | undefined {
    const dds = parseDDS(buffer, srgb);
    if (!isCompressedFormat(dds.format)) return undefined;
    return { format: dds.format, width: dds.width, height: dds.height, levels: dds.levels.map((l) => l.data) };
}
