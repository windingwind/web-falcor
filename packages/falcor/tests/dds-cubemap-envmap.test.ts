/**
 * CPU unit tests for A340 G87: DDS cubemap IBL parsing, HDR format decoding
 * (RGBA32F, RGBA16F, R11G11B10F, RGB9E5F), cubemap -> lat-long conversion,
 * EnvMap.decodeImage, and WorkerPool decodeEnvImage parity.
 */
import { describe, expect, it } from "vitest";
import { ResourceFormat } from "../src/Core/API/Formats.js";
import { decodeDdsToFloatRGBA, isDdsBytes, parseDDS } from "../src/Scene/Importer/DDSLoader.js";
import { EnvMap } from "../src/Scene/Lights/EnvMap.js";
import { convertCubemapToLatLong, latlongMapToWorld, worldToCubeFaceUv } from "../src/Scene/Lights/EnvMapConverter.js";
import { kTasks } from "../src/Utils/Threading/Tasks.js";

const closeTo = (a: number, b: number, eps = 1e-3) => expect(Math.abs(a - b)).toBeLessThan(eps);

/** Encodes a positive normal float into IEEE 754 binary16 (sufficient for test fixtures). */
function floatToHalf(val: number): number {
    if (val === 0) return 0;
    const f32 = new Float32Array([val]);
    const bits = new Uint32Array(f32.buffer)[0]!;
    const sign = (bits >>> 16) & 0x8000;
    const exp = ((bits >>> 23) & 0xff) - 127 + 15;
    const mant = (bits >>> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

/** Builds a DX10 6-face cubemap DDS with per-face solid HDR colors. */
function makeDx10CubemapDds(
    dxgiFormat: number,
    faceSize: number,
    mipCount: number,
    faceColors: [number, number, number][],
    writePixel: (dv: DataView, byteOffset: number, r: number, g: number, b: number) => number,
    bytesPerPixel: number,
): Uint8Array {
    let faceBytes = 0;
    for (let m = 0; m < mipCount; m++) {
        const s = Math.max(1, faceSize >> m);
        faceBytes += s * s * bytesPerPixel;
    }
    const buf = new ArrayBuffer(148 + faceBytes * 6);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true); // "DDS "
    dv.setUint32(4, 124, true);
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000 | (mipCount > 1 ? 0x20000 : 0), true);
    dv.setUint32(12, faceSize, true);
    dv.setUint32(16, faceSize, true);
    dv.setUint32(28, mipCount, true);
    dv.setUint32(80, 0x4, true); // DDPF_FOURCC
    dv.setUint32(84, 0x30315844, true); // "DX10"
    dv.setUint32(108, 0x1008 | (mipCount > 1 ? 0x400000 : 0), true); // DDSCAPS_TEXTURE | COMPLEX
    dv.setUint32(112, 0xfe00, true); // DDSCAPS2_CUBEMAP | ALLFACES
    dv.setUint32(128, dxgiFormat, true);
    dv.setUint32(132, 3, true); // TEXTURE2D
    dv.setUint32(136, 0x4, true); // DDS_RESOURCE_MISC_TEXTURECUBE
    dv.setUint32(140, 1, true); // arraySize = 1

    let off = 148;
    for (let f = 0; f < 6; f++) {
        const [r, g, b] = faceColors[f]!;
        for (let m = 0; m < mipCount; m++) {
            const s = Math.max(1, faceSize >> m);
            for (let i = 0; i < s * s; i++) {
                off += writePixel(dv, off, r, g, b);
            }
        }
    }
    return new Uint8Array(buf);
}

/** Builds a legacy (non-DX10) RGBA32Float cubemap DDS using D3DFMT_A32B32G32R32F (FourCC 116). */
function makeLegacyRgba32fCubemapDds(faceSize: number, faceColors: [number, number, number][]): Uint8Array {
    const faceBytes = faceSize * faceSize * 16;
    const buf = new ArrayBuffer(128 + faceBytes * 6);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true);
    dv.setUint32(4, 124, true);
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000, true);
    dv.setUint32(12, faceSize, true);
    dv.setUint32(16, faceSize, true);
    dv.setUint32(28, 1, true);
    dv.setUint32(80, 0x4, true);
    dv.setUint32(84, 116, true); // D3DFMT_A32B32G32R32F
    dv.setUint32(112, 0xfe00, true); // DDSCAPS2_CUBEMAP | ALLFACES

    let off = 128;
    for (let f = 0; f < 6; f++) {
        const [r, g, b] = faceColors[f]!;
        for (let i = 0; i < faceSize * faceSize; i++) {
            dv.setFloat32(off, r, true);
            dv.setFloat32(off + 4, g, true);
            dv.setFloat32(off + 8, b, true);
            dv.setFloat32(off + 12, 1, true);
            off += 16;
        }
    }
    return new Uint8Array(buf);
}

const kFaceColors: [number, number, number][] = [
    [4, 0, 0], // +X
    [0, 4, 0], // -X
    [0, 0, 4], // +Y
    [4, 4, 0], // -Y
    [0, 4, 4], // +Z
    [4, 0, 4], // -Z
];

describe("A340 G87: DDS cubemap IBL", () => {
    it("parses DX10 RGBA16Float 6-face cubemap with mips and converts to lat-long via EnvMap.decodeImage & worker task", () => {
        const dds = makeDx10CubemapDds(
            10, // DXGI_FORMAT_R16G16B16A16_FLOAT
            4,
            2,
            kFaceColors,
            (dv, o, r, g, b) => {
                dv.setUint16(o, floatToHalf(r), true);
                dv.setUint16(o + 2, floatToHalf(g), true);
                dv.setUint16(o + 4, floatToHalf(b), true);
                dv.setUint16(o + 6, floatToHalf(1), true);
                return 8;
            },
            8,
        );
        expect(isDdsBytes(dds)).toBe(true);

        const parsed = parseDDS(dds.buffer as ArrayBuffer, false);
        expect(parsed.isCubemap).toBe(true);
        expect(parsed.format).toBe(ResourceFormat.RGBA16Float);
        expect(parsed.faces).toHaveLength(6);
        expect(parsed.faces![0]).toHaveLength(2);
        expect(parsed.levels).toBe(parsed.faces![0]);

        const decoded = decodeDdsToFloatRGBA(dds.buffer as ArrayBuffer);
        expect(decoded.isCubemap).toBe(true);
        expect(decoded.faces).toHaveLength(6);
        for (let f = 0; f < 6; f++) {
            closeTo(decoded.faces[f]![0]!, kFaceColors[f]![0]);
            closeTo(decoded.faces[f]![1]!, kFaceColors[f]![1]);
            closeTo(decoded.faces[f]![2]!, kFaceColors[f]![2]);
        }

        // EnvMap.decodeImage converts the cubemap to lat-long; sample all 6 cardinal directions.
        const envImg = EnvMap.decodeImage(dds, false);
        expect(envImg.width).toBe(16);
        expect(envImg.height).toBe(8);

        const sampleCardinal = (u: number, v: number): [number, number, number] => {
            const x = Math.min(envImg.width - 1, Math.floor(u * envImg.width));
            const y = Math.min(envImg.height - 1, Math.floor(v * envImg.height));
            const o = (y * envImg.width + x) * 4;
            return [envImg.data[o]!, envImg.data[o + 1]!, envImg.data[o + 2]!];
        };

        // latlong_map_to_world: (0.75, 0.5) -> +X, (0.25, 0.5) -> -X, (0.5, 0.05) -> +Y, (0.5, 0.95) -> -Y, (0.01, 0.5) -> +Z, (0.5, 0.5) -> -Z
        const checks: [number, number, [number, number, number]][] = [
            [0.75, 0.5, kFaceColors[0]!], // +X
            [0.25, 0.5, kFaceColors[1]!], // -X
            [0.5, 0.05, kFaceColors[2]!], // +Y
            [0.5, 0.95, kFaceColors[3]!], // -Y
            [0.01, 0.5, kFaceColors[4]!], // +Z
            [0.5, 0.5, kFaceColors[5]!], // -Z
        ];
        for (const [u, v, exp] of checks) {
            const got = sampleCardinal(u, v);
            closeTo(got[0], exp[0], 0.05);
            closeTo(got[1], exp[1], 0.05);
            closeTo(got[2], exp[2], 0.05);
        }

        // WorkerPool decodeEnvImage produces identical pixels.
        const workerOut = kTasks.decodeEnvImage({ bytes: dds, isExr: false }).value;
        expect(workerOut.width).toBe(envImg.width);
        expect(workerOut.height).toBe(envImg.height);
        expect(Array.from(workerOut.data)).toEqual(Array.from(envImg.data));
    });

    it("supports legacy RGBA32Float, DX10 R11G11B10Float, and DX10 RGB9E5Float cubemaps", () => {
        const legacy = makeLegacyRgba32fCubemapDds(2, kFaceColors);
        const decLegacy = decodeDdsToFloatRGBA(legacy.buffer as ArrayBuffer);
        expect(decLegacy.isCubemap).toBe(true);
        closeTo(decLegacy.faces[2]![2]!, 4.0);

        // DX10 R11G11B10_FLOAT (DXGI 26): exponent 15 -> 1.0 (0x3c0 for 11-bit, 0x1e0 for 10-bit)
        const r11g11b10 = makeDx10CubemapDds(
            26,
            2,
            1,
            [[1, 2, 1], [1, 2, 1], [1, 2, 1], [1, 2, 1], [1, 2, 1], [1, 2, 1]],
            (dv, o) => {
                // R = 1.0 (exp=15, mant=0 -> 15<<6 = 0x3c0), G = 2.0 (exp=16, mant=0 -> 16<<6 = 0x400), B = 1.0 (exp=15, mant=0 -> 15<<5 = 0x1e0)
                const packed = (0x3c0) | (0x400 << 11) | (0x1e0 << 22);
                dv.setUint32(o, packed >>> 0, true);
                return 4;
            },
            4,
        );
        const dec11 = decodeDdsToFloatRGBA(r11g11b10.buffer as ArrayBuffer);
        closeTo(dec11.faces[0]![0]!, 1.0);
        closeTo(dec11.faces[0]![1]!, 2.0);
        closeTo(dec11.faces[0]![2]!, 1.0);

        // DX10 R9G9B9E5_SHAREDEXP (DXGI 67): exp = 16 -> scale = 2^(16-15-9) = 2^-8; mant 256 -> 1.0, mant 128 -> 0.5
        const rgb9e5 = makeDx10CubemapDds(
            67,
            2,
            1,
            [[1, 0.5, 0.25], [1, 0.5, 0.25], [1, 0.5, 0.25], [1, 0.5, 0.25], [1, 0.5, 0.25], [1, 0.5, 0.25]],
            (dv, o) => {
                const packed = 256 | (128 << 9) | (64 << 18) | (16 << 27);
                dv.setUint32(o, packed >>> 0, true);
                return 4;
            },
            4,
        );
        const dec9e5 = decodeDdsToFloatRGBA(rgb9e5.buffer as ArrayBuffer);
        closeTo(dec9e5.faces[0]![0]!, 1.0);
        closeTo(dec9e5.faces[0]![1]!, 0.5);
        closeTo(dec9e5.faces[0]![2]!, 0.25);
    });

    it("worldToCubeFaceUv round-trips all 6 faces and rejects malformed cubemaps", () => {
        expect(worldToCubeFaceUv([1, 0, 0]).face).toBe(0);
        expect(worldToCubeFaceUv([-1, 0, 0]).face).toBe(1);
        expect(worldToCubeFaceUv([0, 1, 0]).face).toBe(2);
        expect(worldToCubeFaceUv([0, -1, 0]).face).toBe(3);
        expect(worldToCubeFaceUv([0, 0, 1]).face).toBe(4);
        expect(worldToCubeFaceUv([0, 0, -1]).face).toBe(5);

        // latlongMapToWorld -> worldToCubeFaceUv produces valid [0,1] UVs everywhere
        for (const [u, v] of [[0.1, 0.2], [0.4, 0.5], [0.8, 0.85]] as const) {
            const d = latlongMapToWorld(u, v);
            const c = worldToCubeFaceUv(d);
            expect(c.face).toBeGreaterThanOrEqual(0);
            expect(c.face).toBeLessThanOrEqual(5);
            expect(c.u).toBeGreaterThanOrEqual(0);
            expect(c.u).toBeLessThanOrEqual(1);
            expect(c.v).toBeGreaterThanOrEqual(0);
            expect(c.v).toBeLessThanOrEqual(1);
        }

        // Partial cubemap (only +X face bit set in legacy header) must throw
        const partial = makeLegacyRgba32fCubemapDds(2, kFaceColors);
        new DataView(partial.buffer).setUint32(112, 0x600, true);
        expect(() => parseDDS(partial.buffer as ArrayBuffer, false)).toThrow(/partial cubemap/i);

        // Truncated cubemap (missing faces) must throw
        const trunc = makeLegacyRgba32fCubemapDds(2, kFaceColors).slice(0, 128 + 2 * 2 * 16 * 3);
        expect(() => parseDDS(trunc.buffer as ArrayBuffer, false)).toThrow(/truncated cubemap/i);

        // Final-face trailing mip truncation (face 5, mip 1 missing/short by 1 byte) must throw
        const dx10Mipped = makeDx10CubemapDds(
            10,
            4,
            2,
            kFaceColors,
            (dv, o, r, g, b) => {
                dv.setUint16(o, floatToHalf(r), true);
                dv.setUint16(o + 2, floatToHalf(g), true);
                dv.setUint16(o + 4, floatToHalf(b), true);
                dv.setUint16(o + 6, floatToHalf(1), true);
                return 8;
            },
            8,
        );
        const truncFinalMip = dx10Mipped.slice(0, dx10Mipped.byteLength - 1);
        expect(() => parseDDS(truncFinalMip.buffer as ArrayBuffer, false)).toThrow(/truncated cubemap.*face 5.*mip 1/i);

        // Invalid DX10 cubemap resourceDimension (!= 3 TEXTURE2D) must throw
        const badDim = dx10Mipped.slice();
        new DataView(badDim.buffer).setUint32(132, 4, true); // TEXTURE3D
        expect(() => parseDDS(badDim.buffer as ArrayBuffer, false)).toThrow(/resourceDimension/i);

        // Unsupported DX10 cubemap array (arraySize > 1) and invalid arraySize === 0 must throw
        const cubeArray = dx10Mipped.slice();
        new DataView(cubeArray.buffer).setUint32(140, 2, true);
        expect(() => parseDDS(cubeArray.buffer as ArrayBuffer, false)).toThrow(/arraySize 2/i);

        const zeroArray = dx10Mipped.slice();
        new DataView(zeroArray.buffer).setUint32(140, 0, true);
        expect(() => parseDDS(zeroArray.buffer as ArrayBuffer, false)).toThrow(/arraySize 0/i);

        // convertCubemapToLatLong validates face count
        expect(() => convertCubemapToLatLong(2, [])).toThrow(/6 faces/);
    });
});
