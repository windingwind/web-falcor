export type CropRect = readonly [x: number, y: number, width: number, height: number];
interface RgbaImage {
    width: number;
    height: number;
    data: Uint8Array;
}
export declare function encodeRgba8ToPng(rgba: Uint8Array, width: number, height: number): Buffer;
export declare function encodeRgbaFloatToPng(rgba: Float32Array, width: number, height: number): Buffer;
export declare function decodePngToRgba8(buf: Buffer): RgbaImage;
export declare function cropPng(bytes: Buffer, crop: CropRect): RgbaImage & { bytes: Buffer };
