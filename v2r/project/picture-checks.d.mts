export const kDegenerateFraction: number;
export const kSheetMaxWidth: number;

export interface PictureChecks {
    readonly blackFraction: number;
    readonly overexposedFraction: number;
    readonly nonFiniteFraction: number;
}

export interface PictureWarning {
    readonly code: "NAN_PIXELS" | "BLACK_IMAGE" | "OVEREXPOSED_IMAGE";
    readonly output: string;
    readonly frame?: number;
    readonly fraction: number;
    readonly text: string;
}

export interface ContactSheet {
    readonly f32: Float32Array;
    readonly width: number;
    readonly height: number;
    readonly columns: number;
    readonly scale: number;
}

export function pictureChecks(f32: Float32Array, width: number, height: number): PictureChecks;
export function pictureWarnings(output: string, checks: PictureChecks, frameIndex?: number): PictureWarning[];
export function buildContactSheet(frames: readonly Float32Array[], width: number, height: number, columns?: number): ContactSheet;
