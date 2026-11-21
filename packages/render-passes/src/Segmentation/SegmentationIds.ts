/**
 * ID encoding and palette of the SegmentationMap pass, on the CPU: the reference that SegmentationMap.cs.slang mirrors,
 * and a usage example for readers of its outputs.
 *
 * Encoding of the r32uint outputs: 0 is background (no geometry). Every other value is a scene index + 1:
 *  - instance ID = geometry instance ID + 1. The geometry instance ID is the index into the scene's instance list:
 *    triangle meshes in the order the scene holds them, then SDF grids, then curves (Scene.ts). The scene builder
 *    fixes that order from the scene file (importer traversal order, then SceneBuilder's native mesh sort); it does
 *    not depend on the order in which assets finish loading;
 *  - material ID = scene material index + 1 (after the builder's duplicate-material merge);
 *  - class ID = the user's class of the material (`materialClasses[material index]`, >= 1), or kUnlabelledClass for
 *    materials without a class.
 * The palette colours are a deterministic function of the encoded ID and a seed (Jenkins' 32-bit integer hash, as in
 * Falcor's Utils/Math/HashUtils.slang), for viewing only.
 */

/** Encoded value of background pixels in every ID output. */
export const kBackgroundId = 0;
/** Class ID of geometry whose material has no class in `materialClasses`. */
export const kUnlabelledClass = 0xffffffff;
/** Largest class ID a user may assign (kUnlabelledClass is reserved). */
export const kMaxClassId = kUnlabelledClass - 1;
/**
 * Darkest palette channel level. Palette channels span [64, 255] so that no object colour comes close to the
 * transparent black of background.
 */
export const kMinPaletteLevel = 64;
// Number of palette levels above kMinPaletteLevel: 255 - 64 + 1.
const kPaletteLevelCount = 192;

/** Which ID the visualisation colours. Values mirror SEGMENTATION_VISUALIZE_* in SegmentationMap.cs.slang. */
export enum SegmentationVisualize {
    Instance = 0,
    Material = 1,
    Class = 2,
}

/** Encoded ID of a scene index (geometry instance or material index). */
export function encodeSceneIndex(index: number): number {
    return index + 1;
}

/** Class ID of material `materialIndex`: its entry in `materialClasses`, or kUnlabelledClass past the end. */
export function classOfMaterial(materialIndex: number, materialClasses: readonly number[]): number {
    return materialIndex < materialClasses.length ? materialClasses[materialIndex]! : kUnlabelledClass;
}

/** Jenkins' 32-bit integer hash (Falcor Utils/Math/HashUtils.slang jenkinsHash), in uint32 arithmetic. */
export function jenkinsHash(value: number): number {
    let a = value >>> 0;
    a = (a + 0x7ed55d16 + (a << 12)) >>> 0;
    a = (a ^ 0xc761c23c ^ (a >>> 19)) >>> 0;
    a = (a + 0x165667b1 + (a << 5)) >>> 0;
    a = ((a + 0xd3a2646c) ^ (a << 9)) >>> 0;
    a = (a + 0xfd7046c5 + (a << 3)) >>> 0;
    a = (a ^ 0xb55a4f09 ^ (a >>> 16)) >>> 0;
    return a;
}

/**
 * RGBA8 palette colour of an encoded ID: background is transparent black, every other ID an opaque colour whose
 * channels are bytes 0..2 of jenkinsHash(id ^ jenkinsHash(seed)), mapped to [kMinPaletteLevel, 255].
 */
export function paletteColour(encodedId: number, seed: number): [number, number, number, number] {
    if (encodedId === kBackgroundId) return [0, 0, 0, 0];
    const hash = jenkinsHash((encodedId ^ jenkinsHash(seed)) >>> 0);
    const level = (byte: number): number => kMinPaletteLevel + ((byte * kPaletteLevelCount) >>> 8);
    return [level(hash & 0xff), level((hash >>> 8) & 0xff), level((hash >>> 16) & 0xff), 255];
}
