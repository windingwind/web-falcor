/** Material-role conversion uses specification values, not a shader transcription. */
import { describe, expect, it } from "vitest";
import {
    applyGltfMaterialUvTransform,
    convertGltfTexturePixels,
    getGltfMaterialUvTransform,
    GltfTextureRole,
} from "../src/Scene/Importer/GltfMaterialTextures.js";

describe("glTF material texture roles", () => {
    it("multiplies metal/rough linearly and ignores alpha", () => {
        const result = convertGltfTexturePixels(new Uint8Array([200, 128, 240, 0]), GltfTextureRole.MetalRough, [0, 0.5, 0.25, 1], false);
        expect(Array.from(result)).toEqual([0, 64, 60, 255]);
    });
    it("multiplies encoded color in linear space and retains mask alpha", () => {
        const result = convertGltfTexturePixels(new Uint8Array([255, 255, 255, 128]), GltfTextureRole.BaseColor, [0.5, 1, 0, 0.5], true);
        expect(Array.from(result)).toEqual([188, 255, 0, 64]);
        const opaque = convertGltfTexturePixels(new Uint8Array([255, 0, 0, 0]), GltfTextureRole.BaseColor, [1, 1, 1, 1], true, 1, true);
        expect(Array.from(opaque)).toEqual([255, 0, 0, 255]);
    });
    it("flattens a scaled normal without color-space conversion", () => {
        const normal = convertGltfTexturePixels(new Uint8Array([200, 150, 255, 0]), GltfTextureRole.Normal, [1, 1, 1, 1], false, 0);
        expect(Array.from(normal)).toEqual([128, 128, 255, 255]);
    });
    it("decodes the blue channel of an RGB normal map even when every blue sample is zero", () => {
        const source = new Uint8Array([128, 128, 0, 255, 200, 128, 0, 255]);
        const factors = [1, 1, 1, 1];
        const normal = convertGltfTexturePixels(source, GltfTextureRole.Normal, factors, false);
        expect(Array.from(normal)).toEqual([128, 128, 0, 255, 191, 128, 17, 255]);
        const flat = convertGltfTexturePixels(source, GltfTextureRole.Normal, factors, false, 0);
        expect(Array.from(flat)).toEqual([128, 128, 0, 255, 128, 128, 0, 255]);
    });
    it("bakes one shared transformed UV set and leaves disagreeing slots raw", () => {
        const transform = getGltfMaterialUvTransform({
            normalTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [2, 3], rotation: Math.PI / 2, offset: [1, 2] } } },
        });
        const uv = new Float32Array([1, 1]);
        applyGltfMaterialUvTransform(uv, transform);
        expect(uv[0]).toBeCloseTo(4, 6);
        expect(uv[1]).toBeCloseTo(0, 6);
        // Slots that disagree (another UV set or transform) are no longer baked: the vertices stay raw (identity).
        expect(getGltfMaterialUvTransform({ normalTexture: { index: 0, texCoord: 1 } })).toEqual({ offset: [0, 0], scale: [1, 1], rotation: 0 });
        expect(
            getGltfMaterialUvTransform({
                pbrMetallicRoughness: { baseColorTexture: { index: 0 } },
                normalTexture: { index: 1, extensions: { KHR_texture_transform: { scale: [2, 2] } } },
            }),
        ).toEqual({ offset: [0, 0], scale: [1, 1], rotation: 0 });
    });
});
