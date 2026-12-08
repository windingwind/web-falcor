import { describe, expect, it } from "vitest";
import { parseGltfSampler } from "../src/Scene/Importer/GltfSampler.js";
import {
    encodeMaterialTextureSampler,
    MaterialTextureSamplerFeatures as Features,
} from "../src/Scene/Material/MaterialTextureSampler.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

describe("A484 glTF sampler fast path", () => {
    it("keeps authored default metadata without enabling the software shader", () => {
        const sampler = parseGltfSampler({ magFilter: 9729, minFilter: 9987, wrapS: 10497, wrapT: 10497 });
        const textures = new TextureManager();
        const id = textures.addTexture({ bitmap: {} as ImageBitmap, srgb: true, sampler });
        expect(textures.getSource(id)?.sampler).toEqual(sampler);
        expect(encodeMaterialTextureSampler(sampler)).toBe(0);
        expect(encodeMaterialTextureSampler(parseGltfSampler({}))).toBe(0);
        expect(textures.samplerFeatures).toBe(0);
    });

    it("enables only the shader features used by genuinely different samplers", () => {
        const nearest = parseGltfSampler({ magFilter: 9728, minFilter: 9984 });
        const clamped = parseGltfSampler({ wrapS: 33071 });
        const textures = new TextureManager();
        textures.addTexture({ bitmap: {} as ImageBitmap, srgb: true, sampler: nearest });
        expect(encodeMaterialTextureSampler(nearest)).not.toBe(0);
        expect(textures.samplerFeatures).toBe(Features.Authored);
        textures.addTexture({ bitmap: {} as ImageBitmap, srgb: true, sampler: clamped });
        expect(encodeMaterialTextureSampler(clamped)).not.toBe(0);
        expect(textures.samplerFeatures).toBe(Features.Authored | Features.Linear | Features.LinearMip);
    });
});
