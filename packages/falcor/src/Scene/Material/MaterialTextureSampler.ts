/** Per-texture sampling state for material slots. Undefined uses the scene's default sampler. */
export interface MaterialTextureSampler {
    readonly magFilter: "nearest" | "linear";
    readonly minFilter: "nearest" | "linear";
    readonly mipFilter: "none" | "nearest" | "linear";
    readonly wrapU: "repeat" | "clamp-to-edge" | "mirror-repeat";
    readonly wrapV: "repeat" | "clamp-to-edge" | "mirror-repeat";
}

/** Shader features needed by the complete set of material textures in a scene. */
export enum MaterialTextureSamplerFeatures {
    Authored = 1,
    Linear = 2,
    LinearMip = 4,
}

// Packed above the five existing bucket/tiling bits in materialTextureUvScale.z.
export function encodeMaterialTextureSampler(sampler: MaterialTextureSampler | undefined): number {
    if (!sampler) return 0;
    const address = { repeat: 0, "clamp-to-edge": 1, "mirror-repeat": 2 } as const;
    const mip = { none: 0, nearest: 1, linear: 2 } as const;
    return (
        1 |
        (Number(sampler.magFilter === "linear") << 1) |
        (Number(sampler.minFilter === "linear") << 2) |
        (mip[sampler.mipFilter] << 3) |
        (address[sampler.wrapU] << 5) |
        (address[sampler.wrapV] << 7)
    ) << 5;
}
