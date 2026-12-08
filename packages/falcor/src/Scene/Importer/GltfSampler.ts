import type { MaterialTextureSampler } from "../Material/MaterialTextureSampler.js";

export interface GltfSampler {
    readonly magFilter?: number;
    readonly minFilter?: number;
    readonly wrapS?: number;
    readonly wrapT?: number;
}

export function parseGltfSampler(sampler: GltfSampler): MaterialTextureSampler {
    const wraps = { 10497: "repeat", 33071: "clamp-to-edge", 33648: "mirror-repeat" } as const;
    const mins = {
        9728: ["nearest", "none"],
        9729: ["linear", "none"],
        9984: ["nearest", "nearest"],
        9985: ["linear", "nearest"],
        9986: ["nearest", "linear"],
        9987: ["linear", "linear"],
    } as const;
    const mag = sampler.magFilter ?? 9729;
    const min = mins[(sampler.minFilter ?? 9987) as keyof typeof mins];
    const wrapU = wraps[(sampler.wrapS ?? 10497) as keyof typeof wraps];
    const wrapV = wraps[(sampler.wrapT ?? 10497) as keyof typeof wraps];
    if ((mag !== 9728 && mag !== 9729) || !min || !wrapU || !wrapV)
        throw new Error("glTF texture sampler has an invalid filter or wrap mode.");
    return { magFilter: mag === 9728 ? "nearest" : "linear", minFilter: min[0], mipFilter: min[1], wrapU, wrapV };
}
