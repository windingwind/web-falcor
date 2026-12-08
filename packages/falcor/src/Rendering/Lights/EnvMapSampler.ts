/**
 * Environment map importance sampler mirroring
 * Falcor/Rendering/Lights/EnvMapSampler.{h,cpp}: builds a hierarchical
 * (full mip chain) luminance importance map with the unmodified upstream
 * EnvMapSamplerSetup.cs.slang kernel, then box-filters the chain via blits
 * (Texture::generateMips), exactly as native.
 */

import type { Device } from "../../Core/API/Device.js";
import type { RenderContext } from "../../Core/API/RenderContext.js";
import { Texture } from "../../Core/API/Texture.js";
import { Sampler, TextureAddressingMode, TextureFilteringMode } from "../../Core/API/Sampler.js";
import { ResourceBindFlags, ResourceType } from "../../Core/API/Types.js";
import { ResourceFormat } from "../../Core/API/Formats.js";
import { ComputePass } from "../../Core/Pass/ComputePass.js";
import type { ShaderVar } from "../../Core/Program/ParameterBlock.js";
import type { EnvMap } from "../../Scene/Lights/EnvMap.js";

const kShaderFilenameSetup = "Rendering/Lights/EnvMapSamplerSetup.cs.slang";
const kDefaultDimension = 512;
const kDefaultSpp = 64;

export class EnvMapSampler {
    private readonly importanceMap: Texture;
    private readonly importanceSampler: Sampler;

    /** Mirrors EnvMapSampler::getImportanceMap. */
    getImportanceMap(): Texture {
        return this.importanceMap;
    }

    constructor(
        private readonly device: Device,
        ctx: RenderContext,
        envMap: EnvMap,
        dimension = kDefaultDimension,
        samples = kDefaultSpp,
    ) {
        this.importanceSampler = createEnvImportanceSampler(device);

        // log2(N)+1 mips from NxN ... 1x1.
        const mips = Math.log2(dimension) + 1;
        this.importanceMap = new Texture(device, {
            type: ResourceType.Texture2D,
            width: dimension,
            height: dimension,
            arraySize: 1,
            mipLevels: mips,
            format: ResourceFormat.R32Float,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget | ResourceBindFlags.UnorderedAccess,
            name: "EnvMapSampler::importanceMap",
        });

        buildEnvImportanceMap(createEnvImportanceSetup(device), ctx, envMap, this.importanceMap, samples);
    }

    bindShaderData(var_: ShaderVar): void {
        bindEnvImportanceMap(var_, this.importanceMap, this.importanceSampler);
    }
}

/** Sampler for the equal-area importance hierarchy, whose levels contain cell averages. */
export function createEnvImportanceSampler(device: Device): Sampler {
    return new Sampler(device, {
        magFilter: TextureFilteringMode.Point,
        minFilter: TextureFilteringMode.Point,
        mipFilter: TextureFilteringMode.Point,
        addressModeU: TextureAddressingMode.Clamp,
        addressModeV: TextureAddressingMode.Clamp,
        addressModeW: TextureAddressingMode.Clamp,
    });
}

export function createEnvImportanceSetup(device: Device): ComputePass {
    return ComputePass.create(device, { path: kShaderFilenameSetup });
}

/** Builds the native hierarchy from an arbitrary lat-long Texture2D + Sampler into a caller-owned graph resource. */
export function buildEnvImportanceMapFromTexture(
    setup: ComputePass,
    ctx: RenderContext,
    envTexture: Texture,
    envSampler: Sampler,
    target: Texture,
    samples = kDefaultSpp,
): void {
    const root = setup.getRootVar();
    root["gEnvMap"] = envTexture;
    root["gEnvSampler"] = envSampler;
    root["gImportanceMap"] = target;
    const samplesX = Math.max(1, Math.floor(Math.sqrt(samples)));
    const samplesY = Math.floor(samples / samplesX);
    root["CB"]["outputDim"] = [target.width, target.height];
    root["CB"]["outputDimInSamples"] = [target.width * samplesX, target.height * samplesY];
    root["CB"]["numSamples"] = [samplesX, samplesY];
    root["CB"]["invSamples"] = 1 / (samplesX * samplesY);
    setup.execute(ctx, target.width, target.height);
    target.generateMips(ctx);
}

/** Builds the native hierarchy into a caller-owned graph resource. */
export function buildEnvImportanceMap(setup: ComputePass, ctx: RenderContext, envMap: EnvMap, target: Texture, samples = kDefaultSpp): void {
    buildEnvImportanceMapFromTexture(setup, ctx, envMap.texture, envMap.sampler, target, samples);
}

export function bindEnvImportanceMap(var_: ShaderVar, map: Texture, sampler: Sampler): void {
    var_["importanceBaseMip"] = map.mipCount - 1;
    var_["importanceInvDim"] = [1 / map.width, 1 / map.height];
    var_["importanceMap"] = map;
    var_["importanceSampler"] = sampler;
}
