import type { PropertyReader } from "../Utils/PropertyReader.js";
import {
    FieldFlags, FieldType, ResourceFormat, ResourceBindFlags, ResourceType, RuntimeError,
    Sampler, TextureAddressingMode, TextureFilteringMode,
    type Scene, type Properties, type Buffer, type CompileData, type ComputePass, type Device, type RenderData, type RenderPassReflection, type Texture,
} from "@web-falcor/falcor";
import {
    attestedEnvPair, defaultEnvTextureFormat, getEnvPrefilterSourceInfo, kEnvIrradianceSHBytes,
    isSupportedEnvTextureFormat, validateEnvTextureField, validateEnvTextureResource,
} from "./EnvPrefilterPass.js";

export enum DirectionalOcclusion { Legacy, Off, BentNormal }

const unitVisibilityGraphs = new Set([
    "BistroUnitVisibility", "RasterLightingTest", "SkyVisibilityTest", "EnvPrefilterFurnace",
    "EnvPrefilterSweep", "WiredSH", "UnwiredSH", "a189_blend_env_occ",
    "arch_DeferredLighting_set", "arch_DeferredLighting_ctor",
    "A217 DeferredLighting AO", "A217 forward translucency", "RasterPostTest",
]);

export function validateHistoricalControl(pass: string, graph: string, key: string): void {
    if (!unitVisibilityGraphs.has(graph))
        throw new RuntimeError(`${pass}: ${key} requires a named historical control graph (got '${graph}').`);
}

export function validateSkyControl(pass: string, graph: string, mode: string): void {
    if (mode === "Off" && !unitVisibilityGraphs.has(graph))
        throw new RuntimeError(`${pass}: envSpecularOcclusion 'Off' requires a unit-visibility control graph (got '${graph}').`);
}

const kSkySpecularSamplingModes = ["Auto", "BSDF", "MIS"] as const;
export type SkySpecularSamplingMode = (typeof kSkySpecularSamplingModes)[number];

export interface SkySamplingProperties {
    skySpecularSamples: number;
    skySpecularSeed: number;
    skySpecularSampling?: SkySpecularSamplingMode;
}

export function skySamplingModeOf(sampling: SkySamplingProperties): SkySpecularSamplingMode {
    return sampling.skySpecularSampling ?? "Auto";
}

export function readSkySampling(reader: PropertyReader, current: SkySamplingProperties): SkySamplingProperties {
    const skySpecularSamples = reader.structured("skySpecularSamples", current.skySpecularSamples, value => {
        if (typeof value !== "number" || !Number.isInteger(value) || value < 4 || value > 256 || (value & (value - 1)) !== 0)
            throw new RangeError("expected a power of two between 4 and 256");
        return value;
    });
    const skySpecularSeed = reader.integer("skySpecularSeed", current.skySpecularSeed, 0, 0xffffffff);
    const skySpecularSampling = reader.structured<SkySpecularSamplingMode>(
        "skySpecularSampling",
        skySamplingModeOf(current),
        value => {
            if (typeof value !== "string" || !(kSkySpecularSamplingModes as readonly string[]).includes(value))
                throw new RangeError(`expected one of ${kSkySpecularSamplingModes.join(", ")}`);
            return value as SkySpecularSamplingMode;
        },
    );
    return skySpecularSampling === "Auto"
        ? { skySpecularSamples, skySpecularSeed }
        : { skySpecularSamples, skySpecularSeed, skySpecularSampling };
}

export function readSkyControl(name: string, reader: PropertyReader, properties: Properties, current: SkyControl): SkyControl {
    const mode = reader.structured<SkyControl>("envSpecularOcclusion", current, value => {
        if (value !== "Auto" && value !== "On" && value !== "Off") throw new RangeError("expected Auto, On or Off");
        return value === "Off" ? "Off" : "On";
    });
    if (properties.getOpt("directionalOcclusion") !== "Off") return mode;
    if (properties.getOpt("envSpecularOcclusion") !== undefined && mode !== "Off")
        throw new RuntimeError(`${name}: conflicting directionalOcclusion and envSpecularOcclusion control settings.`);
    return "Off";
}
export type SkyControl = "On" | "Off";

export function reflectSkyClip(r: RenderPassReflection): void {
    r.addInput("clipBuffer", "Shared geometry clipping entries (16 bytes per instance)")
        .rawBuffer(0).bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
}

export function validateSkyReceiver(name: string, data: CompileData, scene: Scene | null, tracesSkyRays = true): void {
    if (scene && scene.getGeometryInstanceCount() > 0 && !scene.hasTriangleVisibilityData())
        throw new RuntimeError(`${name}: scene geometry requires a BVH and hit material data.`);
    if (name !== "DeferredLighting" && data.connectedResources?.getField("bentNormal"))
        throw new RuntimeError(`${name}: unknown specular input 'bentNormal'; remove the obsolete edge.`);
    const clip = data.connectedResources?.getField("clipBuffer");
    if (clip && (clip.type_ !== FieldType.RawBuffer || clip.width % 16 !== 0 ||
        (scene && clip.width !== 16 * scene.getGeometryInstanceCount())))
        throw new RuntimeError(`${name}: clipBuffer requires one 16-byte entry per instance.`);
    const [w,h] = data.defaultTexDims;
    for (const [field,format] of [
        ["vbuffer", ResourceFormat.RGBA32Uint], ["depth", ResourceFormat.D32Float],
        ["viewW", ResourceFormat.RGBA32Float], ["color", ResourceFormat.RGBA32Float],
        ["skyIndirect", ResourceFormat.RGBA32Float],
    ] as const) {
        const input = data.connectedResources?.getField(field);
        if (!input) continue;
        if (input.type_ !== FieldType.Texture2D || input.format_ !== format ||
            (input.width && input.width !== w) || (input.height && input.height !== h))
            throw new RuntimeError(`${name}: '${field}' requires a frame-sized ${ResourceFormat[format]} texture.`);
    }
    const geometry = data.inputSource?.(name === "ForwardAlphaBlend" ? "depth" : "vbuffer");
    const receiverClip = data.inputSource?.("clipBuffer");
    if (tracesSkyRays && receiverClip && geometry && typeof geometry.owner === "string") {
        const geometryClip = data.inputSource?.("clipBuffer", geometry.owner);
        if (geometryClip && (geometryClip.owner !== receiverClip.owner || geometryClip.field !== receiverClip.field))
            throw new RuntimeError(`${name}: clipBuffer must share the geometry producer's clipBuffer source.`);
    }
}

/** Call after format validation so malformed resources keep their specific diagnostics. */
export function validateEnvironmentProducer(name: string, data: CompileData): void {
    const cube = data.inputSource?.("envPrefiltered");
    const sh = data.inputSource?.("envIrradianceSH");
    if (!cube || !sh) return;
    if (cube.type === "External" || sh.type === "External") {
        if (cube.type !== sh.type)
            throw externalPairError(name);
        // Resource bindings can change between frames. readEnvironment checks identity on every execute.
        return;
    }
    if (cube.type !== "EnvPrefilterPass" || cube.owner !== sh.owner ||
        cube.field !== "envPrefiltered" || sh.field !== "envIrradianceSH")
        throw new RuntimeError(`${name}: envPrefiltered and envIrradianceSH must share an EnvPrefilterPass producer.`);
}

function externalPairError(name: string): RuntimeError {
    return new RuntimeError(`${name}: external envPrefiltered/envIrradianceSH must be a pair produced together by one EnvPrefilterPass.`);
}

export function bindSkyClip(root: ReturnType<ComputePass["getRootVar"]>, clip: Buffer | undefined): void {
    if (!clip) return;
    root["InstanceClipCB"]["gClipCount"] = clip.size / 16;
    root["gInstanceClip"] = clip;
}

/** A PMREM and its SH projection travel together. Missing edges in the explicit profile are graph errors. */
export function reflectEnvironment(r: RenderPassReflection, data: CompileData, device: Device, required: boolean): void {
    const source = data.connectedResources?.getField("envPrefiltered");
    const format = source && isSupportedEnvTextureFormat(source.format_, device) ? source.format_ : defaultEnvTextureFormat(device);
    const cube = r.addInput("envPrefiltered", "GGX-filtered environment radiance")
        .textureCube(0, 0, 0).format(format).bindFlags(ResourceBindFlags.ShaderResource);
    const sh = r.addInput("envIrradianceSH", "Nine L2 SH radiance coefficients")
        .rawBuffer(kEnvIrradianceSHBytes).bindFlags(ResourceBindFlags.ShaderResource);
    if (!required) {
        cube.flags(FieldFlags.Optional);
        sh.flags(FieldFlags.Optional);
    }
}

export function validateEnvironmentProfile(name: string, required: boolean, cube: boolean, sh: boolean): void {
    if (cube !== sh || (required && !cube))
        throw new RuntimeError(`${name}: 'envPrefiltered' and 'envIrradianceSH' must be connected together.`);
}

export function validateEnvironment(name: string, data: CompileData, device: Device, required: boolean): void {
    const cube = data.connectedResources?.getField("envPrefiltered");
    const sh = data.connectedResources?.getField("envIrradianceSH");
    validateEnvironmentProfile(name, required, Boolean(cube), Boolean(sh));
    validateEnvTextureField(name, "envPrefiltered", cube, FieldType.TextureCube, device);
    if (sh && (sh.type_ !== FieldType.RawBuffer || sh.width !== kEnvIrradianceSHBytes))
        throw new RuntimeError(`${name}: envIrradianceSH requires a 144-byte RawBuffer.`);
    validateEnvironmentProducer(name, data);
}

export function readEnvironment(name: string, data: RenderData, device: Device, required: boolean) {
    const cube = data.getTexture("envPrefiltered");
    const sh = data.getBuffer("envIrradianceSH");
    validateEnvironmentProfile(name, required, Boolean(cube), Boolean(sh));
    if (!cube && !sh && !required) return undefined;
    if (!cube || !sh || sh.size !== kEnvIrradianceSHBytes)
        throw new RuntimeError(`${name}: expected paired envPrefiltered and 144-byte envIrradianceSH resources.`);
    validateEnvTextureResource(name, "envPrefiltered", cube, ResourceType.TextureCube, device);
    if (!attestedEnvPair(cube, sh)) throw externalPairError(name);
    const info = getEnvPrefilterSourceInfo(data, cube)!;
    return { cube, sh, active: info.active, info };
}

export type EnvironmentInputs = NonNullable<ReturnType<typeof readEnvironment>>;

export function reflectEnvironmentImportance(r: RenderPassReflection, sampling: SkySpecularSamplingMode = "Auto"): void {
    const field = r
        .addInput("envImportance", "Equal-area octahedral luminance mip hierarchy for SampledSkyGGX MIS (A383)")
        .texture2D(0, 0, 1, 0)
        .format(ResourceFormat.R32Float)
        .bindFlags(ResourceBindFlags.ShaderResource);
    if (sampling !== "MIS") field.flags(FieldFlags.Optional);
}

export function validateEnvironmentImportance(
    name: string,
    data: CompileData,
    sampling: SkySpecularSamplingMode = "Auto",
): void {
    const field = data.connectedResources?.getField("envImportance");
    if (sampling === "MIS" && !field) {
        throw new RuntimeError(
            `${name}: skySpecularSampling 'MIS' requires a connected 'envImportance' edge (from EnvPrefilterPass).`,
        );
    }
    if (!field) return;
    if (
        field.type_ !== FieldType.Texture2D ||
        field.format_ !== ResourceFormat.R32Float ||
        field.sampleCount > 1 ||
        field.arraySize > 1 ||
        (field.width > 0 &&
            (field.width !== field.height ||
                (field.width & (field.width - 1)) !== 0 ||
                field.mipCount !== 1 + Math.floor(Math.log2(field.width))))
    ) {
        throw new RuntimeError(
            `${name}: 'envImportance' requires a square power-of-two R32Float Texture2D with a complete mip chain.`,
        );
    }
    const cube = data.connectedResources?.getField("envPrefiltered");
    const sh = data.connectedResources?.getField("envIrradianceSH");
    if (!cube || !sh) {
        throw new RuntimeError(
            `${name}: 'envImportance' requires paired 'envPrefiltered' and 'envIrradianceSH' edges from the same EnvPrefilterPass.`,
        );
    }
    const cubeSrc = data.inputSource?.("envPrefiltered");
    const impSrc = data.inputSource?.("envImportance");
    if (cubeSrc && impSrc) {
        if (cubeSrc.type === "External" || impSrc.type === "External") {
            if (cubeSrc.type !== impSrc.type) {
                throw new RuntimeError(
                    `${name}: external 'envImportance' must be paired with external 'envPrefiltered'/'envIrradianceSH' from one EnvPrefilterPass.`,
                );
            }
            return;
        }
        if (impSrc.type !== "EnvPrefilterPass" || impSrc.owner !== cubeSrc.owner || impSrc.field !== "envImportance") {
            throw new RuntimeError(`${name}: 'envImportance' and 'envPrefiltered' must share an EnvPrefilterPass producer.`);
        }
    }
}

export function readEnvironmentImportance(
    name: string,
    data: RenderData,
    sampling: SkySpecularSamplingMode,
    env: EnvironmentInputs | undefined,
): Texture | undefined {
    const map = data.getTexture("envImportance");
    if (sampling === "MIS" && !map) {
        throw new RuntimeError(
            `${name}: skySpecularSampling 'MIS' requires a connected 'envImportance' resource (from EnvPrefilterPass).`,
        );
    }
    if (!map) return undefined;
    if (
        !env ||
        map.type !== ResourceType.Texture2D ||
        map.format !== ResourceFormat.R32Float ||
        map.sampleCount > 1 ||
        map.arraySize > 1 ||
        map.width < 1 ||
        map.width !== map.height ||
        (map.width & (map.width - 1)) !== 0 ||
        map.mipCount !== 1 + Math.floor(Math.log2(map.width))
    ) {
        throw new RuntimeError(
            `${name}: 'envImportance' requires a square power-of-two R32Float Texture2D with a complete mip chain paired with 'envPrefiltered'.`,
        );
    }
    if (env.info.importance !== map) {
        throw new RuntimeError(`${name}: 'envImportance' must be produced together with 'envPrefiltered' by one EnvPrefilterPass.`);
    }
    return sampling === "BSDF" ? undefined : map;
}

export function bindEnvironment(root: ReturnType<ComputePass["getRootVar"]>, env: EnvironmentInputs, sampler: Sampler): void {
    root["gEnvPrefiltered"] = env.cube;
    root["gEnvPrefilteredSampler"] = sampler;
}

export function environmentSampler(device: Device): Sampler {
    return new Sampler(device, {
        magFilter: TextureFilteringMode.Linear, minFilter: TextureFilteringMode.Linear, mipFilter: TextureFilteringMode.Linear,
        addressModeU: TextureAddressingMode.Clamp, addressModeV: TextureAddressingMode.Clamp, addressModeW: TextureAddressingMode.Clamp,
    });
}

/** Source identity is scoped to the skyIndirect graph resource and the current graph execution. */
export function skyEnvironmentSources(data: RenderData): WeakMap<Texture, { cube: Texture; sh: Buffer }> {
    const key = "SkyVisibility.environmentSources";
    let sources = data.executionDictionary.get(key) as WeakMap<Texture, { cube: Texture; sh: Buffer }> | undefined;
    if (!sources) {
        sources = new WeakMap<Texture, { cube: Texture; sh: Buffer }>();
        data.executionDictionary.set(key, sources);
    }
    return sources;
}
