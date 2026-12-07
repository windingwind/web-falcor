/*
 * Copyright (C) 2015 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/**
 * First-class environment prefiltering render-graph node (AUDIT P0-1 / A191).
 *
 * Ports Google Filament's PMREM GGX specular prefilter and L2 spherical harmonics irradiance
 * projection (Apache-2.0; see THIRD-PARTY-NOTICES.md and licenses/Filament-Apache-2.0.txt).
 *
 * Consumes either the scene's EnvMap or an optional lat-long Texture2D input (`envMap`), and
 * outputs two persistent RenderGraph edges:
 *  - `envPrefiltered` (TextureCube, RGBA32Float or RGBA16Float, `mipLevels` mips): GGX-convolved PMREM
 *    mapped with Filament's quadratic perceptual-roughness-to-LOD curve (`lod = maxLod * r * (2 - r)`).
 *  - `envIrradianceSH` (RawBuffer, 144 B = 9 x float4): L2 SH radiance coefficients integrated
 *    over the cubemap with Filament's exact spherical texel solid angle (`areaElement`).
 */

import {
    ComputePass,
    DefineList,
    FieldFlags,
    FieldType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    RuntimeError,
    Sampler,
    Texture,
    TextureAddressingMode,
    TextureFilteringMode,
    kMaxPossible,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type Field,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kCaptureShaderFile = "RenderPasses/RasterLighting/EnvPrefilterCapture.cs.slang";
const kDownsampleShaderFile = "RenderPasses/RasterLighting/EnvPrefilterDownsample.cs.slang";
const kSpecularShaderFile = "RenderPasses/RasterLighting/EnvPrefilterSpecular.cs.slang";
const kSHShaderFile = "RenderPasses/RasterLighting/EnvPrefilterSH.cs.slang";

/** Byte size of the `envIrradianceSH` structured buffer (9 float4 L2 SH coefficients). */
export const kEnvIrradianceSHBytes = 9 * 16;

/**
 * Filterable RGB/RGBA color & HDR formats accepted by environment texture inputs (`EnvPrefilterPass.envMap`,
 * `DeferredLighting.envPrefiltered`). `RGBA32Float` additionally requires WebGPU `float32-filterable`.
 */
export const kSupportedEnvTextureFormats: readonly ResourceFormat[] = [
    ResourceFormat.RGBA16Float,
    ResourceFormat.RGBA32Float,
    ResourceFormat.R11G11B10Float,
    ResourceFormat.RGB9E5Float,
    ResourceFormat.RGBA8Unorm,
    ResourceFormat.RGBA8UnormSrgb,
    ResourceFormat.BGRA8Unorm,
    ResourceFormat.BGRA8UnormSrgb,
    ResourceFormat.RGB10A2Unorm,
];

const kSupportedEnvFormatSet = new Set<ResourceFormat>(kSupportedEnvTextureFormats);

export function deviceSupportsFloat32Filterable(device: Device): boolean {
    const features = (device as { gpuDevice?: { features?: { has(name: string): boolean } } }).gpuDevice?.features;
    // Stub devices in CPU contract tests omit gpuDevice; treat RGBA32Float as supported unless a real GPUDevice lacks the feature.
    return features ? features.has("float32-filterable") : true;
}

export function defaultEnvTextureFormat(device: Device): ResourceFormat {
    return deviceSupportsFloat32Filterable(device) ? ResourceFormat.RGBA32Float : ResourceFormat.RGBA16Float;
}

export function isSupportedEnvTextureFormat(format: ResourceFormat, device: Device): boolean {
    if (!kSupportedEnvFormatSet.has(format)) return false;
    if (format === ResourceFormat.RGBA32Float && !deviceSupportsFloat32Filterable(device)) return false;
    return true;
}

export function validateEnvTextureField(
    passName: string,
    fieldName: string,
    field: Field | undefined,
    expectedType: FieldType.Texture2D | FieldType.TextureCube,
    device: Device,
): void {
    if (!field) return;
    if (field.type_ !== expectedType) {
        throw new RuntimeError(
            `${passName}: input '${fieldName}' must have resource type ${FieldType[expectedType]}, got ${FieldType[field.type_]}.`,
        );
    }
    if (expectedType === FieldType.TextureCube && field.width > 0 && field.height > 0 && field.width !== field.height) {
        throw new RuntimeError(
            `${passName}: cubemap input '${fieldName}' must have square faces (width === height), got ${field.width}x${field.height}.`,
        );
    }
    if (field.sampleCount > 1) {
        throw new RuntimeError(`${passName}: input '${fieldName}' must be single-sampled (sampleCount = 1), got ${field.sampleCount}.`);
    }
    if (field.arraySize > 1) {
        throw new RuntimeError(`${passName}: input '${fieldName}' must have arraySize = 1, got ${field.arraySize}.`);
    }
    if (!isSupportedEnvTextureFormat(field.format_, device)) {
        const fmtName = ResourceFormat[field.format_] ?? String(field.format_);
        throw new RuntimeError(
            `${passName}: input '${fieldName}' requires a filterable RGB/RGBA floating-point or unorm color texture format (e.g. RGBA16Float, RGBA32Float with float32-filterable, R11G11B10Float, RGB9E5Float, RGBA8Unorm), got ${fmtName}.`,
        );
    }
}

export function validateEnvTextureResource(
    passName: string,
    fieldName: string,
    tex: Texture | undefined,
    expectedType: ResourceType.Texture2D | ResourceType.TextureCube,
    device: Device,
): void {
    if (!tex) return;
    if (tex.type !== expectedType) {
        throw new RuntimeError(
            `${passName}: input '${fieldName}' must be a ${ResourceType[expectedType]} resource, got ${ResourceType[tex.type]}.`,
        );
    }
    if (tex.sampleCount > 1 || tex.arraySize > 1) {
        throw new RuntimeError(
            `${passName}: input '${fieldName}' must be non-multisampled with arraySize = 1 (got sampleCount=${tex.sampleCount}, arraySize=${tex.arraySize}).`,
        );
    }
    if (!isSupportedEnvTextureFormat(tex.format, device)) {
        const fmtName = ResourceFormat[tex.format] ?? String(tex.format);
        throw new RuntimeError(
            `${passName}: input '${fieldName}' requires a filterable RGB/RGBA floating-point or unorm color format, got ${fmtName}.`,
        );
    }
}

/** Per-execution metadata paired with an `envPrefiltered` edge (same R2 pattern as `GBufferNormalPolicy`). */
export interface EnvPrefilterSourceInfo {
    readonly active: boolean;
    readonly isOverride: boolean;
    readonly sourceTexture?: Texture;
    readonly irradianceSH: Buffer;
    readonly importance?: Texture;
}

const kEnvPrefilterSourceKey = "envPrefilterSourceInfo";

const producedEnvironment = new WeakMap<Texture, EnvPrefilterSourceInfo>();

export function attestedEnvPair(cube: Texture, sh: Buffer): boolean {
    return producedEnvironment.get(cube)?.irradianceSH === sh;
}

function setEnvPrefilterSourceInfo(renderData: RenderData, envPrefiltered: Texture, info: EnvPrefilterSourceInfo): void {
    let map = renderData.executionDictionary.get(kEnvPrefilterSourceKey) as WeakMap<Texture, EnvPrefilterSourceInfo> | undefined;
    if (!map) {
        map = new WeakMap<Texture, EnvPrefilterSourceInfo>();
        renderData.executionDictionary.set(kEnvPrefilterSourceKey, map);
    }
    map.set(envPrefiltered, info);
    producedEnvironment.set(envPrefiltered, info);
}

export function getEnvPrefilterSourceInfo(renderData: RenderData, envPrefiltered: Texture): EnvPrefilterSourceInfo | undefined {
    const map = renderData.executionDictionary.get(kEnvPrefilterSourceKey) as WeakMap<Texture, EnvPrefilterSourceInfo> | undefined;
    return map?.get(envPrefiltered) ?? producedEnvironment.get(envPrefiltered);
}

const kUpdatePolicies = ["OnChange", "Always"] as const;
export type EnvPrefilterUpdatePolicy = (typeof kUpdatePolicies)[number];

export const kDefaultEnvPrefilterResolution = 256;
export const kDefaultEnvPrefilterMipLevels = 6;
export const kDefaultEnvPrefilterSampleCount = 256;
export const kDefaultEnvPrefilterUpdatePolicy: EnvPrefilterUpdatePolicy = "OnChange";

const kMinResolution = 32;
const kMaxResolution = 1024;
const kMaxImportanceResolution = 2048;
const kMinSampleCount = 16;
const kMaxSampleCount = 4096;
const kImportanceShaderFile = "RenderPasses/RasterLighting/EnvImportance.cs.slang";
/** Target cubemap face resolution used for exact-solid-angle SH projection (64x64x6 = 24,576 texels). */
const kShTargetFaceSize = 64;

function isPowerOfTwo(n: number): boolean {
    return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/** Filament inverse quadratic mapping: mip index -> perceptual roughness in [0, 1]. */
export function lodToPerceptualRoughness(lod: number, maxLod: number): number {
    if (maxLod <= 0 || lod <= 0) return 0;
    const u = Math.min(Math.max(lod / maxLod, 0), 1);
    return Math.min(Math.max(1 - Math.sqrt(Math.max(0, 1 - u)), 0), 1);
}

export class EnvPrefilterPass extends RenderPass {
    private resolution = kDefaultEnvPrefilterResolution;
    private mipLevels = kDefaultEnvPrefilterMipLevels;
    private sampleCount = kDefaultEnvPrefilterSampleCount;
    /** 0 = auto (min(1024, 2 * resolution)); otherwise explicit power-of-two octahedral importance map size in [32, 2048]. */
    private importanceResolution = 0;
    /**
     * `"OnChange"` caches against Scene.envMap object identity, intensity, tint, rotation, and pass filter properties.
     * Producers that mutate a texture in place select `"Always"`; external `envMap` input edges always update per frame.
     */
    private updatePolicy: EnvPrefilterUpdatePolicy = kDefaultEnvPrefilterUpdatePolicy;

    private capturePass: ComputePass | null = null;
    private captureKey = "";
    private importanceSetupPass: ComputePass | null = null;
    private importanceReducePass: ComputePass | null = null;
    private downsamplePass: ComputePass | null = null;
    private specularPass: ComputePass | null = null;
    private shPass: ComputePass | null = null;

    private srcCube: Texture | null = null;
    private cubeLinearSampler: Sampler | null = null;
    private envLinearSampler: Sampler | null = null;

    private lastCacheKey = "";
    private lastEnvTexture: Texture | null = null;
    private lastPrefiltered: Texture | null = null;
    private lastShBuffer: Buffer | null = null;
    private lastImportance: Texture | undefined = undefined;

    private effectiveImportanceResolution(res = this.resolution, impRes = this.importanceResolution): number {
        return impRes > 0 ? impRes : Math.min(kMaxResolution, 2 * res);
    }

    constructor(device: Device, props: Properties = new Properties()) {
        super(device);
        this.setProperties(props);
    }

    /** Validates the whole update atomically; unknown keys or invalid values throw without mutating state. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("EnvPrefilterPass", props);
        const resolution = reader.structured<number>("resolution", this.resolution, (value) => {
            if (typeof value !== "number" || !Number.isInteger(value) || value < kMinResolution || value > kMaxResolution || !isPowerOfTwo(value)) {
                throw new Error(`resolution must be a power-of-two integer in [${kMinResolution}, ${kMaxResolution}] (got ${String(value)})`);
            }
            return value;
        });
        const maxMips = 1 + Math.floor(Math.log2(resolution));
        const mipLevels = reader.integer("mipLevels", this.mipLevels, 1, maxMips);
        if (mipLevels > maxMips) {
            throw new Error(`EnvPrefilterPass: mipLevels (${mipLevels}) exceeds maximum mip count (${maxMips}) for resolution ${resolution}`);
        }
        const sampleCount = reader.integer("sampleCount", this.sampleCount, kMinSampleCount, kMaxSampleCount);
        const importanceResolution = reader.structured<number>("importanceResolution", this.importanceResolution, (value) => {
            if (
                typeof value !== "number" ||
                !Number.isInteger(value) ||
                (value !== 0 && (value < kMinResolution || value > kMaxImportanceResolution || !isPowerOfTwo(value)))
            ) {
                throw new Error(
                    `importanceResolution must be 0 (auto) or a power-of-two integer in [${kMinResolution}, ${kMaxImportanceResolution}] (got ${String(value)})`,
                );
            }
            return value;
        });
        const updatePolicy = reader.structured<EnvPrefilterUpdatePolicy>("updatePolicy", this.updatePolicy, (value) => {
            if (typeof value !== "string" || !(kUpdatePolicies as readonly string[]).includes(value)) {
                throw new Error(`unknown updatePolicy '${String(value)}' (${kUpdatePolicies.join(", ")})`);
            }
            return value as EnvPrefilterUpdatePolicy;
        });
        reader.rejectUnknown();

        const prevImpSize = this.effectiveImportanceResolution();
        const nextImpSize = this.effectiveImportanceResolution(resolution, importanceResolution);
        const layoutChanged = resolution !== this.resolution || mipLevels !== this.mipLevels || nextImpSize !== prevImpSize;
        const filterChanged = layoutChanged || sampleCount !== this.sampleCount;
        this.resolution = resolution;
        this.mipLevels = mipLevels;
        this.sampleCount = sampleCount;
        this.importanceResolution = importanceResolution;
        this.updatePolicy = updatePolicy;
        if (filterChanged) this.invalidateCache();
        if (layoutChanged) this.requestRecompile();
    }

    override getProperties(): Properties {
        return new Properties({
            resolution: this.resolution,
            mipLevels: this.mipLevels,
            sampleCount: this.sampleCount,
            updatePolicy: this.updatePolicy,
            ...(this.importanceResolution > 0 ? { importanceResolution: this.importanceResolution } : {}),
        });
    }

    override renderUI(ui: UIWidgets): void {
        ui.dropdown("Update policy", [...kUpdatePolicies], this.updatePolicy, (v) =>
            this.setProperties(new Properties({ updatePolicy: v })),
        );
        ui.slider("Sample count", this.sampleCount, kMinSampleCount, 1024, 16, (v) =>
            this.setProperties(new Properties({ sampleCount: Math.round(v) })),
        );
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const outFormat = defaultEnvTextureFormat(this.device);
        const connectedEnv = compileData.connectedResources?.getField("envMap");
        const inFormat =
            connectedEnv && isSupportedEnvTextureFormat(connectedEnv.format_, this.device)
                ? connectedEnv.format_
                : outFormat;
        r.addInput("envMap", "Optional lat-long HDR environment texture (overrides Scene.envMap)")
            .texture2D(0, 0, 1, 0)
            .format(inFormat)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("lightingState", "LightEdit / SceneLighting ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("envPrefiltered", "Filament PMREM GGX prefiltered specular cubemap")
            .textureCube(this.resolution, this.resolution, this.mipLevels)
            .format(outFormat)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Persistent);
        r.addOutput("envIrradianceSH", "L2 spherical harmonics irradiance coefficients (9 x float4)")
            .rawBuffer(kEnvIrradianceSHBytes)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Persistent);
        const impSize = this.effectiveImportanceResolution();
        r.addOutput("envImportance", "Equal-area octahedral luminance mip hierarchy for SampledSkyGGX MIS (A383)")
            .texture2D(impSize, impSize, 1, 1 + Math.floor(Math.log2(impSize)))
            .format(ResourceFormat.R32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional | FieldFlags.Persistent);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        validateEnvTextureField(
            "EnvPrefilterPass",
            "envMap",
            compileData.connectedResources?.getField("envMap"),
            FieldType.Texture2D,
            this.device,
        );
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.capturePass = null;
        this.captureKey = "";
        this.invalidateCache();
    }

    private invalidateCache(): void {
        this.lastCacheKey = "";
        this.lastEnvTexture = null;
        this.lastPrefiltered = null;
        this.lastShBuffer = null;
        this.lastImportance = undefined;
    }

    private buildImportance(ctx: RenderContext, map: Texture, sky: Texture, active: boolean): void {
        this.importanceSetupPass ??= ComputePass.create(this.device, { path: kImportanceShaderFile });
        const setup = this.importanceSetupPass.getRootVar();
        setup["CB"]["gSize"] = map.width;
        setup["CB"]["gClear"] = active ? 0 : 1;
        setup["gOutput"] = map.getView(0, 1);
        setup["gSky"] = sky;
        setup["gSampler"] = this.cubeLinearSampler!;
        this.importanceSetupPass.execute(ctx, map.width, map.height);

        this.importanceReducePass ??= ComputePass.create(this.device, {
            path: kImportanceShaderFile,
            defines: new DefineList().add("REDUCE_IMPORTANCE", 1),
        });
        const reduce = this.importanceReducePass.getRootVar();
        for (let mip = 1; mip < map.mipCount; ++mip) {
            const size = Math.max(1, map.width >> mip);
            reduce["CB"]["gSize"] = size;
            reduce["gPrevious"] = map.getView(mip - 1, 1);
            reduce["gOutput"] = map.getView(mip, 1);
            this.importanceReducePass.execute(ctx, size, size);
        }
    }

    private ensureResources(): void {
        const cubeFormat = defaultEnvTextureFormat(this.device);
        if (!this.srcCube || this.srcCube.width !== this.resolution || this.srcCube.format !== cubeFormat) {
            this.srcCube?.destroy();
            this.srcCube = new Texture(this.device, {
                type: ResourceType.TextureCube,
                width: this.resolution,
                height: this.resolution,
                arraySize: 1,
                mipLevels: kMaxPossible,
                format: cubeFormat,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                name: "EnvPrefilterPass::srcCube",
            });
        }
        if (!this.cubeLinearSampler) {
            this.cubeLinearSampler = new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Clamp,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
        }
        if (!this.envLinearSampler) {
            this.envLinearSampler = new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Wrap,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
        }
        this.downsamplePass ??= ComputePass.create(this.device, { path: kDownsampleShaderFile });
        this.specularPass ??= ComputePass.create(this.device, { path: kSpecularShaderFile });
        this.shPass ??= ComputePass.create(this.device, { path: kSHShaderFile });
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const envPrefiltered = renderData.getTexture("envPrefiltered")!;
        const envIrradianceSH = renderData.getBuffer("envIrradianceSH")!;
        const envImportance = renderData.getTexture("envImportance");
        const envInput = renderData.getTexture("envMap");
        validateEnvTextureResource("EnvPrefilterPass", "envMap", envInput, ResourceType.Texture2D, this.device);
        const env = envInput ? null : (this.scene && this.scene.useEnvLight ? this.scene.getEnvMap() : null);
        const hasEnv = !!envInput || !!env;
        setEnvPrefilterSourceInfo(renderData, envPrefiltered, {
            active: hasEnv,
            isOverride: envInput !== undefined,
            sourceTexture: envInput,
            irradianceSH: envIrradianceSH,
            importance: envImportance,
        });

        const cacheKey = envInput
            ? ""
            : `${env ? `${env.intensity}|${env.tint.join(",")}|${env.rotationDeg.join(",")}` : "none"}|${this.resolution}|${this.mipLevels}|${this.sampleCount}|${this.effectiveImportanceResolution()}`;

        if (
            this.updatePolicy === "OnChange" &&
            !envInput &&
            cacheKey === this.lastCacheKey &&
            (env?.texture ?? null) === this.lastEnvTexture &&
            envPrefiltered === this.lastPrefiltered &&
            envIrradianceSH === this.lastShBuffer &&
            envImportance === this.lastImportance
        ) {
            return;
        }

        this.ensureResources();
        const srcCube = this.srcCube!;

        if (!hasEnv) {
            // Zero-fill every mip of envPrefiltered and all 9 SH entries when no environment is active.
            const specRoot = this.specularPass!.getRootVar();
            specRoot["gSrcCube"] = srcCube;
            specRoot["gLinearSampler"] = this.cubeLinearSampler!;
            for (let mip = 0; mip < envPrefiltered.mipCount; mip++) {
                const mipSize = Math.max(1, envPrefiltered.width >> mip);
                const cb = specRoot["CB"];
                cb["gDstSize"] = mipSize;
                cb["gBaseSize"] = this.resolution;
                cb["gSampleCount"] = this.sampleCount;
                cb["gLinearRoughness"] = 0;
                cb["gSrcMaxLod"] = 0;
                cb["gZeroFill"] = 1;
                specRoot["gDstMip"] = envPrefiltered.getView(mip, 1, 0, 6, "2d-array");
                this.specularPass!.execute(ctx, mipSize, mipSize, 6);
            }
            const shRoot = this.shPass!.getRootVar();
            shRoot["CB"]["gFaceSize"] = this.resolution;
            shRoot["CB"]["gZeroFill"] = 1;
            shRoot["gSrcCubeMip"] = srcCube.getView(0, 1, 0, 6, "2d-array");
            shRoot["gSH"] = envIrradianceSH;
            this.shPass!.execute(ctx, 64, 1, 1);

            if (envImportance) this.buildImportance(ctx, envImportance, srcCube, false);
            this.lastCacheKey = cacheKey;
            this.lastEnvTexture = null;
            this.lastPrefiltered = envPrefiltered;
            this.lastShBuffer = envIrradianceSH;
            this.lastImportance = envImportance;
            return;
        }

        // Stage 1: Capture equirectangular source into srcCube mip 0 and envPrefiltered mip 0.
        const captureDefines = envInput
            ? new DefineList().add("USE_ENV_INPUT", 1)
            : this.scene!.getSceneDefines().add("USE_ENV_INPUT", 0);
        const capKey = captureDefines.key();
        if (!this.capturePass || capKey !== this.captureKey) {
            this.capturePass = ComputePass.create(this.device, { path: kCaptureShaderFile, defines: captureDefines });
            this.captureKey = capKey;
        }
        const capRoot = this.capturePass.getRootVar();
        const srcTex = envInput ?? env!.texture;
        if (envInput) {
            capRoot["gEnvMapInput"] = envInput;
            capRoot["gEnvSampler"] = this.envLinearSampler!;
        } else {
            this.scene!.bindShaderData(capRoot);
        }
        const capCb = capRoot["CB"];
        capCb["gFaceSize"] = this.resolution;
        capCb["gEnvWidth"] = srcTex.width;
        capCb["gEnvHeight"] = srcTex.height;
        capCb["gEnvMaxLod"] = Math.max(0, srcTex.mipCount - 1);
        capRoot["gSrcCubeMip0"] = srcCube.getView(0, 1, 0, 6, "2d-array");
        capRoot["gPrefilteredMip0"] = envPrefiltered.getView(0, 1, 0, 6, "2d-array");
        this.capturePass.execute(ctx, this.resolution, this.resolution, 6);

        // Stage 2: Build solid-angle-weighted source cubemap mip chain for filtered importance sampling.
        const dsRoot = this.downsamplePass!.getRootVar();
        for (let mip = 1; mip < srcCube.mipCount; mip++) {
            const srcSize = Math.max(1, srcCube.width >> (mip - 1));
            const dstSize = Math.max(1, srcCube.width >> mip);
            const dsCb = dsRoot["CB"];
            dsCb["gSrcSize"] = srcSize;
            dsCb["gDstSize"] = dstSize;
            dsRoot["gSrcMip"] = srcCube.getView(mip - 1, 1, 0, 6, "2d-array");
            dsRoot["gDstMip"] = srcCube.getView(mip, 1, 0, 6, "2d-array");
            this.downsamplePass!.execute(ctx, dstSize, dstSize, 6);
        }

        // Stage 3: Filament PMREM GGX prefilter for mip 1 .. mipLevels - 1.
        const maxLod = Math.max(1, envPrefiltered.mipCount - 1);
        const srcMaxLod = Math.max(0, srcCube.mipCount - 1);
        const specRoot = this.specularPass!.getRootVar();
        specRoot["gSrcCube"] = srcCube;
        specRoot["gLinearSampler"] = this.cubeLinearSampler!;
        for (let mip = 1; mip < envPrefiltered.mipCount; mip++) {
            const mipSize = Math.max(1, envPrefiltered.width >> mip);
            const perceptualRoughness = lodToPerceptualRoughness(mip, maxLod);
            const linearRoughness = perceptualRoughness * perceptualRoughness;
            const cb = specRoot["CB"];
            cb["gDstSize"] = mipSize;
            cb["gBaseSize"] = this.resolution;
            cb["gSampleCount"] = this.sampleCount;
            cb["gLinearRoughness"] = linearRoughness;
            cb["gSrcMaxLod"] = srcMaxLod;
            cb["gZeroFill"] = 0;
            specRoot["gDstMip"] = envPrefiltered.getView(mip, 1, 0, 6, "2d-array");
            this.specularPass!.execute(ctx, mipSize, mipSize, 6);
        }

        // Stage 4: Filament exact-solid-angle L2 SH irradiance projection from a <= 64x64 mip of srcCube.
        const shMip = Math.min(
            srcCube.mipCount - 1,
            Math.max(0, Math.round(Math.log2(this.resolution / Math.min(this.resolution, kShTargetFaceSize)))),
        );
        const shFaceSize = Math.max(1, srcCube.width >> shMip);
        const shRoot = this.shPass!.getRootVar();
        shRoot["CB"]["gFaceSize"] = shFaceSize;
        shRoot["CB"]["gZeroFill"] = 0;
        shRoot["gSrcCubeMip"] = srcCube.getView(shMip, 1, 0, 6, "2d-array");
        shRoot["gSH"] = envIrradianceSH;
        this.shPass!.execute(ctx, 64, 1, 1);

        if (envImportance) this.buildImportance(ctx, envImportance, srcCube, true);
        this.lastCacheKey = cacheKey;
        this.lastEnvTexture = env?.texture ?? null;
        this.lastPrefiltered = envPrefiltered;
        this.lastShBuffer = envIrradianceSH;
        this.lastImportance = envImportance;
    }
}

registerRenderPass("EnvPrefilterPass", (device, props) => new EnvPrefilterPass(device, props), {
    desc: "Filament PMREM GGX specular prefilter cubemap + L2 SH diffuse irradiance node",
});
