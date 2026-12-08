/**
 * Reference path tracer mirroring Source/RenderPasses/PathTracer (host side of
 * GeneratePaths + TracePass; the resolve pass is skipped for fixed spp == 1,
 * as native does). TracePass runs as the WebFalcor compute megakernel over
 * software ray queries (see the TracePass.rt.slang override).
 *
 * Limits (documented in docs parity matrix): fixed spp == 1 only (no
 * adaptive sampleCount input), guide outputs supported via ResolvePass, no
 * NRD outputs, no RTXDI/SER; rayCount/pathLength await the PixelStats port.
 *
 * Web addition: the scene's first GridVolume is path traced (property
 * `useGridVolumes`, on by default; see PathTracedGridVolume.ts). Scenes without
 * grid volumes compile the same kernels as before.
 */

import {
    PixelDebug,
    PixelStats,
    Buffer,
    ComputePass,
    FieldFlags,
    FieldType,
    readFrameClockState,
    bindEnvImportanceMap,
    buildEnvImportanceMapFromTexture,
    createEnvImportanceSampler,
    createEnvImportanceSetup,
    EmissivePowerSampler,
    EnvMapSampler,
    LightBVHSampler,
    RTXDI,
    kDefaultLightBVHSamplerOptions,
    kDefaultRTXDIOptions,
    kMaxLeafTriangleCount,
    kRTXDIBiasCorrections,
    getRTXDITileLayout,
    kSolidAngleBoundMethods,
    serializeRTXDIOptions,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    SAMPLE_GENERATOR_SOBOL,
    SAMPLE_GENERATOR_TINY_UNIFORM,
    SampleGenerator,
    Sampler,
    Texture,
    TextureAddressingMode,
    TextureFilteringMode,
    registerRenderPass,
    type CompileData,
    type Device,
    type EnvMap,
    type LightBVHOptions,
    type LightBVHSamplerOptions,
    type PropertyValue,
    type RTXDIOptions,
    type RenderContext,
    type ShaderVar,
    type UIWidgets,
    GeometryType,
    IOSize,
    Logger,
    MaterialType,
    calculateIOSize,
    RenderPassRefreshFlags,
    kRenderPassGBufferAdjustShadingNormals
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    kDefaultMotionSteps,
    kDefaultShutterPosition,
    kDefaultShutterTime,
    kMaxMotionSteps,
    kMinMotionSteps,
    kMotionBlurShutterPositions,
    resolveMotionBlurShutterWindow,
    validateMotionSteps,
    type MotionBlurShutterPosition,
} from "./MotionBlurShutter.js";
import { validateSurfaceWetnessProvenance } from "../Weather/SurfaceWetness.js";
import {
    defaultEnvTextureFormat,
    isSupportedEnvTextureFormat,
    validateEnvTextureField,
    validateEnvTextureResource,
} from "../RasterLighting/EnvPrefilterPass.js";
import { pathLightBufferSize, readPathLightDistribution, type PathLightSamplerMode } from "./PathLightSampler.js";
import {
    GridVolumeTracing,
    gridVolumeDefines,
    gridVolumeTracing,
    heightFogDefines,
    kDefaultPathHeightFog,
    kDefaultUseGridVolumes,
    pathHeightFogProperties,
    readPathHeightFog,
    readUseGridVolumes,
    reportGridVolumeLimits,
    useGridVolumesProperties,
    type PathHeightFogSettings,
} from "./PathTracedGridVolume.js";

const kGeneratePathsFile = "RenderPasses/PathTracer/GeneratePaths.cs.slang";
const kTracePassFile = "RenderPasses/PathTracer/TracePass.rt.slang";
const kResolvePassFile = "RenderPasses/PathTracer/ResolvePass.cs.slang";

/** Mirrors EmissiveLightSamplerType (EmissiveLightSamplerType.slangh). */
const kEmissiveSamplerTypes: Record<string, number> = { Uniform: 0, LightBVH: 1, Power: 2 };

const kScreenTileDim = 16;

/**
 * NRD outputs (native kOutputChannels). §9: RGB10A2Unorm and R16Float aren't storage formats in
 * WebGPU; those outputs use RGBA16Float / R32Float like GBufferRT's normWRoughnessMaterialID.
 * Resolve-side outputs are written by the resolve pass, the others by the path tracer.
 */
const kNRDOutputs: [name: string, member: string, desc: string, format: ResourceFormat, additional: boolean, resolved: boolean][] = [
    ["nrdDiffuseRadianceHitDist", "outputNRDDiffuseRadianceHitDist", "Output demodulated diffuse color (linear) and hit distance", ResourceFormat.RGBA32Float, false, true],
    ["nrdSpecularRadianceHitDist", "outputNRDSpecularRadianceHitDist", "Output demodulated specular color (linear) and hit distance", ResourceFormat.RGBA32Float, false, true],
    ["nrdEmission", "primaryHitEmission", "Output primary surface emission", ResourceFormat.RGBA32Float, false, false],
    ["nrdDiffuseReflectance", "primaryHitDiffuseReflectance", "Output primary surface diffuse reflectance", ResourceFormat.RGBA16Float, false, false],
    ["nrdSpecularReflectance", "primaryHitSpecularReflectance", "Output primary surface specular reflectance", ResourceFormat.RGBA16Float, false, false],
    ["nrdDeltaReflectionRadianceHitDist", "outputNRDDeltaReflectionRadianceHitDist", "Output demodulated delta reflection color (linear)", ResourceFormat.RGBA32Float, true, true],
    ["nrdDeltaReflectionReflectance", "deltaReflectionReflectance", "Output delta reflection reflectance color (linear)", ResourceFormat.RGBA16Float, true, false],
    ["nrdDeltaReflectionEmission", "deltaReflectionEmission", "Output delta reflection emission color (linear)", ResourceFormat.RGBA32Float, true, false],
    ["nrdDeltaReflectionNormWRoughMaterialID", "deltaReflectionNormWRoughMaterialID", "Output delta reflection world normal, roughness, and material ID", ResourceFormat.RGBA16Float, true, false],
    ["nrdDeltaReflectionPathLength", "deltaReflectionPathLength", "Output delta reflection path length", ResourceFormat.R32Float, true, false],
    ["nrdDeltaReflectionHitDist", "deltaReflectionHitDist", "Output delta reflection hit distance", ResourceFormat.R32Float, true, false],
    ["nrdDeltaTransmissionRadianceHitDist", "outputNRDDeltaTransmissionRadianceHitDist", "Output demodulated delta transmission color (linear)", ResourceFormat.RGBA32Float, true, true],
    ["nrdDeltaTransmissionReflectance", "deltaTransmissionReflectance", "Output delta transmission reflectance color (linear)", ResourceFormat.RGBA16Float, true, false],
    ["nrdDeltaTransmissionEmission", "deltaTransmissionEmission", "Output delta transmission emission color (linear)", ResourceFormat.RGBA32Float, true, false],
    ["nrdDeltaTransmissionNormWRoughMaterialID", "deltaTransmissionNormWRoughMaterialID", "Output delta transmission world normal, roughness, and material ID", ResourceFormat.RGBA16Float, true, false],
    ["nrdDeltaTransmissionPathLength", "deltaTransmissionPathLength", "Output delta transmission path length", ResourceFormat.R32Float, true, false],
    ["nrdDeltaTransmissionPosW", "deltaTransmissionPosW", "Output delta transmission position", ResourceFormat.RGBA32Float, true, false],
    ["nrdResidualRadianceHitDist", "outputNRDResidualRadianceHitDist", "Output residual color (linear) and hit distance", ResourceFormat.RGBA32Float, false, true],
];
/** The primary-hit outputs that drive OUTPUT_NRD_DATA (native beginFrame); the rest drive OUTPUT_NRD_ADDITIONAL_DATA. */
const kNRDDataOutputs = ["nrdDiffuseRadianceHitDist", "nrdSpecularRadianceHitDist", "nrdResidualRadianceHitDist", "nrdEmission", "nrdDiffuseReflectance", "nrdSpecularReflectance"];
/** NRDSampleData stride in WGSL (NRDBuffers override): NRDRadiance is 32 bytes (float3 aligns to 16). */
const kNRDSampleDataSize = 96;
const kNoRegion = 0xffffffff;
/** UI range for the bounce sliders (Params.slang kMaxBounces). */
const kMaxBounces = 254;
/** Native Falcor kMaxSamplesPerPixel (Params.slang:73, "maximum supported"; validateOptions clamps fixed and variable mode alike). Larger values are rejected loudly. */
const kMaxSamplesPerPixel = 16;

const kMISHeuristics = ["Balance", "PowerTwo", "PowerExp"] as const;

/**
 * Russian-roulette survival rule. "throughput" is the web default (A206: sqrt(max|thp|) from rrStartBounce, capped at rrMaxSurvival).
 * "native" is Falcor's rule: survival = min(1, luminance(thp)) from vertex 0, so rrStartBounce and rrMaxSurvival do not apply.
 */
const kRouletteModes = ["throughput", "native"] as const;

/** LightBVHSampler::Options as native serializes it (solidAngleBoundMethod by name). */
function serializeLightBVHOptions(o: typeof kDefaultLightBVHSamplerOptions): Record<string, unknown> {
    const bound = Object.keys(kSolidAngleBoundMethods).find((k) => kSolidAngleBoundMethods[k] === o.solidAngleBoundMethod) ?? o.solidAngleBoundMethod;
    return { ...o, buildOptions: { ...o.buildOptions }, solidAngleBoundMethod: bound };
}
const kSampleColorBytes = 16; // Native ColorType::RGBA32F is a float4.
const kSampleGuideBytes = 32; // Native GuideData occupies eight 32-bit words.
// Preserve the native enum index for RayDiffs. RayCones (index 1) is unsupported.
const kTexLODModes = ["Mip0", "", "RayDiffs"] as const;
const kMaxUint32 = 0xffffffff;
const kMaxFloat32 = 3.402823466e38;
const kDefaultRTXDIBufferLimits = {
    maxBufferSize: 268435456,
    maxStorageBufferBindingSize: 134217728,
};
function readEnumIndex(reader: PropertyReader, key: string, current: number, names: readonly string[]): number {
    return reader.structured(key, current, (value) => {
        const index = typeof value === "string" ? names.indexOf(value) : value;
        if (typeof index !== "number" || !Number.isInteger(index) || index < 0 || !names[index]) {
            throw new Error(`expected one of ${names.filter(Boolean).join(", ")}`);
        }
        return index;
    });
}

function readRecord(value: unknown): Record<string, unknown> {
    if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error("expected an object");
    return value as Record<string, unknown>;
}

function readOptionSet(name: string, value: unknown): PropertyReader {
    return new PropertyReader(name, new Properties(readRecord(value) as Record<string, PropertyValue>));
}

function readOptionName<T extends string>(reader: PropertyReader, key: string, current: T, names: readonly T[]): T {
    return reader.structured(key, current, (value) => {
        const name = names.find((candidate) => candidate === value);
        if (name === undefined) throw new Error(`expected one of ${names.join(", ")}`);
        return name;
    });
}

function readRTXDIOptions(value: unknown, current: RTXDIOptions): RTXDIOptions {
    const reader = readOptionSet("RTXDIOptions", value);
    const next = {
        mode: readOptionName(reader, "mode", current.mode, ["NoResampling", "SpatialResampling", "TemporalResampling", "SpatiotemporalResampling"]),
        presampledTileCount: reader.integer("presampledTileCount", current.presampledTileCount, 1, kMaxUint32),
        presampledTileSize: reader.integer("presampledTileSize", current.presampledTileSize, 1, kMaxUint32),
        storeCompactLightInfo: reader.boolean("storeCompactLightInfo", current.storeCompactLightInfo),
        localLightCandidateCount: reader.integer("localLightCandidateCount", current.localLightCandidateCount, 0, kMaxUint32),
        infiniteLightCandidateCount: reader.integer("infiniteLightCandidateCount", current.infiniteLightCandidateCount, 0, kMaxUint32),
        envLightCandidateCount: reader.integer("envLightCandidateCount", current.envLightCandidateCount, 0, kMaxUint32),
        brdfCandidateCount: reader.integer("brdfCandidateCount", current.brdfCandidateCount, 0, kMaxUint32),
        brdfCutoff: reader.number("brdfCutoff", current.brdfCutoff, 0, 1),
        testCandidateVisibility: reader.boolean("testCandidateVisibility", current.testCandidateVisibility),
        biasCorrection: readEnumIndex(reader, "biasCorrection", current.biasCorrection, kRTXDIBiasCorrections),
        depthThreshold: reader.number("depthThreshold", current.depthThreshold, 0, kMaxFloat32),
        normalThreshold: reader.number("normalThreshold", current.normalThreshold, 0, 1),
        samplingRadius: reader.number("samplingRadius", current.samplingRadius, 0, kMaxFloat32),
        spatialSampleCount: reader.integer("spatialSampleCount", current.spatialSampleCount, 0, kMaxUint32),
        spatialIterations: reader.integer("spatialIterations", current.spatialIterations, 0, kMaxUint32),
        maxHistoryLength: reader.integer("maxHistoryLength", current.maxHistoryLength, 0, kMaxUint32),
        boilingFilterStrength: reader.number("boilingFilterStrength", current.boilingFilterStrength, 0, 1),
        rayEpsilon: reader.number("rayEpsilon", current.rayEpsilon, 0, kMaxFloat32),
        useEmissiveTextures: reader.boolean("useEmissiveTextures", current.useEmissiveTextures),
        enableVisibilityShortcut: reader.boolean("enableVisibilityShortcut", current.enableVisibilityShortcut),
        enablePermutationSampling: reader.boolean("enablePermutationSampling", current.enablePermutationSampling),
    };
    reader.rejectUnknown();
    return next;
}

function readBVHBuildOptions(value: unknown, current: LightBVHOptions): LightBVHOptions {
    const reader = readOptionSet("buildOptions", value);
    const next = {
        splitHeuristicSelection: readOptionName(reader, "splitHeuristicSelection", current.splitHeuristicSelection, ["Equal", "BinnedSAH", "BinnedSAOH"]),
        maxTriangleCountPerLeaf: reader.integer("maxTriangleCountPerLeaf", current.maxTriangleCountPerLeaf, 1, kMaxLeafTriangleCount),
        binCount: reader.integer("binCount", current.binCount, 2, 65536),
        volumeEpsilon: reader.number("volumeEpsilon", current.volumeEpsilon, 0, kMaxFloat32),
        splitAlongLargest: reader.boolean("splitAlongLargest", current.splitAlongLargest),
        useVolumeOverSA: reader.boolean("useVolumeOverSA", current.useVolumeOverSA),
        useLeafCreationCost: reader.boolean("useLeafCreationCost", current.useLeafCreationCost),
        createLeavesASAP: reader.boolean("createLeavesASAP", current.createLeavesASAP),
        allowRefitting: reader.boolean("allowRefitting", current.allowRefitting),
        usePreintegration: reader.boolean("usePreintegration", current.usePreintegration),
        useLightingCones: reader.boolean("useLightingCones", current.useLightingCones),
    };
    reader.rejectUnknown();
    return next;
}

function readBVHOptions(value: unknown, current: LightBVHSamplerOptions): LightBVHSamplerOptions {
    const reader = readOptionSet("lightBVHOptions", value);
    const next = {
        buildOptions: reader.structured("buildOptions", current.buildOptions, (value) => readBVHBuildOptions(value, current.buildOptions)),
        useBoundingCone: reader.boolean("useBoundingCone", current.useBoundingCone),
        useLightingCone: reader.boolean("useLightingCone", current.useLightingCone),
        disableNodeFlux: reader.boolean("disableNodeFlux", current.disableNodeFlux),
        useUniformTriangleSampling: reader.boolean("useUniformTriangleSampling", current.useUniformTriangleSampling),
        solidAngleBoundMethod: reader.structured("solidAngleBoundMethod", current.solidAngleBoundMethod, (value) => {
            const method = typeof value === "string" && Object.hasOwn(kSolidAngleBoundMethods, value)
                ? kSolidAngleBoundMethods[value] : value;
            if (typeof method !== "number" || !Object.values(kSolidAngleBoundMethods).includes(method)) {
                throw new Error(`expected one of ${Object.keys(kSolidAngleBoundMethods).join(", ")}`);
            }
            return method;
        }),
    };
    reader.rejectUnknown();
    return next;
}

export class PathTracer extends RenderPass {
    private generatePass: ComputePass | null = null;
    private resolvePass: ComputePass | null = null;
    private outputGuideData = false;
    private outputNRDData = false;
    private outputNRDAdditionalData = false;
    private useNRDDemodulation = true;
    /** Pixel-buffer region per connected NRD output (NRDBuffers override). */
    private nrdRegions = new Map<string, number>();
    private nrdSampleData: Buffer | null = null;
    private nrdPixelData: Buffer | null = null;
    private nrdCopyPasses = new Map<string, ComputePass>();
    private fixedSampleCount = true;
    private sampleGuideData: Buffer | null = null;
    private sampleColor: Buffer | null = null;
    private sampleOffset: Texture | null = null;
    private sampleCountInput: Texture | null = null;
    private statsEnabled = false;
    private viewDirInput: Texture | null = null;
    private useViewDir = false;
    private wetnessMapInput: Texture | null = null;
    private wetNormalInput: Texture | null = null;
    private useSurfaceWetness = false;
    private statsBuffer: Buffer | null = null;
    private statsResolvePass: ComputePass | null = null;
    private pixelStats: PixelStats | null = null;
    /** Mirrors mpPixelDebug (shader print()/assert() for one selected pixel; UI in "Debugging"). */
    readonly pixelDebug = new PixelDebug(this.device);
    private tracePass: ComputePass | null = null;
    /** Mirrors mpTraceDeltaReflectionPass / mpTraceDeltaTransmissionPass (NRD additional data). */
    private traceDeltaReflectionPass: ComputePass | null = null;
    private traceDeltaTransmissionPass: ComputePass | null = null;
    private sceneDefinesKey = "";
    private frameCount = 0;
    /** The runtime PathTracerParams members native's Debugging UI and Python edit. */
    private readonly params = { useFixedSeed: false, fixedSeed: 1, specularRoughnessThreshold: 0.25, lodBias: 0 };
    private rngMode: "ScreenSpace" | "WorldSpace" = "ScreenSpace";
    private worldRngQuantizeScale = 1.0;
    private worldRngOrigin: [number, number, number] | null = null;
    private sampleGenerator!: SampleGenerator;
    // Dummies for optional members that survive dead-code elimination
    // (viewDir/sampleCount/... are only live for other configurations).
    private dummyTexFloat: Texture | null = null;
    private dummyTexUint: Texture | null = null;
    private outputDummies = new Map<string, Texture>();
    private dummyBufferA: Buffer | null = null;
    private dummyBufferB: Buffer | null = null;
    private dummySampler: Sampler | null = null;
    private envMapSampler: EnvMapSampler | null = null;
    private automaticEnvSource: EnvMap | null = null;
    private envImportanceSampler?: Sampler;
    private hasEnvMapOverride = false;
    private envOverrideSampler: Sampler | null = null;
    private envOverrideSetup: ComputePass | null = null;
    private envOverrideImportanceMap: Texture | null = null;
    private hasLightDistribution = false;
    private lightDistributionMode?: PathLightSamplerMode;

    // StaticParams (defaults mirror PathTracer.h).
    private samplesPerPixel = 1;
    private maxSurfaceBounces = 12;
    private maxDiffuseBounces = 3;
    private maxSpecularBounces = 3;
    private maxTransmissionBounces = 12; // supplies the default total through A254 inheritance
    private maxTransparentBounces = 8;
    private useBSDFSampling = true;
    private useRussianRoulette = true;
    private rrStartBounce = 3;
    private rrMaxSurvival = 0.95;
    private rouletteMode = 0; // throughput
    private sampleClampDirect = 0;
    /** A343: 0 = off (native has no clamp). The A206 default of 10 clipped legitimate emitter light seen through glass (vertex >= 3) and biased the energy low. */
    private sampleClampIndirect = 0;
    /** Pass-wide Cycles geometry cutoff in [0, 1]. Cycles authors it per object. */
    private shadowTerminatorGeometryOffset = 0.1;
    private useNEE = true;
    private useMIS = true;
    private misHeuristic = 0; // Balance
    private misPowerExponent = 2;
    private useAlphaTest = true;
    private adjustShadingNormals = false;
    private gbufferAdjustShadingNormals = false;
    private sampleGeneratorType = SAMPLE_GENERATOR_TINY_UNIFORM;
    private maxNestedMaterials = 2;
    private useLightsInDielectricVolumes = false;
    private disableCaustics = false;
    /** Stored and scripted as natively; §9: SER is an NVAPI feature, so USE_SER stays 0. */
    private useSER = true;
    private outputSize = IOSize.Default;
    private fixedOutputSize: [number, number] = [512, 512];
    private emissiveSampler = "LightBVH"; // native default (PathTracer.h)
    private powerSampler: EmissivePowerSampler | null = null;
    private powerSamplerVersion = -1;
    private lightBVHSampler: LightBVHSampler | null = null;
    /** Scene.emissiveVersion the LightBVH was built/refit for (native LightCollection update flags). */
    private lightBVHVersion = -1;
    private lightBVHOptions = kDefaultLightBVHSamplerOptions;
    private cameraShutter = false;
    private objectMotionBlur = false;
    private shutterTime = kDefaultShutterTime;
    private shutterPosition: MotionBlurShutterPosition = kDefaultShutterPosition;
    private motionSteps = kDefaultMotionSteps;
    private primaryLodMode = 0; // TexLODMode::Mip0
    private useRTXDI = false;
    private rtxdiOptions: RTXDIOptions = kDefaultRTXDIOptions;
    private rtxdi: RTXDI | null = null;
    private dummyMvec: import("@web-falcor/falcor").Texture | null = null;
    /** Trace density-bearing grid volumes (web addition, PathTracedGridVolume.ts). */
    private mUseGridVolumes: boolean = kDefaultUseGridVolumes;
    /** Analytical exponential/homogeneous height fog (A355, params shared with FroxelFog). */
    private mHeightFog: PathHeightFogSettings = kDefaultPathHeightFog;

    constructor(device: Device, props: Properties) {
        super(device);
        this.applyProperties(props, true);
    }

    override setProperties(props: Properties): void {
        this.applyProperties(props, false);
    }

    private applyProperties(props: Properties, isConstructor: boolean): void {
        const reader = new PropertyReader("PathTracer", props);
        const explicitSurface = props.has("maxSurfaceBounces");
        const surface = reader.roundedInteger("maxSurfaceBounces", this.maxSurfaceBounces, 0, kMaxBounces);
        // A supplied total is the default for any per-type cap omitted from this dictionary.
        const diffuse = reader.roundedInteger("maxDiffuseBounces", explicitSurface ? surface : this.maxDiffuseBounces, 0, kMaxBounces);
        const specular = reader.roundedInteger("maxSpecularBounces", explicitSurface ? surface : this.maxSpecularBounces, 0, kMaxBounces);
        const transmission = reader.roundedInteger("maxTransmissionBounces", explicitSurface ? surface : this.maxTransmissionBounces, 0, kMaxBounces);
        // Existing recipes may assert the fixed format by name or by its native enum value.
        reader.structured("colorFormat", "RGBA32F", (value) => {
            if (value !== "RGBA32F" && value !== 0) throw new Error("expected RGBA32F (PathTracer radiance format is fixed)");
            return "RGBA32F";
        });
        const fixedSeed = reader.integer("fixedSeed", this.params.fixedSeed, 0, 0xffffffff);
        const nextParams = {
            useFixedSeed: this.params.useFixedSeed || props.has("fixedSeed"),
            fixedSeed,
            specularRoughnessThreshold: reader.number("specularRoughnessThreshold", this.params.specularRoughnessThreshold, 0, 1),
            lodBias: reader.number("lodBias", this.params.lodBias, -16, 16),
        };
        const next = {
            samplesPerPixel: reader.roundedInteger("samplesPerPixel", this.samplesPerPixel, 1, kMaxSamplesPerPixel),
            // New graphs without a total adopt Falcor's largest-cap default. An established
            // total stays a hard limit when a per-type cap exceeds it, as in Cycles.
            maxSurfaceBounces: isConstructor && !explicitSurface ? Math.max(diffuse, specular, transmission) : surface,
            maxDiffuseBounces: diffuse,
            maxSpecularBounces: specular,
            maxTransmissionBounces: transmission,
            maxTransparentBounces: reader.integer("maxTransparentBounces", this.maxTransparentBounces, 0, kMaxBounces),
            useBSDFSampling: reader.boolean("useBSDFSampling", this.useBSDFSampling),
            useRussianRoulette: reader.boolean("useRussianRoulette", this.useRussianRoulette),
            rrStartBounce: reader.integer("rrStartBounce", this.rrStartBounce, 1, kMaxBounces),
            rrMaxSurvival: reader.number("rrMaxSurvival", this.rrMaxSurvival, 0.01, 1),
            rouletteMode: readEnumIndex(reader, "rouletteMode", this.rouletteMode, kRouletteModes),
            sampleClampDirect: reader.number("sampleClampDirect", this.sampleClampDirect, 0, kMaxFloat32),
            sampleClampIndirect: reader.number("sampleClampIndirect", this.sampleClampIndirect, 0, kMaxFloat32),
            shadowTerminatorGeometryOffset: reader.number("shadowTerminatorGeometryOffset", this.shadowTerminatorGeometryOffset, 0, 1),
            useNEE: reader.boolean("useNEE", this.useNEE),
            useMIS: reader.boolean("useMIS", this.useMIS),
            useAlphaTest: reader.boolean("useAlphaTest", this.useAlphaTest),
            emissiveSampler: reader.structured("emissiveSampler", this.emissiveSampler, (value) => {
                if (typeof value !== "string" || !Object.hasOwn(kEmissiveSamplerTypes, value)) throw new Error("expected a registered sampler name");
                return value;
            }),
            misHeuristic: readEnumIndex(reader, "misHeuristic", this.misHeuristic, kMISHeuristics),
            misPowerExponent: reader.number("misPowerExponent", this.misPowerExponent, 0, Number.MAX_VALUE),
            sampleGeneratorType: reader.integer("sampleGenerator", this.sampleGeneratorType, 0, SAMPLE_GENERATOR_SOBOL),
            adjustShadingNormals: reader.boolean("adjustShadingNormals", this.adjustShadingNormals),
            maxNestedMaterials: reader.roundedInteger("maxNestedMaterials", this.maxNestedMaterials, 1, 4),
            useLightsInDielectricVolumes: reader.boolean("useLightsInDielectricVolumes", this.useLightsInDielectricVolumes),
            disableCaustics: reader.boolean("disableCaustics", this.disableCaustics),
            useSER: reader.boolean("useSER", this.useSER),
            useNRDDemodulation: reader.boolean("useNRDDemodulation", this.useNRDDemodulation),
            mUseGridVolumes: readUseGridVolumes(reader, this.mUseGridVolumes),
            mHeightFog: readPathHeightFog(reader, this.mHeightFog),
            outputSize: readEnumIndex(reader, "outputSize", this.outputSize, ["Default", "Fixed", "Full", "Half", "Quarter", "Double"]),
            fixedOutputSize: reader.structured("fixedOutputSize", this.fixedOutputSize, (value) => {
                const size = Array.isArray(value) ? undefined : readRecord(value);
                const dims = Array.isArray(value) ? value : [size?.x, size?.y];
                if (dims.length !== 2 || !dims.every((dim) => typeof dim === "number" && Number.isInteger(dim) && dim > 0)) {
                    throw new Error("expected two positive integer dimensions");
                }
                return [dims[0] as number, dims[1] as number];
            }),
            cameraShutter: reader.boolean("cameraShutter", this.cameraShutter),
            objectMotionBlur: reader.boolean("objectMotionBlur", this.objectMotionBlur),
            shutterTime: reader.number("shutterTime", this.shutterTime, 0, 1),
            shutterPosition: readOptionName(reader, "shutterPosition", this.shutterPosition, kMotionBlurShutterPositions),
            motionSteps: validateMotionSteps(reader.integer("motionSteps", this.motionSteps, kMinMotionSteps, kMaxMotionSteps)),
            useRTXDI: reader.boolean("useRTXDI", this.useRTXDI),
            rtxdiOptions: reader.structured("RTXDIOptions", this.rtxdiOptions, (value) => readRTXDIOptions(value, this.rtxdiOptions)),
            primaryLodMode: readEnumIndex(reader, "primaryLodMode", this.primaryLodMode, kTexLODModes),
            lightBVHOptions: reader.structured("lightBVHOptions", this.lightBVHOptions, (value) => readBVHOptions(value, this.lightBVHOptions)),
            rngMode: reader.structured<"ScreenSpace" | "WorldSpace">("rngMode", this.rngMode, (value) => {
                if (value !== "ScreenSpace" && value !== "WorldSpace") {
                    throw new Error(`unknown rngMode '${String(value)}' (ScreenSpace, WorldSpace)`);
                }
                return value;
            }),
            worldRngQuantizeScale: reader.number("worldRngQuantizeScale", this.worldRngQuantizeScale, 0.25, 4.0),
            worldRngOrigin: reader.structured<[number, number, number] | null>("worldRngOrigin", this.worldRngOrigin, (value) => {
                if (value === null) return null;
                if (!Array.isArray(value) || value.length !== 3 || value.some((v) => typeof v !== "number" || !Number.isFinite(v))) {
                    throw new Error("worldRngOrigin must be null or [x, y, z] of finite numbers");
                }
                return [value[0]!, value[1]!, value[2]!];
            }),
        };
        reader.rejectUnknown();
        const usesShutterRays = next.cameraShutter || next.objectMotionBlur;
        if (usesShutterRays && (next.useRTXDI || next.primaryLodMode !== 0)) {
            throw new Error("PathTracer: cameraShutter/objectMotionBlur requires RTXDI off and primaryLodMode Mip0");
        }
        if (usesShutterRays && next.rngMode === "WorldSpace") {
            throw new Error("PathTracer: cameraShutter/objectMotionBlur cannot be combined with rngMode 'WorldSpace' (shutter rays have no primary V-buffer hit)");
        }
        if (next.useRTXDI || props.has("RTXDIOptions")) {
            const deviceLimits = this.device.gpuDevice?.limits;
            if (deviceLimits) getRTXDITileLayout(next.rtxdiOptions, deviceLimits);
            const { presampledTileCount, presampledTileSize } = next.rtxdiOptions;
            if (presampledTileCount > 65535 || presampledTileSize > 65535) {
                throw new Error("RTXDIOptions presampledTileCount and presampledTileSize must fit the WebGPU default dispatch limits");
            }
            getRTXDITileLayout(next.rtxdiOptions, kDefaultRTXDIBufferLimits, 0, "WebGPU default");
        }

        if (!this.sampleGenerator || next.sampleGeneratorType !== this.sampleGeneratorType) {
            this.sampleGenerator = SampleGenerator.create(this.device, next.sampleGeneratorType);
        }
        if (JSON.stringify(next.lightBVHOptions) !== JSON.stringify(this.lightBVHOptions) || next.emissiveSampler !== this.emissiveSampler) {
            this.lightBVHSampler = null;
            this.powerSampler = null;
        }
        if (next.useRTXDI !== this.useRTXDI || JSON.stringify(next.rtxdiOptions) !== JSON.stringify(this.rtxdiOptions)) this.rtxdi = null;
        const reflectionChanged = next.outputSize !== this.outputSize || next.fixedOutputSize !== this.fixedOutputSize
            || (next.cameraShutter || next.objectMotionBlur) !== (this.cameraShutter || this.objectMotionBlur);
        Object.assign(this, next);
        const keys = Object.keys(props.toJSON());
        const onlyWorldRngUniform = keys.length > 0 && keys.every((k) => k === "worldRngOrigin" || k === "worldRngQuantizeScale");
        Object.assign(this.params, nextParams);
        if (!onlyWorldRngUniform) this.recreatePrograms();
        if (reflectionChanged) this.requestRecompile();
    }

    private usesShutterRays(): boolean {
        return this.cameraShutter || this.objectMotionBlur;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = calculateIOSize(this.outputSize, this.fixedOutputSize, compileData.defaultTexDims);
        const usesShutterRays = this.usesShutterRays();
        if (!usesShutterRays) {
            r.addInput("vbuffer", "Fullscreen V-buffer for the primary hits").bindFlags(ResourceBindFlags.ShaderResource);
        }
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter clock for objectMotionBlur shutter window")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("lightDistribution", "Optional PathLightSampler distribution. Unwired graphs use uniform next-event selection")
            .rawBuffer(0).bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("environmentImportance", "PathLightSampler environment luminance hierarchy")
            .texture2D(0, 0, 1, 0).format(ResourceFormat.R32Float)
            .bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        const envFmt = defaultEnvTextureFormat(this.device);
        const connEnvMap = compileData.connectedResources?.getField("envMap");
        const envInFmt = connEnvMap && isSupportedEnvTextureFormat(connEnvMap.format_, this.device) ? connEnvMap.format_ : envFmt;
        r.addInput("envMap", "Optional lat-long HDR environment texture (overrides Scene.envMap, e.g. EnvMapPass.env or ProceduralNightSky.env)")
            .texture2D(0, 0, 1, 0)
            .format(envInFmt)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        if (!usesShutterRays) {
            r.addInput("viewW", "World-space view direction (xyz float format)")
                .bindFlags(ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
            r.addInput("mvec", "Motion vector buffer (float format; RTXDI temporal resampling)")
                .bindFlags(ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
        }
        r.addInput("sampleCount", "Sample count buffer (integer format)")
            .format(ResourceFormat.R8Uint)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        if (!usesShutterRays) {
            r.addInput("wetnessMap", "Optional primary-surface SurfaceWetness.wetnessMap (pre-lighting wetness/puddle/darkening/gloss)")
                .format(ResourceFormat.RGBA32Float)
                .bindFlags(ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
            r.addInput("wetNormal", "Optional primary-surface SurfaceWetness.wetNormal (pre-lighting wet world normal + puddleRoughness)")
                .format(ResourceFormat.RGBA32Float)
                .bindFlags(ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
        }
        r.addInput("materialState", "MaterialEdit ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("lightingState", "LightEdit / SceneLighting ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("cameraState", "CameraEdit / CameraShake / DollyZoom ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("deformState", "WorldBend / Sculpt ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("sceneState", "ObjectEdit / KeyframeAnimation ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("color", "Output color (linear)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        // Guide outputs (kOutputChannels formats), resolved from per-sample
        // guide data when connected. rayCount/pathLength need PixelStats
        // (pending); they allocate but stay zero.
        const guide: [string, string, ResourceFormat][] = [
            ["albedo", "Output albedo (linear)", ResourceFormat.RGBA8Unorm],
            ["specularAlbedo", "Output specular albedo (linear)", ResourceFormat.RGBA8Unorm],
            ["indirectAlbedo", "Output indirect albedo (linear)", ResourceFormat.RGBA8Unorm],
            ["guideNormal", "Output guide normal (linear)", ResourceFormat.RGBA16Float],
            ["reflectionPosW", "Output reflection pos (world space)", ResourceFormat.RGBA32Float],
            ["rayCount", "Per-pixel ray count", ResourceFormat.R32Uint],
            ["pathLength", "Per-pixel path length", ResourceFormat.R32Uint],
        ];
        for (const [name, desc, format] of [...guide, ...kNRDOutputs.map(([n, , d, f]) => [n, d, f] as const)]) {
            r.addOutput(name, desc)
                .texture2D(w, h)
                .format(format)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
        }
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        // Mirrors native: custom primitives need an intersection shader this pass lacks.
        if (scene?.hasGeometryType(GeometryType.Custom)) Logger.warning("PathTracer: This render pass does not support custom primitives.");
        this.generatePass = null;
        this.tracePass = null;
        this.rtxdi = null;
        this.frameCount = 0;
        // Mirrors resetLighting(): light samplers were built from the previous scene.
        this.lightBVHSampler = null;
        this.powerSampler = null;
        this.envMapSampler = null;
        this.automaticEnvSource = null;
    }

    /** Mirrors PathTracer::reset (script binding): restarts the frame count. */
    reset(): void {
        this.frameCount = 0;
    }

    override compile(_ctx: RenderContext, data: CompileData): void {
        if (this.cameraShutter || this.objectMotionBlur) {
            const label = this.objectMotionBlur && !this.cameraShutter ? "objectMotionBlur" : "cameraShutter";
            const [defaultWidth, defaultHeight] = data.defaultTexDims;
            const [configuredWidth, configuredHeight] = calculateIOSize(this.outputSize, this.fixedOutputSize, data.defaultTexDims);
            const width = configuredWidth || defaultWidth;
            const height = configuredHeight || defaultHeight;
            if (width > 4096 || height > 4096) {
                throw new Error(`PathTracer: ${label} supports up to 4096 pixels per axis`);
            }
            const connected = data.connectedResources;
            if (["vbuffer", "viewW", "mvec", "wetnessMap", "wetNormal"].some((name) => connected?.getField(name))) {
                throw new Error(`PathTracer: ${label} traces its own primary rays; disconnect vbuffer, viewW, mvec, wetnessMap, and wetNormal`);
            }
            const samples = connected?.getField("sampleCount");
            if (samples && (samples.type_ !== FieldType.Texture2D
                || (samples.format_ !== ResourceFormat.Unknown && samples.format_ !== ResourceFormat.R8Uint)
                || (samples.width || defaultWidth) !== width || (samples.height || defaultHeight) !== height
                || samples.arraySize !== 1 || samples.sampleCount !== 1)) {
                throw new Error(`PathTracer: ${label} sampleCount must be a single-sampled R8Uint texture matching the output size`);
            }
        }
        const [defaultWidth, defaultHeight] = data.defaultTexDims;
        const [configuredWidth, configuredHeight] = calculateIOSize(this.outputSize, this.fixedOutputSize, data.defaultTexDims);
        const outW = configuredWidth || defaultWidth;
        const outH = configuredHeight || defaultHeight;
        const wetMapField = data.connectedResources?.getField("wetnessMap");
        const wetNormField = data.connectedResources?.getField("wetNormal");
        if (Boolean(wetMapField) !== Boolean(wetNormField)) {
            throw new Error("PathTracer: 'wetnessMap' and 'wetNormal' must be connected together (from SurfaceWetness).");
        }
        for (const [name, field] of [["wetnessMap", wetMapField], ["wetNormal", wetNormField]] as const) {
            if (!field) continue;
            if (field.type_ !== FieldType.Texture2D || field.sampleCount > 1 || field.arraySize > 1) {
                throw new Error(`PathTracer: input '${name}' must be a single-sampled non-array Texture2D.`);
            }
            if (field.format_ !== ResourceFormat.Unknown && field.format_ !== ResourceFormat.RGBA32Float && field.format_ !== ResourceFormat.RGBA16Float) {
                throw new Error(`PathTracer: input '${name}' requires RGBA32Float or RGBA16Float format.`);
            }
            if ((field.width > 0 && field.width !== outW) || (field.height > 0 && field.height !== outH)) {
                throw new Error(`PathTracer: input '${name}' dimensions (${field.width}x${field.height}) must match output (${outW}x${outH}).`);
            }
        }
        const input = data.connectedResources?.getField("lightDistribution");
        if (input && (input.type_ !== FieldType.RawBuffer || input.width !== pathLightBufferSize(this.scene?.getLightCount() ?? 0))) {
            throw new Error("PathTracer: lightDistribution must match the scene's PathLightSampler buffer layout");
        }
        const environment = data.connectedResources?.getField("environmentImportance");
        if (input && this.scene?.useEnvLight && !environment) {
            throw new Error("PathTracer: weighted environment sampling requires the environmentImportance edge");
        }
        if (environment) {
            const levels = Math.log2(environment.width) + 1;
            if (environment.type_ !== FieldType.Texture2D || environment.format_ !== ResourceFormat.R32Float ||
                environment.width !== environment.height || !Number.isInteger(levels) ||
                environment.sampleCount !== 1 || environment.arraySize !== 1 || environment.mipCount !== levels) {
                throw new Error("PathTracer: environmentImportance expects a square R32Float mip hierarchy");
            }
        }
        validateEnvTextureField("PathTracer", "envMap", data.connectedResources?.getField("envMap"), FieldType.Texture2D, this.device);
    }

    /** Mirrors PathTracer::getProperties (StaticParams + sampler options). */
    override getProperties(): Properties {
        // Native's key order (PathTracer::getProperties).
        return new Properties({
            samplesPerPixel: this.samplesPerPixel,
            ...(this.cameraShutter ? { cameraShutter: true } : {}),
            ...(this.objectMotionBlur ? { objectMotionBlur: true } : {}),
            ...(this.objectMotionBlur || this.shutterTime !== kDefaultShutterTime ? { shutterTime: this.shutterTime } : {}),
            ...(this.objectMotionBlur || this.shutterPosition !== kDefaultShutterPosition ? { shutterPosition: this.shutterPosition } : {}),
            ...(this.objectMotionBlur || this.motionSteps !== kDefaultMotionSteps ? { motionSteps: this.motionSteps } : {}),
            maxSurfaceBounces: this.maxSurfaceBounces,
            maxDiffuseBounces: this.maxDiffuseBounces,
            maxSpecularBounces: this.maxSpecularBounces,
            maxTransmissionBounces: this.maxTransmissionBounces,
            maxTransparentBounces: this.maxTransparentBounces,
            sampleGenerator: this.sampleGeneratorType,
            ...(this.params.useFixedSeed ? { fixedSeed: this.params.fixedSeed } : {}),
            ...(this.rngMode !== "ScreenSpace" ? { rngMode: this.rngMode } : {}),
            ...(this.worldRngQuantizeScale !== 1.0 ? { worldRngQuantizeScale: this.worldRngQuantizeScale } : {}),
            ...(this.worldRngOrigin !== null ? { worldRngOrigin: [...this.worldRngOrigin] } : {}),
            useBSDFSampling: this.useBSDFSampling,
            useRussianRoulette: this.useRussianRoulette,
            rrStartBounce: this.rrStartBounce,
            rrMaxSurvival: this.rrMaxSurvival,
            rouletteMode: kRouletteModes[this.rouletteMode]!,
            sampleClampDirect: this.sampleClampDirect,
            sampleClampIndirect: this.sampleClampIndirect,
            ...(this.shadowTerminatorGeometryOffset !== 0.1 ? { shadowTerminatorGeometryOffset: this.shadowTerminatorGeometryOffset } : {}),
            useNEE: this.useNEE,
            useMIS: this.useMIS,
            misHeuristic: kMISHeuristics[this.misHeuristic]!,
            misPowerExponent: this.misPowerExponent,
            emissiveSampler: this.emissiveSampler,
            // Native exports these only with LightBVH selected; explicit options set under another sampler are kept too.
            ...(this.emissiveSampler === "LightBVH" || JSON.stringify(this.lightBVHOptions) !== JSON.stringify(kDefaultLightBVHSamplerOptions) ? { lightBVHOptions: serializeLightBVHOptions(this.lightBVHOptions) as Record<string, never> } : {}),
            useRTXDI: this.useRTXDI,
            RTXDIOptions: serializeRTXDIOptions(this.rtxdiOptions) as Record<string, never>,
            useAlphaTest: this.useAlphaTest,
            adjustShadingNormals: this.adjustShadingNormals,
            maxNestedMaterials: this.maxNestedMaterials,
            useLightsInDielectricVolumes: this.useLightsInDielectricVolumes,
            disableCaustics: this.disableCaustics,
            specularRoughnessThreshold: this.params.specularRoughnessThreshold,
            primaryLodMode: kTexLODModes[this.primaryLodMode]!,
            lodBias: this.params.lodBias,
            useNRDDemodulation: this.useNRDDemodulation,
            useSER: this.useSER,
            outputSize: IOSize[this.outputSize]!,
            ...(this.outputSize === IOSize.Fixed ? { fixedOutputSize: this.fixedOutputSize } : {}),
            colorFormat: "RGBA32F",
            ...useGridVolumesProperties(this.mUseGridVolumes),
            ...pathHeightFogProperties(this.mHeightFog),
        });
    }

    /** Python/JS `useGridVolumes`: trace the scene's first grid volume (a static param: the kernels rebuild). */
    get useGridVolumes(): boolean {
        return this.mUseGridVolumes;
    }
    set useGridVolumes(value: boolean) {
        if (typeof value !== "boolean") throw new Error(`PathTracer: useGridVolumes must be true or false, got ${JSON.stringify(value)}`);
        if (value === this.mUseGridVolumes) return;
        this.mUseGridVolumes = value;
        this.recreatePrograms();
    }

    /** Whether the kernels trace the scene's grid volume (see GridVolumeTracing). */
    private get gridVolumeTracing(): GridVolumeTracing {
        return this.scene ? gridVolumeTracing(this.scene, this.mUseGridVolumes, this.useRTXDI) : GridVolumeTracing.NoVolume;
    }

    /** Python `useFixedSeed` / `fixedSeed` (PathTracer's pybind11 properties on mParams). */
    get useFixedSeed(): boolean {
        return this.params.useFixedSeed;
    }
    set useFixedSeed(v: boolean) {
        this.params.useFixedSeed = !!v;
    }
    get fixedSeed(): number {
        return this.params.fixedSeed;
    }
    set fixedSeed(v: number) {
        this.params.fixedSeed = v >>> 0;
    }

    /** Static params are shader defines: drop the kernels so execute() rebuilds them (native mRecompile). */
    private recreatePrograms(): void {
        this.generatePass = null;
        this.tracePass = null;
        this.resolvePass = null;
    }

    /** Mirrors PathTracer::renderUI (rendering options; stats live in getPixelStats()). */
    override renderUI(ui: UIWidgets): void {
        const rebuild = <T>(set: (v: T) => void) => (v: T) => {
            set(v);
            this.recreatePrograms();
        };
        if (this.fixedSampleCount) ui.slider("Samples/pixel", this.samplesPerPixel, 1, 16, 1, rebuild((v) => (this.samplesPerPixel = Math.round(v))));
        else ui.text("Samples/pixel: Variable");
        ui.slider("Max total bounces", this.maxSurfaceBounces, 0, kMaxBounces, 1, rebuild((v) => (this.maxSurfaceBounces = Math.round(v))));
        ui.slider("Max diffuse bounces", this.maxDiffuseBounces, 0, kMaxBounces, 1, rebuild((v) => (this.maxDiffuseBounces = Math.round(v))));
        ui.slider("Max specular bounces", this.maxSpecularBounces, 0, kMaxBounces, 1, rebuild((v) => (this.maxSpecularBounces = Math.round(v))));
        ui.slider("Max transmission bounces", this.maxTransmissionBounces, 0, kMaxBounces, 1, rebuild((v) => (this.maxTransmissionBounces = Math.round(v))));
        ui.slider("Max transparent bounces", this.maxTransparentBounces, 0, kMaxBounces, 1, rebuild((v) => (this.maxTransparentBounces = Math.round(v))));
        const generators = ["Tiny uniform (32-bit)", "Uniform (128-bit)", "Scrambled Sobol"];
        ui.dropdown("Sample generator", generators, generators[this.sampleGeneratorType]!, rebuild((v: string) => {
            this.sampleGeneratorType = generators.indexOf(v);
            this.sampleGenerator = SampleGenerator.create(this.device, this.sampleGeneratorType);
        }));
        ui.checkbox("BSDF importance sampling", this.useBSDFSampling, rebuild((v) => (this.useBSDFSampling = v)));
        ui.checkbox("Russian roulette", this.useRussianRoulette, rebuild((v) => (this.useRussianRoulette = v)));
        ui.checkbox("Next-event estimation (NEE)", this.useNEE, rebuild((v) => (this.useNEE = v)));
        if (this.useNEE) {
            ui.checkbox("Multiple importance sampling (MIS)", this.useMIS, rebuild((v) => (this.useMIS = v)));
            if (this.useMIS) {
                ui.dropdown("MIS heuristic", kMISHeuristics, kMISHeuristics[this.misHeuristic] ?? "Balance", rebuild((v: string) => (this.misHeuristic = kMISHeuristics.indexOf(v as (typeof kMISHeuristics)[number]))));
                if (this.misHeuristic === 2) ui.slider("MIS power exponent", this.misPowerExponent, 0.01, 10, 0.01, rebuild((v) => (this.misPowerExponent = v)));
            }
            if (this.scene?.useEmissiveLights) {
                ui.group("Emissive sampler").dropdown("Emissive sampler", Object.keys(kEmissiveSamplerTypes), this.emissiveSampler, rebuild((v: string) => {
                    this.emissiveSampler = v;
                    this.lightBVHSampler = null;
                    this.powerSampler = null;
                }));
            }
        }
        if (!this.cameraShutter) ui.group("RTXDI").checkbox("Enabled", this.useRTXDI, rebuild((v) => {
            this.useRTXDI = v;
            if (!v) this.rtxdi = null;
        }));
        const material = ui.group("Material controls");
        material.checkbox("Alpha test", this.useAlphaTest, rebuild((v) => (this.useAlphaTest = v)));
        material.checkbox("Adjust shading normals on secondary hits", this.adjustShadingNormals, rebuild((v) => (this.adjustShadingNormals = v)));
        material.slider("Max nested materials", this.maxNestedMaterials, 2, 4, 1, rebuild((v) => (this.maxNestedMaterials = Math.round(v))));
        material.checkbox("Use lights in dielectric volumes", this.useLightsInDielectricVolumes, rebuild((v) => (this.useLightsInDielectricVolumes = v)));
        material.checkbox("Disable caustics", this.disableCaustics, rebuild((v) => (this.disableCaustics = v)));
        material.slider("Specular roughness threshold", this.params.specularRoughnessThreshold, 0, 1, 0.001, (v) => (this.params.specularRoughnessThreshold = v));
        if (!this.cameraShutter) material.dropdown("Primary LOD Mode", ["Mip0", "RayDiffs"], this.primaryLodMode === 2 ? "RayDiffs" : "Mip0", rebuild((v: string) => (this.primaryLodMode = v === "RayDiffs" ? 2 : 0)));
        material.slider("TexLOD bias", this.params.lodBias, -16, 16, 0.01, (v) => (this.params.lodBias = v));
        if (!this.cameraShutter) ui.group("Denoiser options").checkbox("Use NRD demodulation", this.useNRDDemodulation, rebuild((v) => (this.useNRDDemodulation = v)));
        ui.group("Scheduling options").checkbox("Use SER", this.useSER, (v) => (this.useSER = v));
        const output = ui.group("Output options");
        output.dropdown("Output size", ["Default", "Fixed", "Full", "Half", "Quarter", "Double"], IOSize[this.outputSize]!, (v) => {
            this.outputSize = IOSize[v as keyof typeof IOSize];
            this.requestRecompile();
        });
        if (this.outputSize === IOSize.Fixed) {
            output.slider("Size in pixels (width)", this.fixedOutputSize[0], 32, 16384, 1, (v) => ((this.fixedOutputSize = [Math.round(v), this.fixedOutputSize[1]]), this.requestRecompile()));
            output.slider("Size in pixels (height)", this.fixedOutputSize[1], 32, 16384, 1, (v) => ((this.fixedOutputSize = [this.fixedOutputSize[0], Math.round(v)]), this.requestRecompile()));
        }
        const debugging = ui.group("Debugging");
        debugging.checkbox("Use fixed seed", this.params.useFixedSeed, (v) => (this.params.useFixedSeed = v));
        // Native's unbounded uint field is a 0..1000 integer slider here (UIWidgets has no var()).
        if (this.params.useFixedSeed) debugging.slider("Seed", this.params.fixedSeed, 0, 1000, 1, (v) => (this.params.fixedSeed = Math.round(v) >>> 0));
        this.pixelDebug.renderUI(debugging, () => this.recreatePrograms());
    }

    /** Mirrors PathTracer::onMouseEvent (pixel debug selection). */
    onMouseEvent(ev: { type: "buttonDown" | "buttonUp" | "move"; button?: "left" | "right" | "middle"; pos: [number, number] }): boolean {
        return this.pixelDebug.onMouseEvent(ev);
    }

    /** Mirrors PathTracer::StaticParams::getDefines. */
    private getStaticDefines() {
        const scene = this.scene!;
        return scene.getSceneDefines().addAll({
            SAMPLES_PER_PIXEL: this.fixedSampleCount ? this.samplesPerPixel : 0,
            MAX_SURFACE_BOUNCES: this.maxSurfaceBounces,
            MAX_DIFFUSE_BOUNCES: this.maxDiffuseBounces,
            MAX_SPECULAR_BOUNCES: this.maxSpecularBounces,
            MAX_TRANSMISSON_BOUNCES: this.maxTransmissionBounces,
            MAX_TRANSPARENT_BOUNCES: this.maxTransparentBounces,
            ADJUST_SHADING_NORMALS: this.adjustShadingNormals ? 1 : 0,
            USE_BSDF_SAMPLING: this.useBSDFSampling ? 1 : 0,
            USE_NEE: this.useNEE ? 1 : 0,
            PATH_SHADOW_TERMINATOR_GEOMETRY_OFFSET: this.shadowTerminatorGeometryOffset,
            USE_MIS: this.useMIS ? 1 : 0,
            USE_RUSSIAN_ROULETTE: this.useRussianRoulette ? 1 : 0,
            ROULETTE_MODE: this.rouletteMode,
            ...(this.rngMode === "WorldSpace" ? { RNG_MODE_WORLD_SPACE: 1 } : {}),
            USE_PATH_LIGHT_DISTRIBUTION: this.hasLightDistribution ? 1 : 0,
            ...(this.usesShutterRays() ? { PT_CAMERA_SHUTTER: 1 } : {}),
            USE_RTXDI: this.rtxdi ? 1 : 0,
            USE_ALPHA_TEST: this.useAlphaTest ? 1 : 0,
            USE_LIGHTS_IN_DIELECTRIC_VOLUMES: this.useLightsInDielectricVolumes ? 1 : 0,
            DISABLE_CAUSTICS: this.disableCaustics ? 1 : 0,
            PRIMARY_LOD_MODE: this.primaryLodMode,
            USE_NRD_DEMODULATION: this.useNRDDemodulation ? 1 : 0,
            USE_SER: 0,
            COLOR_FORMAT: 0, // ColorFormat::RGBA32F
            MIS_HEURISTIC: this.misHeuristic,
            MIS_POWER_EXPONENT: Number.isInteger(this.misPowerExponent) ? this.misPowerExponent.toFixed(1) : String(this.misPowerExponent),
            // Mirrors native: the sampler-type define comes from the emissive
            // sampler's own getDefines(); without emissive lights there is no
            // sampler and the shader falls back to the NULL sampler.
            ...(scene.useEmissiveLights
                ? this.lightBVHSampler
                    ? Object.fromEntries(this.lightBVHSampler.getDefines().entries())
                    : { _EMISSIVE_LIGHT_SAMPLER_TYPE: kEmissiveSamplerTypes[this.emissiveSampler]! }
                : {}),
            INTERIOR_LIST_SLOT_COUNT: this.maxNestedMaterials,
            GBUFFER_ADJUST_SHADING_NORMALS: this.gbufferAdjustShadingNormals ? 1 : 0,
            USE_ENV_LIGHT: (scene.useEnvLight || this.hasEnvMapOverride) ? 1 : 0,
            USE_ANALYTIC_LIGHTS: scene.useAnalyticLights ? 1 : 0,
            USE_EMISSIVE_LIGHTS: scene.useEmissiveLights ? 1 : 0,
            USE_CURVES: scene.hasCurves ? 1 : 0,
            USE_SDF_GRIDS: scene.hasGeometryType(GeometryType.SDFGrid) ? 1 : 0,
            USE_HAIR_MATERIAL: scene.getMaterialCountByType(MaterialType.Hair) > 0 ? 1 : 0,
            USE_VIEW_DIR: this.useViewDir ? 1 : 0,
            ...(this.useSurfaceWetness ? { USE_SURFACE_WETNESS: 1 } : {}),
            OUTPUT_GUIDE_DATA: this.outputGuideData ? 1 : 0,
            OUTPUT_NRD_DATA: this.outputNRDData ? 1 : 0,
            OUTPUT_NRD_ADDITIONAL_DATA: this.outputNRDAdditionalData ? 1 : 0,
            ...(this.statsEnabled ? { _PIXEL_STATS_ENABLED: 1 } : {}),
            ...(this.pixelDebug.enabled ? PixelDebug.getDefines() : {}),
            ...gridVolumeDefines(this.gridVolumeTracing),
            ...heightFogDefines(this.mHeightFog),
        })
            .addAll(this.sampleGenerator.getDefines())
            .addAll(this.rtxdi ? this.rtxdi.getDefines() : {});
    }

    /** Mirrors PathTracer::bindShaderData for the members live at spp == 1. */
    private bindPathTracerData(var_: ShaderVar, vbuffer: unknown, outputColor: unknown, frameDim: [number, number]): void {
        const tiles: [number, number] = [Math.ceil(frameDim[0] / kScreenTileDim), Math.ceil(frameDim[1] / kScreenTileDim)];
        const p = var_["params"] as ShaderVar;
        p["useFixedSeed"] = this.params.useFixedSeed ? 1 : 0;
        p["fixedSeed"] = this.params.fixedSeed;
        p["lodBias"] = this.params.lodBias;
        p["specularRoughnessThreshold"] = this.params.specularRoughnessThreshold;
        p["frameDim"] = frameDim;
        p["screenTiles"] = tiles;
        p["frameCount"] = this.frameCount;
        p["seed"] = this.params.useFixedSeed ? this.params.fixedSeed : this.frameCount;
        if (!this.usesShutterRays()) var_["vbuffer"] = vbuffer;
        var_["outputColor"] = outputColor;

        if (!this.dummyTexFloat) {
            const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            const tex = (format: ResourceFormat) =>
                new Texture(this.device, { type: ResourceType.Texture2D, width: 1, height: 1, arraySize: 1, mipLevels: 1, format, bindFlags: storage, name: "PathTracer::dummy" });
            this.dummyTexFloat = tex(ResourceFormat.RGBA32Float);
            this.dummyTexUint = tex(ResourceFormat.R32Uint);

            const buf = () => new Buffer(this.device, { size: 64, structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "PathTracer::dummyBuf" });
            this.dummyBufferA = buf();
            this.dummyBufferB = buf();
            this.dummySampler = new Sampler(this.device, {});
        }
        if (!this.usesShutterRays()) var_["viewDir"] = this.viewDirInput ?? this.dummyTexFloat;
        var_["sampleCount"] = this.sampleCountInput ?? this.dummyTexUint;
        var_["sampleOffset"] = this.sampleOffset ?? this.dummyTexUint;
        var_["sampleColor"] = this.sampleColor ?? this.dummyBufferA;
        var_["sampleGuideData"] = this.outputGuideData ? this.sampleGuideData! : this.dummyBufferB;
    }

    /**
     * Binds the NRDBuffers views (region, width, pixel count per output) and the two shared buffers.
     * `member` is the NRDBuffers field of `var_`, or null for the resolve pass's flat members.
     */
    private bindNRD(root: ShaderVar, var_: ShaderVar, member: string | null, frameDim: [number, number]): void {
        this.trySet(root, "gNRDSampleData", this.nrdSampleData ?? this.dummyBufferA!);
        this.trySet(root, "gNRDPixelData", this.nrdPixelData ?? this.dummyBufferB!);
        let target: ShaderVar;
        try {
            target = member ? (var_[member] as ShaderVar) : var_;
        } catch {
            return; // NRD members stripped in this variant
        }
        for (const [name, field] of kNRDOutputs) {
            const view = { region: this.nrdRegions.get(name) ?? kNoRegion, width: frameDim[0], pixelCount: frameDim[0] * frameDim[1] };
            try {
                const v = target[field] as ShaderVar;
                v["region"] = view.region;
                v["width"] = view.width;
                v["pixelCount"] = view.pixelCount;
            } catch {
                /* not a member of this kernel (tracer vs resolve outputs) or stripped */
            }
        }
    }

    /** Copies the connected NRD outputs out of the pixel buffer, 8 storage textures per dispatch. */
    private copyNRDOutputs(ctx: RenderContext, renderData: RenderData, frameDim: [number, number]): void {
        const outputs = kNRDOutputs.filter(([name]) => renderData.getTexture(name) !== undefined);
        const kFormat: Partial<Record<ResourceFormat, [string, string]>> = {
            [ResourceFormat.RGBA32Float]: ["rgba32f", "float4"],
            [ResourceFormat.RGBA16Float]: ["rgba16f", "float4"],
            [ResourceFormat.R32Float]: ["r32f", "float"],
        };
        for (let first = 0; first < outputs.length; first += 8) {
            const chunk = outputs.slice(first, first + 8);
            const key = chunk.map(([, , , f]) => f).join(",");
            let pass = this.nrdCopyPasses.get(key);
            if (!pass) {
                const decls = chunk.map(([, , , f], i) => `[format("${kFormat[f]![0]}")] RWTexture2D<${kFormat[f]![1]}> gOut${i};`).join("\n");
                const writes = chunk
                    .map(([, , , f], i) => `    if (${i} < gCount) { float4 v = gNRDPixelData[gRegion[${i >> 2}][${i & 3}] * pixels + p.y * gFrameDim.x + p.x]; gOut${i}[p] = ${kFormat[f]![1] === "float" ? "v.x" : "v"}; }`)
                    .join("\n");
                const source = `StructuredBuffer<float4> gNRDPixelData;\n${decls}\ncbuffer CB { uint2 gFrameDim; uint gCount; uint4 gRegion[2]; };\n[numthreads(16, 16, 1)]\nvoid main(uint3 id: SV_DispatchThreadID)\n{\n    const uint2 p = id.xy;\n    if (any(p >= gFrameDim)) return;\n    const uint pixels = gFrameDim.x * gFrameDim.y;\n${writes}\n}\n`;
                pass = ComputePass.create(this.device, { modules: [{ sources: [{ string: source, path: "WebFalcor/NRDOutputCopy.cs.slang" }] }], csEntry: "main" });
                this.nrdCopyPasses.set(key, pass);
            }
            const root = pass.getRootVar();
            root["gNRDPixelData"] = this.nrdPixelData!;
            const cb = root["CB"] as ShaderVar;
            cb["gFrameDim"] = frameDim;
            cb["gCount"] = chunk.length;
            const regions = chunk.map(([name]) => this.nrdRegions.get(name)!);
            while (regions.length < 8) regions.push(0);
            cb["gRegion"] = [regions.slice(0, 4), regions.slice(4, 8)];
            chunk.forEach(([name], i) => (root[`gOut${i}`] = renderData.getTexture(name)!));
            pass.execute(ctx, frameDim[0], frameDim[1]);
        }
    }

    /** Binds the pixel-stats globals (module scope, present when enabled). */
    private bindStats(root: ShaderVar, frameDim: [number, number]): void {
        if (!this.statsEnabled) return;
        try {
            (root["PixelStatsCB"] as ShaderVar)["gPixelStatsDim"] = frameDim;
        } catch {
            /* stats DCE'd in this kernel */
        }
        this.trySet(root, "gStatsBuffer", this.statsBuffer!);
    }

    /** Sets a member only if it survived DCE in this kernel variant. */
    private trySet(var_: ShaderVar, name: string, value: unknown): void {
        try {
            (var_ as Record<string, unknown>)[name] = value;
        } catch {
            /* binding absent in this variant */
        }
    }

    /** Mirrors PixelStats::getStats (valid once stats-collecting frames resolve). */
    getPixelStats(): import("@web-falcor/falcor").PixelStatsAggregate {
        return (this.pixelStats ?? new PixelStats(this.device)).getStats();
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        if (!this.scene) return;
        const usesShutterRays = this.usesShutterRays();
        if (usesShutterRays && kNRDOutputs.some(([name]) => renderData.getTexture(name))) {
            throw new Error("PathTracer: cameraShutter/objectMotionBlur does not support NRD outputs");
        }
        // A409: prepare or clear object motion-blur BVH before compiling programs so SCENE_HAS_MOTION_BLUR matches.
        const clock = readFrameClockState(renderData, "clock", "PathTracer");
        if (this.objectMotionBlur) {
            const w = resolveMotionBlurShutterWindow(clock, this.shutterTime, this.shutterPosition);
            this.scene.prepareMotionBlur(
                w.openTime,
                w.closeTime,
                this.motionSteps,
                w.frameTimeNormalized,
                w.frameTime,
                w.frameDuration,
                w.sampleSourceTime,
            );
        } else if (this.scene.isMotionBlurActive()) {
            this.scene.clearMotionBlur();
        }
        const color = renderData.getTexture("color")!;
        const vbuffer = renderData.getTexture("vbuffer");
        const lightDistribution = renderData.getBuffer("lightDistribution");
        const envImportance = renderData.getTexture("environmentImportance");
        const envMapOverride = renderData.getTexture("envMap");
        validateEnvTextureResource("PathTracer", "envMap", envMapOverride, ResourceType.Texture2D, this.device);
        const hasEnvMapOverride = envMapOverride !== undefined;
        if (this.hasEnvMapOverride !== hasEnvMapOverride) {
            this.hasEnvMapOverride = hasEnvMapOverride;
            this.recreatePrograms();
        }
        const useEnvLight = this.scene.useEnvLight || hasEnvMapOverride;
        if (lightDistribution && useEnvLight && !envImportance && !hasEnvMapOverride) {
            throw new Error("PathTracer: weighted environment sampling requires the environmentImportance edge");
        }
        if (envMapOverride) {
            this.envOverrideSampler ??= new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Wrap,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
            if (!envImportance) {
                this.envOverrideSetup ??= createEnvImportanceSetup(this.device);
                if (!this.envOverrideImportanceMap) {
                    const dim = 512;
                    this.envOverrideImportanceMap = new Texture(this.device, {
                        type: ResourceType.Texture2D,
                        width: dim,
                        height: dim,
                        arraySize: 1,
                        mipLevels: Math.log2(dim) + 1,
                        format: ResourceFormat.R32Float,
                        bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget | ResourceBindFlags.UnorderedAccess,
                        name: "PathTracer::envOverrideImportanceMap",
                    });
                }
                buildEnvImportanceMapFromTexture(
                    this.envOverrideSetup,
                    ctx,
                    envMapOverride,
                    this.envOverrideSampler,
                    this.envOverrideImportanceMap,
                );
            }
        }
        const bindEnvOverride = (root: ShaderVar) => {
            if (!envMapOverride) return;
            const envVar = root["gScene"]["envMap"] as ShaderVar;
            const data = envVar["data"] as ShaderVar;
            data["transform"] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
            data["invTransform"] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
            data["tint"] = [1, 1, 1];
            data["intensity"] = 1;
            envVar["envMap"] = envMapOverride;
            envVar["envSampler"] = this.envOverrideSampler!;
        };
        const lightMode = lightDistribution ? readPathLightDistribution(renderData, lightDistribution, this.scene) : undefined;
        if (this.lightDistributionMode !== lightMode) {
            this.lightDistributionMode = lightMode;
            this.reset();
            renderData.addRefreshFlags(RenderPassRefreshFlags.RenderOptionsChanged);
        }
        if (this.hasLightDistribution !== Boolean(lightDistribution)) {
            this.hasLightDistribution = Boolean(lightDistribution);
            this.recreatePrograms();
        }
        const frameDim: [number, number] = [color.width, color.height];
        const tiles = [Math.ceil(frameDim[0] / kScreenTileDim), Math.ceil(frameDim[1] / kScreenTileDim)];

        // Mirrors PathTracer::beginFrame: guide data is produced when any of
        // the guide outputs is connected (drives OUTPUT_GUIDE_DATA).
        const kGuideOutputs = ["albedo", "specularAlbedo", "indirectAlbedo", "guideNormal", "reflectionPosW"] as const;
        const outputGuideData = kGuideOutputs.some((name) => renderData.getTexture(name) !== undefined);
        // Mirrors PathTracer::beginFrame: the sample count is variable when the
        // sampleCount input is connected (SAMPLES_PER_PIXEL define becomes 0).
        this.sampleCountInput = renderData.getTexture("sampleCount") ?? null;
        const fixedSampleCount = this.sampleCountInput === null;
        // Per-sample buffers, padded to whole screen tiles; variable mode
        // budgets kMaxSamplesPerPixel = 16 samples per pixel (native assert:
        // tile 16x16 x 16 spp fits 16-bit sample offsets).
        const sppBudget = fixedSampleCount ? this.samplesPerPixel : kMaxSamplesPerPixel;
        const sampleCount = tiles[0]! * tiles[1]! * kScreenTileDim * kScreenTileDim * sppBudget;
        const needsSampleColor = !fixedSampleCount || this.samplesPerPixel > 1;
        const sampleColorSize = sampleCount * kSampleColorBytes;
        const sampleGuideSize = sampleCount * kSampleGuideBytes;
        if (needsSampleColor || outputGuideData) {
            const limits = this.device.gpuDevice.limits;
            const maxSampleBufferSize = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
            const allocations = [
                [needsSampleColor, "RGBA32F sample storage", sampleColorSize],
                [outputGuideData, "sample guide storage", sampleGuideSize],
            ] as const;
            for (const [needed, name, size] of allocations) {
                if (needed && size > maxSampleBufferSize) {
                    throw new Error(
                        `PathTracer: ${name} requires ${size} bytes for ${frameDim.join("×")} at ${sppBudget} spp. Device limit is ${maxSampleBufferSize} bytes. Lower the output size or fixed sample count.`,
                    );
                }
            }
        }
        this.pixelDebug.beginFrame(ctx, frameDim);
        // Mirrors native: pixel stats collect when rayCount/pathLength connect.
        const statsEnabled = renderData.getTexture("rayCount") !== undefined || renderData.getTexture("pathLength") !== undefined;
        // Mirrors native USE_VIEW_DIR: DoF needs the per-pixel thin-lens dirs from the viewW input.
        this.viewDirInput = renderData.getTexture("viewW") ?? null;
        const useViewDir = this.scene.camera.getApertureRadius() > 0 && this.viewDirInput !== null;
        const wetnessMap = renderData.getTexture("wetnessMap") ?? null;
        const wetNormal = renderData.getTexture("wetNormal") ?? null;
        if (usesShutterRays && (wetnessMap || wetNormal)) {
            throw new Error("PathTracer: cameraShutter/objectMotionBlur traces its own primary rays and cannot be combined with SurfaceWetness inputs.");
        }
        if (Boolean(wetnessMap) !== Boolean(wetNormal)) {
            throw new Error("PathTracer: 'wetnessMap' and 'wetNormal' must be connected together (from SurfaceWetness).");
        }
        if (wetnessMap && wetNormal) {
            for (const [name, tex] of [["wetnessMap", wetnessMap], ["wetNormal", wetNormal]] as const) {
                if (tex.type !== ResourceType.Texture2D || tex.sampleCount > 1 || tex.arraySize > 1 || (tex.format !== ResourceFormat.RGBA32Float && tex.format !== ResourceFormat.RGBA16Float)) {
                    throw new Error(`PathTracer: input '${name}' requires a single-sampled non-array Texture2D with RGBA32Float or RGBA16Float format.`);
                }
                if (tex.width !== frameDim[0] || tex.height !== frameDim[1]) {
                    throw new Error(`PathTracer: input '${name}' dimensions (${tex.width}x${tex.height}) must match output (${frameDim[0]}x${frameDim[1]}).`);
                }
            }
            validateSurfaceWetnessProvenance("PathTracer", renderData, wetnessMap, wetNormal, vbuffer!);
        }
        this.wetnessMapInput = wetnessMap;
        this.wetNormalInput = wetNormal;
        const useSurfaceWetness = wetnessMap !== null && wetNormal !== null;
        // Mirrors beginFrame's mOutputNRDData / mOutputNRDAdditionalData.
        const outputNRDData = kNRDDataOutputs.some((name) => renderData.getTexture(name) !== undefined);
        const outputNRDAdditionalData = kNRDOutputs.some(([name, , , , additional]) => additional && renderData.getTexture(name) !== undefined);
        // Mirrors PathTracer::beginFrame: the VBuffer producer's adjustShadingNormals (default false).
        const gbufferAdjustShadingNormals = usesShutterRays ? this.adjustShadingNormals
            : renderData.dictionary.get(kRenderPassGBufferAdjustShadingNormals) === true;
        this.nrdRegions = new Map(kNRDOutputs.filter(([name]) => renderData.getTexture(name) !== undefined).map(([name], i, arr) => [name, arr.findIndex(([n]) => n === name)]));
        // The resolve reads the primary-hit diffuse reflectance, so it always gets a region with NRD data.
        if (outputNRDData && !this.nrdRegions.has("nrdDiffuseReflectance")) this.nrdRegions.set("nrdDiffuseReflectance", this.nrdRegions.size);
        if (
            outputGuideData !== this.outputGuideData ||
            outputNRDData !== this.outputNRDData ||
            outputNRDAdditionalData !== this.outputNRDAdditionalData ||
            fixedSampleCount !== this.fixedSampleCount ||
            statsEnabled !== this.statsEnabled ||
            useViewDir !== this.useViewDir ||
            useSurfaceWetness !== this.useSurfaceWetness ||
            gbufferAdjustShadingNormals !== this.gbufferAdjustShadingNormals
        ) {
            this.gbufferAdjustShadingNormals = gbufferAdjustShadingNormals;
            this.outputGuideData = outputGuideData;
            this.outputNRDData = outputNRDData;
            this.outputNRDAdditionalData = outputNRDAdditionalData;
            this.fixedSampleCount = fixedSampleCount;
            this.statsEnabled = statsEnabled;
            this.useViewDir = useViewDir;
            this.useSurfaceWetness = useSurfaceWetness;
            this.recreatePrograms();
        }

        // Mirrors LightBVHSampler::update on LightCollection MatrixChanged: refit the
        // tree in place (allowRefitting), rebuilding only if the triangle set changed.
        if (this.lightBVHSampler && this.scene.emissiveVersion !== this.lightBVHVersion) {
            const tris = this.scene.getEmissiveTriangles();
            if (!(this.lightBVHOptions.buildOptions.allowRefitting && this.lightBVHSampler.refit(tris))) {
                this.lightBVHSampler = new LightBVHSampler(this.device, tris, this.lightBVHOptions);
                this.recreatePrograms(); // defines may change with the tree size
            }
            this.lightBVHVersion = this.scene.emissiveVersion;
            this.rtxdi?.notifyLightsChanged();
        } else if (this.rtxdi && this.scene.emissiveVersion !== this.lightBVHVersion) {
            this.lightBVHVersion = this.scene.emissiveVersion;
            this.rtxdi.notifyLightsChanged();
        }

        // Fail closed before RTXDI allocation or pipeline creation (R6 / A355).
        reportGridVolumeLimits(this.scene, this.gridVolumeTracing);

        // Mirrors prepareRTXDI: create before the programs so USE_RTXDI + the
        // RTXDI defines land in the kernels.
        if (this.useRTXDI && !this.rtxdi) {
            this.rtxdi = new RTXDI(this.device, this.scene, this.rtxdiOptions);
            this.recreatePrograms();
            if (!this.fixedSampleCount || this.samplesPerPixel !== 1) {
                console.warn("Using RTXDI with samples/pixel != 1 will only generate one RTXDI sample reused for all pixel samples.");
            }
        }

        const sceneDefinesKey = this.scene.getSceneDefines().key();
        if (this.tracePass && sceneDefinesKey !== this.sceneDefinesKey) {
            this.tracePass = null;
        }
        if (!this.tracePass) {
            this.sceneDefinesKey = sceneDefinesKey;
            if (this.emissiveSampler === "LightBVH" && this.scene.useEmissiveLights && !this.lightBVHSampler) {
                this.lightBVHSampler = new LightBVHSampler(this.device, this.scene.getEmissiveTriangles(), this.lightBVHOptions);
                this.lightBVHVersion = this.scene.emissiveVersion;
            }
            const defines = this.getStaticDefines();
            if (!usesShutterRays || !this.fixedSampleCount) {
                this.generatePass = ComputePass.create(this.device, { path: kGeneratePathsFile, defines });
            }
            this.tracePass = ComputePass.create(this.device, { path: kTracePassFile, defines });
            this.traceDeltaReflectionPass = this.outputNRDAdditionalData ? ComputePass.create(this.device, { path: kTracePassFile, defines: defines.clone().add("DELTA_REFLECTION_PASS", "") }) : null;
            this.traceDeltaTransmissionPass = this.outputNRDAdditionalData ? ComputePass.create(this.device, { path: kTracePassFile, defines: defines.clone().add("DELTA_TRANSMISSION_PASS", "") }) : null;
            this.resolvePass =
                this.outputGuideData || this.outputNRDData || !this.fixedSampleCount || this.samplesPerPixel > 1
                    ? ComputePass.create(this.device, { path: kResolvePassFile, defines })
                    : null;
        }

        if (this.outputGuideData) {
            if (!this.sampleGuideData || this.sampleGuideData.size < sampleGuideSize) {
                this.sampleGuideData = new Buffer(this.device, {
                    size: sampleGuideSize,
                    structSize: kSampleGuideBytes,
                    bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                    memoryType: MemoryType.DeviceLocal,
                    name: "PathTracer::sampleGuideData",
                });
            }
        }
        if (this.outputNRDData || this.outputNRDAdditionalData) {
            const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            if (!this.nrdSampleData || this.nrdSampleData.size < sampleCount * kNRDSampleDataSize) {
                this.nrdSampleData = new Buffer(this.device, { size: sampleCount * kNRDSampleDataSize, structSize: kNRDSampleDataSize, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "PathTracer::nrdSampleData" });
            }
            const pixelBytes = Math.max(1, this.nrdRegions.size) * frameDim[0] * frameDim[1] * 16;
            if (!this.nrdPixelData || this.nrdPixelData.size < pixelBytes) {
                this.nrdPixelData = new Buffer(this.device, { size: pixelBytes, structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "PathTracer::nrdPixelData" });
            }
        }
        if (this.statsEnabled) {
            // One packed buffer, 5 per-pixel counter regions (storage-buffer
            // count per stage is limited; see the PixelStats override).
            const statsSize = frameDim[0] * frameDim[1] * 5 * 4;
            if (!this.statsBuffer || this.statsBuffer.size < statsSize) {
                this.statsBuffer = new Buffer(this.device, {
                    size: statsSize,
                    structSize: 4,
                    bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                    memoryType: MemoryType.DeviceLocal,
                    name: "PathTracer::stats",
                });
            }
            // Mirrors PixelStats::beginFrame: stats are per-frame.
            ctx.clearBuffer(this.statsBuffer);
        }

        if (needsSampleColor) {
            if (!this.sampleColor || this.sampleColor.size < sampleColorSize) {
                this.sampleColor = new Buffer(this.device, {
                    size: sampleColorSize,
                    structSize: kSampleColorBytes,
                    bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                    memoryType: MemoryType.DeviceLocal,
                    name: "PathTracer::sampleColor",
                });
            }
            // Native uses R16Uint; WGSL storage requires r32uint (values < 2^16).
            // Offsets are implicit at fixed spp; the lookup table is variable-only.
            if (!this.fixedSampleCount && (!this.sampleOffset || this.sampleOffset.width !== frameDim[0] || this.sampleOffset.height !== frameDim[1])) {
                this.sampleOffset = new Texture(this.device, {
                    type: ResourceType.Texture2D,
                    width: frameDim[0],
                    height: frameDim[1],
                    format: ResourceFormat.R32Uint,
                    bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                    name: "PathTracer::sampleOffset",
                });
            }
        }

        // RTXDI frame setup (mirrors beginFrame/update around the path generator,
        // which writes the per-pixel surface data the resampling consumes).
        let mvec: import("@web-falcor/falcor").Texture | null = null;
        if (this.rtxdi) {
            this.dummyMvec ??= new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: 1,
                height: 1,
                format: ResourceFormat.RG32Float,
                bindFlags: ResourceBindFlags.ShaderResource,
                name: "PathTracer::dummyMvec",
            });
            mvec = renderData.getTexture("mvec") ?? this.dummyMvec;
            this.rtxdi.beginFrame(ctx, frameDim);
        }

        // Shutter paths own their primary hits and misses. GeneratePaths is
        // still needed for the adaptive sample offsets.
        if (this.generatePass) {
            const root = this.generatePass.getRootVar();
            const generator = root["CB"]["gPathGenerator"] as ShaderVar;
            if (usesShutterRays) {
                generator["params"]["frameDim"] = frameDim;
                generator["sampleCount"] = this.sampleCountInput!;
                generator["sampleOffset"] = this.sampleOffset!;
            } else {
                this.scene.bindShaderData(root);
                bindEnvOverride(root);
                // GeneratePaths can reflect this binding even when only trace samples it.
                if (lightDistribution) this.trySet(root, "gPathLightDistribution", lightDistribution);
                if (this.rtxdi) this.rtxdi.setShaderData(root, mvec);
                this.bindStats(root, frameDim);
                if (useEnvLight) {
                    generator["samplingControls"]["sampleClampDirect"] = this.sampleClampDirect;
                }
                this.bindPathTracerData(generator, vbuffer, color, frameDim);
                this.bindNRD(root, generator, "outputNRD", frameDim);
            }
            // One thread per pixel, padded to whole tiles (numthreads(256,1,1)).
            this.generatePass.execute(ctx, tiles[0]! * kScreenTileDim * kScreenTileDim, tiles[1]!);
        }

        // RTXDI resampling over the surface data written by the path generator.
        if (this.rtxdi) this.rtxdi.update(ctx, mvec!);

        // Trace paths (compute megakernel); with NRD additional data native launches two more
        // trace passes for the delta reflection / transmission guide buffers.
        const trace = (pass: ComputePass) => {
            const root = pass.getRootVar();
            this.scene!.bindShaderData(root);
            bindEnvOverride(root);
            if (this.rtxdi) this.rtxdi.setShaderData(root, mvec);
            this.bindStats(root, frameDim);
            const block = root["gPathTracer"] as ShaderVar;
            if (usesShutterRays) {
                const camera = this.scene!.camera;
                const shutter = block["cameraShutter"] as ShaderVar;
                const motion = this.cameraShutter ? camera.getShutterMotion() : null;
                const rotation = motion?.previousRotation;
                shutter["interval"] = this.cameraShutter ? camera.shutterInterval : [0, 1];
                shutter["previousOffset"] = motion ? [motion.previousOffset.x, motion.previousOffset.y, motion.previousOffset.z] : [0, 0, 0];
                shutter["previousRotation"] = rotation ? [rotation.x, rotation.y, rotation.z, rotation.w] : [0, 0, 0, 1];
                shutter["isMoving"] = motion ? 1 : 0;
            }
            if (lightDistribution) this.trySet(root, "gPathLightDistribution", lightDistribution);
            const controls = block["samplingControls"] as ShaderVar;
            if (this.useRussianRoulette) {
                controls["rrStartBounce"] = this.rrStartBounce;
                controls["rrMaxSurvival"] = this.rrMaxSurvival;
            }
            controls["sampleClampDirect"] = this.sampleClampDirect;
            controls["sampleClampIndirect"] = this.sampleClampIndirect;
            if (this.rngMode === "WorldSpace" && !usesShutterRays) {
                const cam = this.scene!.camera;
                const camPos = cam.getPosition();
                const origin = this.worldRngOrigin ?? [camPos.x, camPos.y, camPos.z];
                const tanHalfFovY = cam.getFrameHeight() / Math.max(2 * cam.getFocalLength(), 1e-4);
                const wr = block["worldRng"] as ShaderVar;
                wr["origin"] = origin;
                wr["pixelConeScale"] = (2 * tanHalfFovY) / Math.max(frameDim[1], 1);
                wr["quantizeScale"] = this.worldRngQuantizeScale;
            }
            if (this.useSurfaceWetness) {
                block["wetnessMap"] = this.wetnessMapInput!;
                block["wetNormal"] = this.wetNormalInput!;
            }
            if (this.mHeightFog.density > 0) {
                const fog = block["heightFog"] as ShaderVar;
                const up = this.mHeightFog.upAxis;
                const upLen = Math.hypot(up[0], up[1], up[2]) || 1;
                fog["densityFalloffBaseG"] = [
                    this.mHeightFog.density,
                    this.mHeightFog.heightFalloff,
                    this.mHeightFog.heightBase,
                    this.mHeightFog.anisotropy,
                ];
                fog["upMaxDist"] = [up[0] / upLen, up[1] / upLen, up[2] / upLen, this.mHeightFog.maxDistance];
                fog["albedoPad"] = [this.mHeightFog.albedo[0], this.mHeightFog.albedo[1], this.mHeightFog.albedo[2], 0];
            }
            this.bindPathTracerData(block, vbuffer, color, frameDim);
            this.bindNRD(root, block, "outputNRD", frameDim);
            this.pixelDebug.prepareProgram(root, pass);
            if (this.emissiveSampler === "Power" && this.scene!.useEmissiveLights) {
                if (!this.powerSampler || this.powerSamplerVersion !== this.scene!.emissiveVersion) {
                    this.powerSampler = new EmissivePowerSampler(this.device, this.scene!.getEmissiveFluxes());
                    this.powerSamplerVersion = this.scene!.emissiveVersion;
                }
                this.powerSampler.bindShaderData(block["emissiveSampler"] as ShaderVar);
            }
            if (this.lightBVHSampler) this.lightBVHSampler.bindShaderData(block["emissiveSampler"] as ShaderVar);
            const envSampler = block["envMapSampler"] as ShaderVar;
            if (useEnvLight) {
                if (envImportance) {
                    this.envImportanceSampler ??= createEnvImportanceSampler(this.device);
                    bindEnvImportanceMap(envSampler, envImportance, this.envImportanceSampler);
                } else if (envMapOverride) {
                    this.envImportanceSampler ??= createEnvImportanceSampler(this.device);
                    bindEnvImportanceMap(envSampler, this.envOverrideImportanceMap!, this.envImportanceSampler);
                } else {
                    const env = this.scene!.getEnvMap()!;
                    if (!this.envMapSampler || this.automaticEnvSource !== env) {
                        this.envMapSampler = new EnvMapSampler(this.device, ctx, env);
                        this.automaticEnvSource = env;
                    }
                    this.envMapSampler.bindShaderData(envSampler);
                }
            } else {
                // Env map sampler members can survive DCE with env light off.
                envSampler["importanceSampler"] = this.dummySampler!;
                envSampler["importanceMap"] = this.dummyTexFloat!;
            }
            pass.execute(ctx, frameDim[0], frameDim[1]);
        };
        trace(this.tracePass);
        if (this.traceDeltaReflectionPass) trace(this.traceDeltaReflectionPass);
        if (this.traceDeltaTransmissionPass) trace(this.traceDeltaTransmissionPass);

        // Resolve guide data / multi-sample color into the connected outputs
        // (mirrors resolvePass; with fixed spp == 1 the color loop is compiled out).
        if (this.resolvePass) {
            const root = this.resolvePass.getRootVar();
            const cb = root["CB"]!["gResolvePass"] as ShaderVar;
            const p = cb["params"] as ShaderVar;
            p["useFixedSeed"] = this.params.useFixedSeed ? 1 : 0;
            p["fixedSeed"] = this.params.fixedSeed;
            p["lodBias"] = this.params.lodBias;
            p["specularRoughnessThreshold"] = this.params.specularRoughnessThreshold;
            p["frameDim"] = frameDim;
            p["screenTiles"] = tiles;
            p["frameCount"] = this.frameCount;
            p["seed"] = this.params.useFixedSeed ? this.params.fixedSeed : this.frameCount;
            this.trySet(cb, "sampleGuideData", this.sampleGuideData ?? this.dummyBufferB!);
            this.trySet(cb, "sampleColor", this.sampleColor ?? this.dummyBufferA!);
            this.trySet(cb, "sampleCount", this.sampleCountInput ?? this.dummyTexUint!);
            this.trySet(cb, "sampleOffset", this.sampleOffset ?? this.dummyTexUint!);
            this.bindNRD(root, cb, null, frameDim);
            // Unconnected resolve outputs bind format-matched 1x1 dummies —
            // one PER OUTPUT: native binds null UAVs (writes dropped); WebGPU
            // storage bindings must match the kernel's static format and must
            // not alias, and out-of-bounds stores are dropped.
            const guideFormats: Record<string, ResourceFormat> = {
                albedo: ResourceFormat.RGBA8Unorm,
                specularAlbedo: ResourceFormat.RGBA8Unorm,
                indirectAlbedo: ResourceFormat.RGBA8Unorm,
                guideNormal: ResourceFormat.RGBA16Float,
                reflectionPosW: ResourceFormat.RGBA32Float,
                color: ResourceFormat.RGBA32Float,
            };
            const outputDummy = (name: string): Texture => {
                let t = this.outputDummies.get(name);
                if (!t) {
                    t = new Texture(this.device, {
                        type: ResourceType.Texture2D,
                        width: 1,
                        height: 1,
                        arraySize: 1,
                        mipLevels: 1,
                        format: guideFormats[name]!,
                        bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                        name: `PathTracer::dummyOut_${name}`,
                    });
                    this.outputDummies.set(name, t);
                }
                return t;
            };
            for (const name of ["albedo", "specularAlbedo", "indirectAlbedo", "guideNormal", "reflectionPosW"]) {
                const key = `output${name[0]!.toUpperCase()}${name.slice(1)}`;
                this.trySet(cb, key, renderData.getTexture(name) ?? outputDummy(name));
            }
            // The tracer writes color directly only at fixed spp == 1; otherwise
            // the resolve averages the per-sample colors.
            this.trySet(cb, "outputColor", this.fixedSampleCount && this.samplesPerPixel === 1 ? outputDummy("color") : color);
            this.resolvePass.execute(ctx, frameDim[0], frameDim[1]);
        }
        if (this.outputNRDData || this.outputNRDAdditionalData) this.copyNRDOutputs(ctx, renderData, frameDim);

        // Resolve pixel stats into the connected outputs (native copies its
        // stats textures in endFrame; the web resolve reads the packed
        // atomic buffer instead).
        if (this.statsEnabled) {
            const rayCount = renderData.getTexture("rayCount");
            const pathLength = renderData.getTexture("pathLength");
            if (!this.statsResolvePass) {
                this.statsResolvePass = ComputePass.create(this.device, {
                    path: "WebFalcor/PixelStatsResolve.cs.slang",
                    defines: { is_valid_gRayCount: rayCount ? 1 : 0, is_valid_gPathLength: pathLength ? 1 : 0 },
                });
            }
            const root = this.statsResolvePass.getRootVar();
            (root["CB"] as ShaderVar)["gFrameDim"] = frameDim;
            root["gStatsBuffer"] = this.statsBuffer!;
            if (rayCount) this.trySet(root, "gRayCount", rayCount);
            if (pathLength) this.trySet(root, "gPathLength", pathLength);
            this.statsResolvePass.execute(ctx, frameDim[0], frameDim[1]);
            // Aggregate totals for getPixelStats (mirrors PixelStats::endFrame).
            this.pixelStats ??= new PixelStats(this.device);
            this.pixelStats.resolve(ctx, this.statsBuffer!, frameDim);
        }

        if (this.rtxdi) this.rtxdi.endFrame(ctx);
        this.pixelDebug.endFrame();
        this.frameCount++;
    }
}

registerRenderPass("PathTracer", (device, props) => new PathTracer(device, props));
