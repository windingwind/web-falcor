/**
 * Raster deferred direct lighting (web-only; Falcor 4's ForwardLighting/CSM passes were
 * dropped upstream). Consumes a V-buffer (GBufferRaster.vbuffer or VBufferRaster.vbuffer),
 * rebuilds the scene's ShadingData per pixel and evaluates, without stochastic sampling:
 *  - point / spot / directional analytic lights (Falcor's evalLightApproximate),
 *    shadowed by CascadedShadowMap (PCF), by ray-traced visibility, or not at all;
 *  - sky irradiance and visibility from a connected SkyVisibility pass, or the pre-A125 SH sky
 *    and mirror-ray path when its optional skyIndirect input is unconnected;
 *  - emission, and the env map as background.
 * Optional input `clipBuffer` (GBufferRaster's per-instance clip entries): with RayTraced shadows (and the env specular
 * occlusion ray) the visibility rays skip the clipped parts of clipped instances, so clipped / dissolving objects lose
 * their shadow with them. Without it (or without rays) nothing changes; for ShadowMap shadows connect the same buffer
 * to CascadedShadowMap.clipBuffer.
 * brdf = "Material" evaluates the scene material (IMaterialInstance::eval, i.e. the same BSDF
 * the path tracers use); "LambertGGX" is the classic real-time model from the material's
 * BSDFProperties (Lambert + GGX / height-correlated Smith / Schlick).
 *
 * Light cookie (optional input `cookie`): one light's radiance is multiplied by a projected texture (rgb), e.g. a
 * gobo, window frame or cloud-shadow pattern. `cookieLight` picks the light (-1 = the first directional/distant
 * light); directional lights tile the cookie over `cookieWorldSize` world units (shifted by `cookieOffset`), spot
 * lights project it over the cone. Without a bound cookie the pass compiles and runs exactly as before.
 */

import {
    readEnvironment,
    readEnvironmentImportance,
    reflectEnvironmentImportance,
    skySamplingModeOf,
    validateEnvironmentImportance,
    validateEnvironmentProducer,
    validateSkyReceiver,
    readSkySampling,
    readSkyControl,
    validateSkyControl,
    type SkyControl,
    type SkySamplingProperties,
    DirectionalOcclusion,
    validateEnvironmentProfile,
    skyEnvironmentSources,
} from "./EnvironmentInputs.js";
import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
import { validateSurfaceWetnessProvenance } from "../Weather/SurfaceWetness.js";
import {
    ComputePass,
    FieldFlags,
    FieldType,
    LightType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    RuntimeError,
    SAMPLE_GENERATOR_UNIFORM,
    SampleGenerator,
    Sampler,
    TextureAddressingMode,
    TextureFilteringMode,
    type Texture,
    registerRenderPass,
    type CompileData,
    type Device,
    type Field,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { kCascadeDataBytes, kCascadeDataField } from "./CascadedShadowMap.js";
import { readShadowVisibilityMeta } from "./ShadowVisibility.js";
import {
    defaultEnvTextureFormat,
    isSupportedEnvTextureFormat,
    kEnvIrradianceSHBytes,
    validateEnvTextureField,
    validateEnvTextureResource,
} from "./EnvPrefilterPass.js";

/** Optional per-instance clip input (GBufferRaster's clip buffer layout: one float4 per geometry instance). */
const kClipBuffer = "clipBuffer";
const kClipStride = 16;

import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/RasterLighting/DeferredLighting.cs.slang";

// Per-axis sample count for finite emitters. Per-pixel jitter stays fixed across replays.
const kDefaultAreaGrid = 16;
const kMaxAreaGrid = 16;

const kBrdfModels = ["Material", "LambertGGX"] as const;
const kShadowModes = ["None", "ShadowMap", "RayTraced"] as const;
const kSkyLightingModes = ["SkyVisibility", "Off"] as const;
type BrdfModel = (typeof kBrdfModels)[number];
type ShadowMode = (typeof kShadowModes)[number];
type SkyLightingMode = (typeof kSkyLightingModes)[number];
// A1c back-face shading normal: always on since render-fix step 5 (old `backFaceShadingNormal` property accepted, ignored).
// Transmission (glass seen through) is handled by the default ForwardTranslucency graph stage (with SceneColorPyramid
// and GBufferRaster Exclude policies; D141 A) or the optional explicit GlassRefraction RT node after this pass (V1: no pass inside a pass).
// D90 production frame: always on since render-fix step 7 (no switch; the old `productionNormalsLod` property is accepted
// and ignored): shade with the material's normal-mapped frame (props.guideNormal, which also applies the A1c back-face
// flip) and sample textures at the primary hit's ray-cone LOD, as Blender, three.js and Filament do by default.
/** Sky sampling density for the dedicated SkyVisibility pass. */
export const kDefaultSkyVisibilityGrid = 8;

/** Removed properties (V3): fail loudly with a migration hint instead of silently ignoring. */
const kRemovedProperties: Record<string, string> = {
    productionNormalsLod: "D90 production normals and ray-cone texture LOD are always on; remove this property.",
    backFaceShadingNormal: "A1c back-face shading normal flip is always on; remove this property.",
    skyVisibility: "V4: wire a SkyVisibility pass via SkyVis.skyIndirect -> L.skyIndirect instead.",
    skySpecularOcclusion: "B2 roughness-blended sky specular occlusion is always on when skyIndirect is connected; remove this property.",
    skyVisibilityGrid: "V4: set 'gridSize' on the SkyVisibility pass instead.",
    transmission: "V1: wire SceneColorPyramid + ForwardTranslucency (with GBufferRaster alphaBlendPolicy/transmissionPolicy 'Exclude') as the default raster glass path, or wire an explicit optional GlassRefraction node instead.",
};

const kOptionalOutputs = [
    { name: "visibility", texname: "gVisibility", format: ResourceFormat.R32Float, desc: "Visibility of the shadowed light (1 = lit)" },
    { name: "diffuse", texname: "gDiffuse", format: ResourceFormat.RGBA32Float, desc: "Direct diffuse radiance (Material model: whole analytic-light BSDF term)" },
    { name: "specular", texname: "gSpecular", format: ResourceFormat.RGBA32Float, desc: "Direct specular radiance" },
    { name: "sharpLocal", texname: "gSharpLocal", format: ResourceFormat.RGBA32Float, desc: "Weighted sharp reflections of shaded surfaces" },
    { name: "sharpDistant", texname: "gSharpDistant", format: ResourceFormat.RGBA32Float, desc: "Weighted sharp reflections of the distant environment" },
];

export class DeferredLighting extends RenderPass {
    private skySampling: SkySamplingProperties = { skySpecularSamples: 256, skySpecularSeed: 0 };
    private requirePrefiltered = false;
    private pass: ComputePass | null = null;
    private passKey = "";
    private envCubeSampler: Sampler | null = null;
    private envLatLongSampler: Sampler | null = null;
    private sampleGenerator: SampleGenerator;

    private brdf: BrdfModel = "Material";
    private mAreaGrid: number = kDefaultAreaGrid;
    private shadowMode: ShadowMode = "ShadowMap";
    /** Pass-wide Cycles geometry cutoff in [0, 1]. Cycles authors it per object. */
    private shadowTerminatorGeometryOffset = 0.1;
    private skyLighting: SkyLightingMode = "SkyVisibility";
    private analyticLights = true;
    private emissive = true;
    private envBackground = true;
    private envSpecularOcclusion: SkyControl = "On";
    /** Fill occluded broad VNDF specular rays with SkyVisibility indirect radiance instead of black (requires skyIndirect and envSpecularOcclusion !== "Off"). */
    private indirectSpecular = false;
    /** Constant shadow depth bias in world units. */
    private depthBias = 0.002;
    /** Normal offset in shadow texels. */
    private normalBias = 1.5;
    private pcfRadius = 1;
    /** Light the cookie applies to (-1 = first directional/distant light). */
    private cookieLight = -1;
    /** Directional lights: world size of one cookie tile. */
    private cookieWorldSize = 10;
    /** Directional lights: uv offset of the cookie (e.g. animated for drifting cloud shadows). */
    private cookieOffset: number[] = [0, 0];

    constructor(device: Device, props: Properties) {
        super(device);
        this.sampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
        this.setProperties(props);
    }

    /** Validates the whole update before applying any of it; removed/unknown keys or invalid values throw and keep previous state. */
    override setProperties(props: Properties): void {
        for (const [key, hint] of Object.entries(kRemovedProperties)) {
            if (props.has(key)) {
                throw new Error(`DeferredLighting: removed property '${key}' (${hint})`);
            }
        }
        const reader = new PropertyReader("DeferredLighting", props);
        const brdf = reader.structured<BrdfModel>("brdf", this.brdf, (value) => {
            if (typeof value !== "string" || !(kBrdfModels as readonly string[]).includes(value)) {
                throw new Error(`unknown brdf '${String(value)}' (${kBrdfModels.join(", ")})`);
            }
            return value as BrdfModel;
        });
        const shadowMode = reader.structured<ShadowMode>("shadowMode", this.shadowMode, (value) => {
            if (typeof value !== "string" || !(kShadowModes as readonly string[]).includes(value)) {
                throw new Error(`unknown shadowMode '${String(value)}' (${kShadowModes.join(", ")})`);
            }
            return value as ShadowMode;
        });
        const areaGrid = reader.integer("areaLightGrid", this.mAreaGrid, 1, kMaxAreaGrid);
        const shadowTerminatorGeometryOffset = reader.number("shadowTerminatorGeometryOffset", this.shadowTerminatorGeometryOffset, 0, 1);
        if (props.has("skyLighting") && props.has("envLighting")) {
            throw new Error("DeferredLighting: specify 'skyLighting' or the legacy 'envLighting' boolean, not both");
        }
        // Keep explicit boolean callers on the same contract during graph migration.
        const envLighting = reader.boolean("envLighting", this.skyLighting === "SkyVisibility");
        const skyLighting = reader.structured<SkyLightingMode>("skyLighting", envLighting ? "SkyVisibility" : "Off", (value) => {
            if (typeof value !== "string" || !(kSkyLightingModes as readonly string[]).includes(value)) {
                throw new Error(`unknown skyLighting '${String(value)}' (${kSkyLightingModes.join(", ")})`);
            }
            return value as SkyLightingMode;
        });
        const analyticLights = reader.boolean("analyticLights", this.analyticLights);
        const emissive = reader.boolean("emissive", this.emissive);
        const envBackground = reader.boolean("envBackground", this.envBackground);
        reader.number("envSpecularOcclusionMaxRoughness", 1, 0, 1);
        reader.boolean("envSpecularOcclusionFade", false);
        const depthBias = reader.number("depthBias", this.depthBias, -Infinity, Infinity);
        const normalBias = reader.number("normalBias", this.normalBias, -Infinity, Infinity);
        const pcfRadius = reader.roundedInteger("pcfRadius", this.pcfRadius, 0, 16);
        const cookieLight = reader.integer("cookieLight", this.cookieLight, -1, 1024);
        const cookieWorldSize = reader.structured<number>("cookieWorldSize", this.cookieWorldSize, (value) => {
            if (typeof value !== "number" || !(value > 0)) throw new Error(`cookieWorldSize must be > 0 (${String(value)})`);
            return value;
        });
        const cookieOffset = reader.structured<number[]>("cookieOffset", this.cookieOffset, (value) => {
            if (!Array.isArray(value) || value.length < 2 || !value.slice(0, 2).every((v) => typeof v === "number" && Number.isFinite(v))) {
                throw new Error("cookieOffset must be a 2-number array");
            }
            return [value[0] as number, value[1] as number];
        });
        reader.enumeration("directionalOcclusion", DirectionalOcclusion.BentNormal, DirectionalOcclusion);
        const requirePrefiltered = reader.boolean("requirePrefiltered", this.requirePrefiltered);
        const skySampling = readSkySampling(reader, this.skySampling);
        const envSpecularOcclusion = readSkyControl("DeferredLighting", reader, props, this.envSpecularOcclusion);
        const indirectSpecular = reader.boolean("indirectSpecular", this.indirectSpecular);
        reader.rejectUnknown();
        if (skySamplingModeOf(skySampling) !== skySamplingModeOf(this.skySampling)) this.requestRecompile();
        this.skySampling = skySampling;
        if (requirePrefiltered !== this.requirePrefiltered) this.requestRecompile();
        this.requirePrefiltered = requirePrefiltered;
        this.brdf = brdf;
        this.shadowMode = shadowMode;
        this.shadowTerminatorGeometryOffset = shadowTerminatorGeometryOffset;
        this.mAreaGrid = areaGrid;
        const skyModeChanged = this.skyLighting !== skyLighting;
        this.skyLighting = skyLighting;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.envBackground = envBackground;
        if (envSpecularOcclusion !== this.envSpecularOcclusion) this.requestRecompile();
        this.envSpecularOcclusion = envSpecularOcclusion;
        if (indirectSpecular !== this.indirectSpecular) this.requestRecompile();
        this.indirectSpecular = indirectSpecular;
        this.depthBias = depthBias;
        this.normalBias = normalBias;
        this.pcfRadius = pcfRadius;
        this.cookieLight = cookieLight;
        this.cookieWorldSize = cookieWorldSize;
        this.cookieOffset = [...cookieOffset];
        if (skyModeChanged) this.requestRecompile();
    }

    override getProperties(): Properties {
        return new Properties({
            ...this.skySampling,
            requirePrefiltered: this.requirePrefiltered,
            brdf: this.brdf,
            shadowMode: this.shadowMode,
            ...(this.shadowTerminatorGeometryOffset !== 0.1 ? { shadowTerminatorGeometryOffset: this.shadowTerminatorGeometryOffset } : {}),
            areaLightGrid: this.mAreaGrid,
            skyLighting: this.skyLighting,
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            envBackground: this.envBackground,
            ...(this.envSpecularOcclusion === "Off" && { envSpecularOcclusion: "Off" }),
            ...(this.indirectSpecular ? { indirectSpecular: true } : {}),
            depthBias: this.depthBias,
            normalBias: this.normalBias,
            pcfRadius: this.pcfRadius,
            cookieLight: this.cookieLight,
            cookieWorldSize: this.cookieWorldSize,
            cookieOffset: [...this.cookieOffset],
        });
    }

    override renderUI(ui: UIWidgets): void {
        ui.dropdown("BRDF", [...kBrdfModels], this.brdf, (v) => (this.brdf = v as BrdfModel));
        ui.dropdown("Shadows", [...kShadowModes], this.shadowMode, (v) => (this.shadowMode = v as ShadowMode));
        ui.dropdown("Sky lighting", kSkyLightingModes, this.skyLighting, (v) => this.setProperties(new Properties({ skyLighting: v })));
        ui.checkbox("Analytic lights", this.analyticLights, (v) => (this.analyticLights = v));
        ui.checkbox("Emission", this.emissive, (v) => (this.emissive = v));
        ui.checkbox("Env background", this.envBackground, (v) => (this.envBackground = v));
        ui.slider("Depth bias (world)", this.depthBias, 0, 0.1, 0.0005, (v) => (this.depthBias = v));
        ui.slider("Normal bias (texels)", this.normalBias, 0, 8, 0.1, (v) => (this.normalBias = v));
        ui.slider("PCF radius", this.pcfRadius, 0, 4, 1, (v) => (this.pcfRadius = Math.round(v)));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        const connBent = compileData.connectedResources?.getField("bentNormal");
        const bentFmt =
            connBent && (connBent.format_ === ResourceFormat.RGBA16Float || connBent.format_ === ResourceFormat.RGBA32Float)
                ? connBent.format_
                : ResourceFormat.RGBA32Float;
        const connPrefilter = compileData.connectedResources?.getField("envPrefiltered");
        const connSH = compileData.connectedResources?.getField("envIrradianceSH");
        // Diagnose a partial pair before graph allocation reports just the missing individual port.
        if (Boolean(connPrefilter) !== Boolean(connSH))
            validateEnvironmentProfile("DeferredLighting", this.requirePrefiltered, Boolean(connPrefilter), Boolean(connSH));
        const prefilterFmt =
            connPrefilter && isSupportedEnvTextureFormat(connPrefilter.format_, this.device)
                ? connPrefilter.format_
                : defaultEnvTextureFormat(this.device);
        const connEnvMap = compileData.connectedResources?.getField("envMap");
        const envMapFmt =
            connEnvMap && isSupportedEnvTextureFormat(connEnvMap.format_, this.device)
                ? connEnvMap.format_
                : defaultEnvTextureFormat(this.device);

        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("shadowMap", "CascadedShadowMap.shadowMap").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kCascadeDataField, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("shadowVisibility", "ShadowVisibility.shadowVisibility (all-light float32 visibility buffer)")
            .rawBuffer(0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("cookie", "Light cookie (rgb multiplier projected from `cookieLight`)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        // Optional: unconnected graphs use the cooperative L2 SH + directional glossy sky path.
        r.addInput("skyIndirect", "SkyVisibility.skyIndirect (.rgb = irradianceVisible + bounce, .a = visibility)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(this.requirePrefiltered && this.skyLighting === "SkyVisibility" ? FieldFlags.None : FieldFlags.Optional);
        r.addInput("skyBounce", "SkyVisibility.skyBounce (.rgb = bounced radiance from occluded directions, .a = occluded fraction)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("bentNormal", "SSAO.bentNormal (.xyz = unit world-space bent normal for SH sky AO)")
            .format(bentFmt)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("wetnessMap", "Optional SurfaceWetness.wetnessMap (pre-lighting wetness/puddle/darkening/gloss)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("wetNormal", "Optional SurfaceWetness.wetNormal (pre-lighting wet world normal + puddleRoughness)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("envPrefiltered", "EnvPrefilterPass.envPrefiltered (Filament PMREM GGX specular cubemap)")
            .textureCube(0, 0, 0)
            .format(prefilterFmt)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(this.requirePrefiltered ? FieldFlags.None : FieldFlags.Optional);
        r.addInput("envIrradianceSH", "EnvPrefilterPass.envIrradianceSH (144 B = 9 x float4 L2 SH coefficients)")
            .rawBuffer(kEnvIrradianceSHBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(this.requirePrefiltered ? FieldFlags.None : FieldFlags.Optional);
        reflectEnvironmentImportance(r, skySamplingModeOf(this.skySampling));
        r.addInput("envMap", "Optional full-resolution lat-long environment texture for background when overriding Scene.envMap")
            .texture2D(0, 0, 1, 0)
            .format(envMapFmt)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("ao", "SH sky only. SSAO or ContactAO visibility in red (0 occluded, 1 visible), combined with material AO by minimum")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("lightingState", "SceneLighting / LightEdit ordering dependency").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("materialState", "MaterialEdit ordering dependency").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("cameraState", "CameraEdit / CameraShake / DollyZoom ordering dependency").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kClipBuffer, "Per-instance clip entries (GBufferRaster clipBuffer): visibility rays ignore clipped geometry")
            .rawBuffer(0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("color", "Direct radiance")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        for (const o of kOptionalOutputs) {
            r.addOutput(o.name, o.desc).texture2D(w, h).format(o.format)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
        }
        return r;
    }

    private validateFloat4Tex2DField(fieldName: string, field: Field | undefined): void {
        if (!field) return;
        if (field.type_ !== FieldType.Texture2D || field.sampleCount > 1 || field.arraySize > 1) {
            throw new RuntimeError(
                `DeferredLighting: input '${fieldName}' must be a single-sampled non-array Texture2D, got ${FieldType[field.type_]} (sampleCount=${field.sampleCount}, arraySize=${field.arraySize}).`,
            );
        }
        if (field.format_ !== ResourceFormat.RGBA32Float && field.format_ !== ResourceFormat.RGBA16Float) {
            const fmtName = ResourceFormat[field.format_] ?? String(field.format_);
            throw new RuntimeError(
                `DeferredLighting: input '${fieldName}' requires RGBA32Float or RGBA16Float format, got ${fmtName}.`,
            );
        }
    }

    override validateGraph(name: string): void {
        validateSkyControl("DeferredLighting", name, this.envSpecularOcclusion);
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        const connected = compileData.connectedResources;
        if (connected?.getField("ao")) {
            if (connected.getField("skyIndirect")) {
                throw new Error("DeferredLighting: connect either 'ao' for SH sky or 'skyIndirect' for traced sky. Both inputs estimate geometric sky occlusion.");
            }
            if (this.skyLighting === "Off") {
                throw new RuntimeError("DeferredLighting: 'ao' requires SH sky lighting. Enable sky lighting or disconnect 'ao'.");
            }
        }
        this.validateFloat4Tex2DField("skyIndirect", compileData.connectedResources?.getField("skyIndirect"));
        this.validateFloat4Tex2DField("skyBounce", compileData.connectedResources?.getField("skyBounce"));
        this.validateFloat4Tex2DField("bentNormal", compileData.connectedResources?.getField("bentNormal"));
        const wetMapField = connected?.getField("wetnessMap");
        const wetNormField = connected?.getField("wetNormal");
        if (Boolean(wetMapField) !== Boolean(wetNormField)) {
            throw new RuntimeError("DeferredLighting: 'wetnessMap' and 'wetNormal' must be connected together (from SurfaceWetness).");
        }
        this.validateFloat4Tex2DField("wetnessMap", wetMapField);
        this.validateFloat4Tex2DField("wetNormal", wetNormField);
        if (connected?.getField("bentNormal") && !connected.getField("ao")) {
            throw new RuntimeError(
                "DeferredLighting: unknown specular input 'bentNormal'; connect 'ao' for SSAO SH bent normals or remove the obsolete edge.",
            );
        }
        validateSkyReceiver("DeferredLighting", compileData, this.scene, this.skyLighting !== "Off");
        if (this.indirectSpecular) {
            if (!connected?.getField("skyBounce")) {
                throw new RuntimeError("DeferredLighting: 'indirectSpecular' requires a connected 'skyBounce' edge (from SkyVisibility).");
            }
            if (this.skyLighting === "Off") {
                throw new RuntimeError("DeferredLighting: 'indirectSpecular' requires sky lighting to be enabled.");
            }
            if (this.envSpecularOcclusion === "Off") {
                throw new RuntimeError("DeferredLighting: 'indirectSpecular' cannot be combined with envSpecularOcclusion 'Off'.");
            }
        }
        // Explicit shadow mode (P9 / A345): ShadowMap requires both shadowMap and cascadeData edges unless
        // precomputed visibility is supplied by ShadowVisibility.shadowVisibility; never silently fall back.
        if (this.shadowMode === "ShadowMap" && !connected?.getField("shadowVisibility")) {
            if (!compileData.connectedResources?.getField("shadowMap")) {
                throw new Error(
                    "DeferredLighting: shadowMode 'ShadowMap' requires a connected 'shadowMap' edge (from CascadedShadowMap); connect CSM.shadowMap and CSM.cascadeData, or set shadowMode to 'RayTraced' or 'None'.",
                );
            }
            const connCascade = compileData.connectedResources?.getField(kCascadeDataField);
            if (!connCascade || connCascade.type_ !== FieldType.RawBuffer || connCascade.width < kCascadeDataBytes) {
                throw new RuntimeError(
                    `DeferredLighting: shadowMode 'ShadowMap' requires a connected '${kCascadeDataField}' RawBuffer (>= ${kCascadeDataBytes} B from CascadedShadowMap).`,
                );
            }
        }
        const connBent = compileData.connectedResources?.getField("bentNormal");
        const bentFmt =
            connBent && (connBent.format_ === ResourceFormat.RGBA16Float || connBent.format_ === ResourceFormat.RGBA32Float)
                ? connBent.format_
                : ResourceFormat.RGBA32Float;
        const connPrefilter = compileData.connectedResources?.getField("envPrefiltered");
        const connSH = compileData.connectedResources?.getField("envIrradianceSH");
        const connEnvMap = compileData.connectedResources?.getField("envMap");
        validateEnvTextureField("DeferredLighting", "envPrefiltered", connPrefilter, FieldType.TextureCube, this.device);
        validateEnvTextureField("DeferredLighting", "envMap", connEnvMap, FieldType.Texture2D, this.device);
        if (connSH) {
            if (connSH.type_ !== FieldType.RawBuffer || connSH.width !== kEnvIrradianceSHBytes) {
                throw new RuntimeError(
                    `DeferredLighting: input 'envIrradianceSH' must be a ${kEnvIrradianceSHBytes}-byte RawBuffer, got ${FieldType[connSH.type_]} (${connSH.width} B).`,
                );
            }
        }
        if (connEnvMap && (!connPrefilter || !connSH)) {
            throw new RuntimeError(
                "DeferredLighting: 'envMap' background override requires connected 'envPrefiltered' and 'envIrradianceSH' inputs so lighting and background share a single source.",
            );
        }
        validateEnvironmentProfile("DeferredLighting", this.requirePrefiltered, Boolean(connPrefilter), Boolean(connSH));
        validateEnvironmentProducer("DeferredLighting", compileData);
        validateEnvironmentImportance("DeferredLighting", compileData, skySamplingModeOf(this.skySampling));
        if (this.requirePrefiltered && this.skyLighting === "SkyVisibility" && !compileData.connectedResources?.getField("skyIndirect"))
            throw new RuntimeError("DeferredLighting: the prefiltered SkyVisibility diffuse profile requires skyIndirect.");
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
    }

    /** Index of the cookie light among the active lights, or -1 when there is none. */
    private resolveCookieLight(): number {
        const lights = this.scene!.activeLights;
        if (this.cookieLight >= 0) return this.cookieLight < lights.length ? this.cookieLight : -1;
        return lights.findIndex((l) => l.type === LightType.Directional || l.type === LightType.Distant);
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color")!;
        const envPair = readEnvironment("DeferredLighting", renderData, this.device, this.requirePrefiltered);
        const prefilterInfo = envPair?.info;
        const envImportance = readEnvironmentImportance(
            "DeferredLighting",
            renderData,
            skySamplingModeOf(this.skySampling),
            envPair,
        );
        if (!this.scene) {
            ctx.clearTexture(color, [0, 0, 0, 0]);
            return;
        }
        const scene = this.scene;
        const shadowVisBuf = renderData.getBuffer("shadowVisibility");
        const shadowVisMeta = shadowVisBuf ? readShadowVisibilityMeta(renderData, shadowVisBuf) : undefined;
        const useShadowVisBuf = shadowVisBuf !== undefined;
        if (useShadowVisBuf && shadowVisMeta) {
            if (shadowVisMeta.lightCount !== scene.activeLights.length) {
                throw new RuntimeError(
                    `DeferredLighting: shadowVisibility buffer covers ${shadowVisMeta.lightCount} lights, but scene has ${scene.activeLights.length}.`,
                );
            }
            if (shadowVisMeta.width !== color.width || shadowVisMeta.height !== color.height) {
                throw new RuntimeError(
                    `DeferredLighting: shadowVisibility dimensions (${shadowVisMeta.width}x${shadowVisMeta.height}) must match output (${color.width}x${color.height}).`,
                );
            }
        }
        const cascadeBuf = renderData.getBuffer(kCascadeDataField);
        const shadowMap = renderData.getTexture("shadowMap");
        if (!useShadowVisBuf && this.shadowMode === "ShadowMap" && (!shadowMap || !cascadeBuf || cascadeBuf.size < kCascadeDataBytes)) {
            throw new RuntimeError(
                `DeferredLighting: shadowMode 'ShadowMap' requires connected 'shadowMap' and '${kCascadeDataField}' (>= ${kCascadeDataBytes} B from CascadedShadowMap).`,
            );
        }
        const useShadowMap = !useShadowVisBuf && this.shadowMode === "ShadowMap";
        const useCsmBuffer = useShadowMap;
        const effectiveMode = useShadowVisBuf && shadowVisMeta ? shadowVisMeta.shadowMode : this.shadowMode;
        const shadowMode = effectiveMode === "RayTraced" ? 2 : effectiveMode === "ShadowMap" ? 1 : 0;

        const envPrefiltered = renderData.getTexture("envPrefiltered");
        const envIrradianceSH = renderData.getBuffer("envIrradianceSH");
        const envMapOverride = renderData.getTexture("envMap");
        validateEnvTextureResource("DeferredLighting", "envPrefiltered", envPrefiltered, ResourceType.TextureCube, this.device);
        validateEnvTextureResource("DeferredLighting", "envMap", envMapOverride, ResourceType.Texture2D, this.device);
        if (envIrradianceSH && envIrradianceSH.size !== kEnvIrradianceSHBytes) {
            throw new RuntimeError(
                `DeferredLighting: input 'envIrradianceSH' must be ${kEnvIrradianceSHBytes} bytes, got ${envIrradianceSH.size}.`,
            );
        }
        validateEnvironmentProfile("DeferredLighting", this.requirePrefiltered, Boolean(envPrefiltered), Boolean(envIrradianceSH));
        const hasPrefilteredPair = envPrefiltered !== undefined && envIrradianceSH !== undefined;
        if (envMapOverride && !hasPrefilteredPair) {
            throw new RuntimeError(
                "DeferredLighting: 'envMap' background override requires connected 'envPrefiltered' and 'envIrradianceSH' inputs.",
            );
        }
        if (envMapOverride && prefilterInfo) {
            if (!prefilterInfo.isOverride) {
                throw new RuntimeError(
                    "DeferredLighting: 'envMap' override cannot be bound when EnvPrefilterPass uses Scene.envMap.",
                );
            }
            if (prefilterInfo.sourceTexture && envMapOverride !== prefilterInfo.sourceTexture) {
                throw new RuntimeError(
                    "DeferredLighting: 'envMap' must match the source texture bound to EnvPrefilterPass 'envMap'.",
                );
            }
        }
        if (prefilterInfo?.irradianceSH && prefilterInfo.irradianceSH !== envIrradianceSH)
            throw new RuntimeError("DeferredLighting: environment inputs come from different projections.");
        const hasEnvLightSource = prefilterInfo ? prefilterInfo.active : scene.useEnvLight;
        const hasEnvBgSource = prefilterInfo ? prefilterInfo.active : scene.useEnvBackground;
        const isEnvOverride = prefilterInfo?.isOverride ?? false;

        const useEnv = this.skyLighting === "SkyVisibility" && hasEnvLightSource;
        const useEnvBg = this.envBackground && hasEnvBgSource;
        const skyIndirect = renderData.getTexture("skyIndirect");
        if (skyIndirect && (skyIndirect.type !== ResourceType.Texture2D || (skyIndirect.format !== ResourceFormat.RGBA32Float && skyIndirect.format !== ResourceFormat.RGBA16Float))) {
            throw new RuntimeError(`DeferredLighting: input 'skyIndirect' requires a Texture2D with RGBA32Float or RGBA16Float format.`);
        }
        if (this.requirePrefiltered && this.skyLighting === "SkyVisibility" && !skyIndirect)
            throw new RuntimeError("DeferredLighting: skyIndirect is missing from the prefiltered SkyVisibility diffuse profile.");
        const skySource = skyIndirect ? skyEnvironmentSources(renderData).get(skyIndirect) : undefined;
        if (skyIndirect && (skySource ? skySource.cube !== envPrefiltered || skySource.sh !== envIrradianceSH : isEnvOverride)) {
            throw new RuntimeError(
                "DeferredLighting: cannot combine 'skyIndirect' (from another environment) with the selected environment input on 'envPrefiltered'/'envIrradianceSH'; set Scene.envMap so all passes share one environment or disconnect 'skyIndirect'.",
            );
        }
        const useSkyIndirect = useEnv && skyIndirect !== undefined;
        const skyBounce = renderData.getTexture("skyBounce");
        if (skyBounce && (skyBounce.type !== ResourceType.Texture2D || (skyBounce.format !== ResourceFormat.RGBA32Float && skyBounce.format !== ResourceFormat.RGBA16Float))) {
            throw new RuntimeError(`DeferredLighting: input 'skyBounce' requires a Texture2D with RGBA32Float or RGBA16Float format.`);
        }
        const skyBounceSource = skyBounce ? skyEnvironmentSources(renderData).get(skyBounce) : undefined;
        if (skyBounce && (skyBounceSource ? skyBounceSource.cube !== envPrefiltered || skyBounceSource.sh !== envIrradianceSH : isEnvOverride)) {
            throw new RuntimeError(
                "DeferredLighting: cannot combine 'skyBounce' (from another environment) with the selected environment input on 'envPrefiltered'/'envIrradianceSH'; set Scene.envMap so all passes share one environment or disconnect 'skyBounce'.",
            );
        }
        const useSkyBounce = useEnv && this.indirectSpecular && this.envSpecularOcclusion !== "Off" && skyBounce !== undefined;
        const bentNormalTex = renderData.getTexture("bentNormal");
        if (bentNormalTex && (bentNormalTex.type !== ResourceType.Texture2D || (bentNormalTex.format !== ResourceFormat.RGBA32Float && bentNormalTex.format !== ResourceFormat.RGBA16Float))) {
            throw new RuntimeError(`DeferredLighting: input 'bentNormal' requires a Texture2D with RGBA32Float or RGBA16Float format.`);
        }
        const ao = renderData.getTexture("ao");
        const vbuffer = renderData.getTexture("vbuffer")!;
        const wetnessMap = renderData.getTexture("wetnessMap");
        const wetNormal = renderData.getTexture("wetNormal");
        if (Boolean(wetnessMap) !== Boolean(wetNormal)) {
            throw new RuntimeError("DeferredLighting: 'wetnessMap' and 'wetNormal' must both be bound.");
        }
        if (wetnessMap && wetNormal) {
            for (const [name, tex] of [["wetnessMap", wetnessMap], ["wetNormal", wetNormal]] as const) {
                if (tex.type !== ResourceType.Texture2D || tex.sampleCount > 1 || tex.arraySize > 1 || (tex.format !== ResourceFormat.RGBA32Float && tex.format !== ResourceFormat.RGBA16Float)) {
                    throw new RuntimeError(`DeferredLighting: input '${name}' requires a single-sampled non-array Texture2D with RGBA32Float or RGBA16Float format.`);
                }
                if (tex.width !== color.width || tex.height !== color.height) {
                    throw new RuntimeError(`DeferredLighting: input '${name}' dimensions (${tex.width}x${tex.height}) must match output (${color.width}x${color.height}).`);
                }
            }
            validateSurfaceWetnessProvenance("DeferredLighting", renderData, wetnessMap, wetNormal, vbuffer);
        }
        const useSurfaceWetness = wetnessMap !== undefined && wetNormal !== undefined;
        if (ao && !useEnv) {
            throw new RuntimeError("DeferredLighting: 'ao' requires an enabled scene environment. Enable environment lighting or disconnect 'ao'.");
        }
        const outputs = kOptionalOutputs.map((o) => ({ ...o, tex: renderData.getTexture(o.name) }));

        const sampled = useEnv;
        const defines = scene.getSceneDefines().addAll({
            BRDF_MODEL: this.brdf === "Material" ? 0 : 1,
            ADJUST_VBUFFER_SHADING_NORMALS: getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0,
            SHADOW_MODE: shadowMode,
            SHADOW_TERMINATOR_GEOMETRY_OFFSET: this.shadowTerminatorGeometryOffset,
            HAS_FINITE_EMITTERS: (useShadowVisBuf && shadowVisMeta ? shadowVisMeta.hasFiniteEmitters : scene.hasFiniteEmitters) ? 1 : 0,
            AREA_LIGHT_GRID: useShadowVisBuf && shadowVisMeta ? shadowVisMeta.areaLightGrid : this.mAreaGrid,
            ...(useShadowVisBuf && { USE_SHADOW_VISIBILITY_BUFFER: 1 }),
            ...(useShadowVisBuf && shadowVisMeta?.softSunEnabled && { SHADOW_VIS_SOFT_SUN: 1 }),
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: useEnv ? 1 : 0,
            USE_ENV_BACKGROUND: useEnvBg ? 1 : 0,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            is_valid_gViewW: renderData.getTexture("viewW") ? 1 : 0,
        });
        for (const o of outputs) defines.add(`is_valid_${o.texname}`, o.tex ? 1 : 0);
        // Cookie: only defined when a cookie is bound and the light exists, so the default shader is unchanged.
        const cookie = renderData.getTexture("cookie");
        const cookieLight = cookie && this.analyticLights && scene.useAnalyticLights ? this.resolveCookieLight() : -1;
        if (cookieLight >= 0) defines.add("USE_LIGHT_COOKIE", 1);
        // Production raster factories wire EnvPrefilterPass -> {envPrefiltered, envIrradianceSH}.
        const env = scene.getEnvMap();
        const needShIrradiance = useEnv && !useSkyIndirect;
        const useEnvBgMap = useEnvBg && envMapOverride !== undefined;
        const useEnvBgPrefiltered = useEnvBg && isEnvOverride && !envMapOverride;
        const useEnvPrefiltered = (useEnv || useEnvBgPrefiltered) && hasPrefilteredPair;
        const useEnvIrradianceSH = needShIrradiance && hasPrefilteredPair;
        if (ao) defines.add("AO_INPUT", 1);
        if (useSkyIndirect) defines.add("SKY_INDIRECT_INPUT", 1);
        else if (useEnv) {
            defines.add("LEGACY_SKY_FALLBACK", 1);
        }
        if (useEnvPrefiltered) defines.add("ENV_PREFILTERED_INPUT", 1);
        if (useEnvIrradianceSH) defines.add("ENV_IRRADIANCE_SH_INPUT", 1);
        if (useEnvBgMap) defines.add("ENV_BACKGROUND_MAP_INPUT", 1);
        if (useEnvBgPrefiltered) defines.add("ENV_BACKGROUND_PREFILTERED", 1);
        // render-fix P9: in ShadowMap mode (with CSM edge connected, enforced at compile()), lights not covered by the
        // cascaded shadow map get ray-traced visibility when a BVH is present.
        const rtLights = !useShadowVisBuf && this.shadowMode === "ShadowMap" && !!shadowMap && scene.worldBounds !== null && this.analyticLights && scene.useAnalyticLights;
        if (rtLights) defines.add("RT_LIGHT_VISIBILITY", 1);
        const useAoBentNormal = !useSkyIndirect && useEnv && ao !== undefined && bentNormalTex !== undefined;
        if (useAoBentNormal) defines.add("AO_BENT_NORMAL_INPUT", 1);
        if (useSurfaceWetness) defines.add("USE_SURFACE_WETNESS", 1);
        if (sampled) {
            defines.add("SAMPLED_SKY_GGX", 1);
            if (useSkyBounce) {
                defines.add("SKY_INDIRECT_SPECULAR", 1);
            }
        }
        const useEnvImportance = sampled && useEnvPrefiltered && envImportance !== undefined;
        if (useEnvImportance) defines.add("SKY_IMPORTANCE_MIS", 1);
        const clipBuffer = renderData.getBuffer(kClipBuffer);
        const clipCount = clipBuffer ? Math.floor(clipBuffer.size / kClipStride) : 0;
        const clip = clipBuffer !== undefined && clipCount > 0 && (shadowMode === 2 || rtLights || sampled);
        if (clip) defines.add("INSTANCE_CLIP", 1);
        defines.add("D90_PRODUCTION_FRAME", 1); // D90 always on (render-fix step 7)
        if (useCsmBuffer) defines.add("USE_CSM_BUFFER", 1);
        defines.addAll(this.sampleGenerator.getDefines());
        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }

        const root = this.pass.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gSkySpecularSamples"] = this.skySampling.skySpecularSamples;
        cb["gSkySpecularSeed"] = this.skySampling.skySpecularSeed;
        cb["gSkyUnitVisibility"] = this.envSpecularOcclusion === "Off" ? 1 : 0;
        cb["gFrameDim"] = [color.width, color.height];
        const cam = scene.camera;
        const p = cam.getPosition(), t = cam.getTarget();
        const fwd = [t.x - p.x, t.y - p.y, t.z - p.z];
        const len = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!);
        cb["gCamForward"] = fwd.map((x) => x / len);
        cb["gEnvSpecLodScale"] = !useEnvPrefiltered && env ? Math.max(0, env.texture.mipCount - 1) : 0;
        cb["gEnvPrefilteredMaxLod"] = useEnvPrefiltered ? Math.max(0, envPrefiltered!.mipCount - 1) : 0;
        if (useShadowVisBuf) {
            root["gShadowVisibilityIn"] = shadowVisBuf!;
            const lights = scene.activeLights;
            cb["gShadowLightIndex"] =
                shadowVisMeta && shadowVisMeta.csmLightIndex >= 0
                    ? shadowVisMeta.csmLightIndex
                    : shadowMode === 2
                        ? lights.findIndex((l) => (l.type === LightType.Directional || l.type === LightType.Distant) && l.castShadow !== false)
                        : -1;
            cb["gCascadeCount"] = 0;
        } else if (useShadowMap) {
            root["gCascadeData"] = cascadeBuf!;
            cb["gDepthBias"] = this.depthBias;
            cb["gNormalBias"] = this.normalBias;
            cb["gPcfRadius"] = this.pcfRadius;
            root["gShadowMap"] = shadowMap!;
        } else {
            // Ray-traced mode shadows every analytic light; the visibility output reports the first directional one.
            const lights = scene.activeLights;
            cb["gShadowLightIndex"] = shadowMode === 2 ? lights.findIndex((l) => (l.type === LightType.Directional || l.type === LightType.Distant) && l.castShadow !== false) : -1;
            cb["gCascadeCount"] = 0;
        }
        if (useSkyIndirect) root["gSkyIndirect"] = skyIndirect!;
        if (useSkyBounce) root["gSkyBounce"] = skyBounce!;
        if (useAoBentNormal) root["gBentNormal"] = bentNormalTex!;
        if (useSurfaceWetness) {
            root["gWetnessMap"] = wetnessMap!;
            root["gWetNormal"] = wetNormal!;
        }
        if (useEnvPrefiltered) {
            this.envCubeSampler ??= new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Clamp,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
            root["gEnvPrefiltered"] = envPrefiltered!;
            root["gEnvPrefilteredSampler"] = this.envCubeSampler;
        }
        if (useEnvIrradianceSH) root["gEnvIrradianceSH"] = envIrradianceSH!;
        if (useEnvImportance) root["gEnvImportance"] = envImportance!;
        if (useEnvBgMap) {
            this.envLatLongSampler ??= new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Wrap,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
            root["gEnvBackgroundMap"] = envMapOverride!;
            root["gEnvBackgroundSampler"] = this.envLatLongSampler;
        }
        if (ao) root["gAO"] = ao;
        if (clip) {
            root["InstanceClipCB"]["gClipCount"] = clipCount;
            root["gInstanceClip"] = clipBuffer!;
        }
        root["gVBuffer"] = vbuffer;
        const viewW = renderData.getTexture("viewW");
        if (viewW) root["gViewW"] = viewW;
        if (cookieLight >= 0) {
            cb["gCookieLightIndex"] = cookieLight;
            cb["gCookieWorldSize"] = this.cookieWorldSize;
            cb["gCookieOffset"] = [this.cookieOffset[0] ?? 0, this.cookieOffset[1] ?? 0];
            cb["gCookieDim"] = [cookie!.width, cookie!.height];
            root["gCookie"] = cookie!;
        }
        root["gOutputColor"] = color;
        for (const o of outputs) if (o.tex) root[o.texname] = o.tex;
        this.pass.execute(ctx, color.width, color.height);
    }
}

registerRenderPass("DeferredLighting", (device, props) => new DeferredLighting(device, props), {
    desc: "Raster deferred direct lighting (analytic lights + shadow map, SH sky, emission) from a V-buffer",
});
