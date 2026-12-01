/**
 * Raster deferred direct lighting (web-only; Falcor 4's ForwardLighting/CSM passes were
 * dropped upstream). Consumes a V-buffer (GBufferRaster.vbuffer or VBufferRaster.vbuffer),
 * rebuilds the scene's ShadingData per pixel and evaluates, without stochastic sampling:
 *  - point / spot / directional analytic lights (Falcor's evalLightApproximate),
 *    shadowed by CascadedShadowMap (PCF), by ray-traced visibility, or not at all;
 *  - the env map / constant sky as ambient light (unshadowed SH9 diffuse irradiance +
 *    env lookup in the reflection direction; envSpecularOcclusion traces one visibility ray
 *    along it so glossy surfaces don't mirror the env map through nearby geometry; on by default
 *    whenever the scene has an env map, independent of shadowMode);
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
    Buffer,
    ComputePass,
    FieldFlags,
    LightType,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    SAMPLE_GENERATOR_UNIFORM,
    SampleGenerator,
    float4x4,
    type Texture,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { kCascadeDataBytes, kCascadeDataField, kCascadedShadowMapData, kMaxCascades, type CascadedShadowMapData } from "./CascadedShadowMap.js";

/** Optional per-instance clip input (GBufferRaster's clip buffer layout: one float4 per geometry instance). */
const kClipBuffer = "clipBuffer";
const kClipStride = 16;

import { GlassRefraction } from "../Glass/GlassRefraction.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/RasterLighting/DeferredLighting.cs.slang";
const kSHShaderFile = "RenderPasses/RasterLighting/EnvSH.cs.slang";

// Per-axis sample count for finite emitters. Per-pixel jitter stays fixed across replays.
const kDefaultAreaGrid = 16;
const kMaxAreaGrid = 16;

const kBrdfModels = ["Material", "LambertGGX"] as const;
const kShadowModes = ["None", "ShadowMap", "RayTraced"] as const;
type BrdfModel = (typeof kBrdfModels)[number];
type ShadowMode = (typeof kShadowModes)[number];
/**
 * Auto = on whenever the scene has an env map and geometry (i.e. a BVH to trace the reflection ray against), in every
 * shadow mode; the env specular visibility does not depend on how the analytic lights are shadowed. On / Off force it.
 */
const kEnvOcclusionModes = ["Auto", "On", "Off"] as const;
type EnvOcclusionMode = (typeof kEnvOcclusionModes)[number];
/** Default max roughness of the env-specular mirror ray; mirrors kDefaultEnvSpecOcclusionMaxRoughness (EnvSpecOcclusion.slangh). */
export const kDefaultEnvOcclusionMaxRoughness = 1;
/** Default fade of the mirror-ray occlusion; off (#44 rule: a blocked mirror ray occludes at every roughness). */
export const kDefaultEnvOcclusionFade = false;
/**
 * A1c back-face shading normal (d9598322 + 85b7ac20): default off in stack/6 (conductor ruling on the rc4 Blender COMPAT,
 * 2026-11-30); stack/6.1 turns it on once its Blender mismatch is understood and a regression test guards it.
 */
export const kDefaultBackFaceShadingNormal = false;
/**
 * Transmission (D87 A2b; default Off until stack/6.1, see kDefaultTransmission): Auto = when the scene has a StandardMaterial with specularTransmission > 0, the lit frame is
 * composited through GlassRefraction's ray-traced refraction (the same code as the GlassRefraction pass), so glass is
 * see-through as part of the scene shading, below the render graph; scenes without such materials run exactly as
 * before. Off = glass shades as an opaque surface (reflection only).
 */
const kTransmissionModes = ["Auto", "Off"] as const;
type TransmissionMode = (typeof kTransmissionModes)[number];
/**
 * Default transmission mode. "Off" while the importer's transmission mapping is gated off (stack/6 fallback: glass
 * renders as on stack/5); stack/6.1 turns both on together ("Auto" here, kImportGltfTransmission true in the importer).
 */
const kDefaultTransmission: TransmissionMode = "Off";
/**
 * GlassRefraction settings for the in-lighting composite: the batch-7 recipe card's see-through glass, shadows stopped by
 * glass. Hits behind glass scale their SH sky light by GlassRefraction's four-ray sky visibility (the pass default):
 * through a window one mostly sees an interior or a room the sky does not reach, and lighting it with the open sky made
 * windows 10-14x too bright against Blender COMPAT (X03, NEMO 8963861; with sky visibility 3.2 vs Blender 3.1).
 */
const kTransmissionGlass = {
    backgroundSource: "RayTraced",
    reflectionSource: "RayTraced",
    roughRays: 4,
    thicknessModel: "Material",
    thickness: 0.05,
    envReflection: true,
    shadowsThroughGlass: false,
    skyVisibility: true,
    strength: 1,
} as const;
/**
 * D90 production frame (unfinished feature, default-off switch, deleted once adopted): shade with the material's
 * normal-mapped frame (props.guideNormal, which also applies the A1c back-face flip) and sample textures at the primary
 * hit's ray-cone LOD instead of LOD 0. Off: no new define, the shader and its program key are unchanged.
 */
export const kDefaultProductionNormalsLod = false;

const kOptionalOutputs = [
    { name: "visibility", texname: "gVisibility", format: ResourceFormat.R32Float, desc: "Visibility of the shadowed light (1 = lit)" },
    { name: "diffuse", texname: "gDiffuse", format: ResourceFormat.RGBA32Float, desc: "Direct diffuse radiance (Material model: whole analytic-light BSDF term)" },
    { name: "specular", texname: "gSpecular", format: ResourceFormat.RGBA32Float, desc: "Direct specular radiance" },
];

export class DeferredLighting extends RenderPass {
    private pass: ComputePass | null = null;
    private passKey = "";
    private shPass: ComputePass | null = null;
    private shBuffer: Buffer | null = null;
    private shSource: unknown = null;
    private sampleGenerator: SampleGenerator;

    private brdf: BrdfModel = "Material";
    private mAreaGrid: number = kDefaultAreaGrid;
    private shadowMode: ShadowMode = "ShadowMap";
    private envLighting = true;
    private analyticLights = true;
    private emissive = true;
    private envBackground = true;
    private envSpecularOcclusion: EnvOcclusionMode = "Auto";
    private envSpecularOcclusionMaxRoughness: number = kDefaultEnvOcclusionMaxRoughness;
    private envSpecularOcclusionFade = kDefaultEnvOcclusionFade;
    private backFaceShadingNormal = kDefaultBackFaceShadingNormal;
    private productionNormalsLod = kDefaultProductionNormalsLod;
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
    private transmission: TransmissionMode = kDefaultTransmission;
    /** In-lighting glass composite (Auto transmission), created on first use. */
    private glass: GlassRefraction | null = null;
    /** Lit frame before the glass composite; reallocated when the output size changes. */
    private litFrame: Texture | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.sampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
        this.setProperties(props);
    }

    /** Validates the whole update before applying any of it; unknown keys or invalid values throw and keep previous state. */
    override setProperties(props: Properties): void {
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
        const envLighting = reader.boolean("envLighting", this.envLighting);
        const analyticLights = reader.boolean("analyticLights", this.analyticLights);
        const emissive = reader.boolean("emissive", this.emissive);
        const envBackground = reader.boolean("envBackground", this.envBackground);
        const envSpecularOcclusion = reader.structured<EnvOcclusionMode>(
            "envSpecularOcclusion",
            this.envSpecularOcclusion,
            (value) => {
                if (typeof value !== "string" || !(kEnvOcclusionModes as readonly string[]).includes(value)) {
                    throw new Error(`unknown envSpecularOcclusion '${String(value)}' (${kEnvOcclusionModes.join(", ")})`);
                }
                return value as EnvOcclusionMode;
            },
        );
        // Default max roughness 1 without fade: the #44 rule (a blocked mirror ray occludes at every roughness). 0.6 with
        // fade is UE4's SSR rule (EnvSpecOcclusion.slangh); as a default it let rough walls leak the sky (env_spec_gate,
        // stack/6-rc2), so it is opt-in only.
        const envSpecularOcclusionMaxRoughness = reader.number(
            "envSpecularOcclusionMaxRoughness",
            this.envSpecularOcclusionMaxRoughness,
            0,
            1,
        );
        const envSpecularOcclusionFade = reader.boolean("envSpecularOcclusionFade", this.envSpecularOcclusionFade);
        const backFaceShadingNormal = reader.boolean("backFaceShadingNormal", this.backFaceShadingNormal);
        const productionNormalsLod = reader.boolean("productionNormalsLod", this.productionNormalsLod);
        const depthBias = reader.number("depthBias", this.depthBias, -Infinity, Infinity);
        const normalBias = reader.number("normalBias", this.normalBias, -Infinity, Infinity);
        const pcfRadius = reader.number("pcfRadius", this.pcfRadius, 0, Infinity);
        const cookieLight = reader.integer("cookieLight", this.cookieLight, -1, 1_000_000);
        const cookieWorldSize = reader.structured<number>("cookieWorldSize", this.cookieWorldSize, (value) => {
            if (typeof value !== "number" || !Number.isFinite(value) || !(value > 0)) {
                throw new Error(`cookieWorldSize must be > 0 (${String(value)})`);
            }
            return value;
        });
        const cookieOffset = reader.vector2(
            "cookieOffset",
            [this.cookieOffset[0]!, this.cookieOffset[1]!],
            -Infinity,
            Infinity,
        );
        const transmission = reader.structured<TransmissionMode>("transmission", this.transmission, (value) => {
            if (typeof value !== "string" || !(kTransmissionModes as readonly string[]).includes(value)) {
                throw new Error(`unknown transmission '${String(value)}' (${kTransmissionModes.join(", ")})`);
            }
            return value as TransmissionMode;
        });
        reader.rejectUnknown();
        if (brdf !== this.brdf) this.glass = null;
        this.brdf = brdf;
        this.shadowMode = shadowMode;
        this.mAreaGrid = areaGrid;
        this.envLighting = envLighting;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.envBackground = envBackground;
        this.envSpecularOcclusion = envSpecularOcclusion;
        this.envSpecularOcclusionMaxRoughness = envSpecularOcclusionMaxRoughness;
        this.envSpecularOcclusionFade = envSpecularOcclusionFade;
        this.backFaceShadingNormal = backFaceShadingNormal;
        this.productionNormalsLod = productionNormalsLod;
        this.depthBias = depthBias;
        this.normalBias = normalBias;
        this.pcfRadius = pcfRadius;
        this.cookieLight = cookieLight;
        this.cookieWorldSize = cookieWorldSize;
        this.cookieOffset = [...cookieOffset];
        this.transmission = transmission;
    }

    override getProperties(): Properties {
        return new Properties({
            brdf: this.brdf,
            shadowMode: this.shadowMode,
            areaLightGrid: this.mAreaGrid,
            envLighting: this.envLighting,
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            envBackground: this.envBackground,
            envSpecularOcclusion: this.envSpecularOcclusion,
            ...(this.envSpecularOcclusionMaxRoughness !== kDefaultEnvOcclusionMaxRoughness && {
                envSpecularOcclusionMaxRoughness: this.envSpecularOcclusionMaxRoughness,
            }),
            ...(this.envSpecularOcclusionFade !== kDefaultEnvOcclusionFade && { envSpecularOcclusionFade: this.envSpecularOcclusionFade }),
            ...(this.backFaceShadingNormal !== kDefaultBackFaceShadingNormal && { backFaceShadingNormal: this.backFaceShadingNormal }),
            ...(this.productionNormalsLod !== kDefaultProductionNormalsLod && { productionNormalsLod: this.productionNormalsLod }),
            depthBias: this.depthBias,
            normalBias: this.normalBias,
            pcfRadius: this.pcfRadius,
            cookieLight: this.cookieLight,
            cookieWorldSize: this.cookieWorldSize,
            cookieOffset: [...this.cookieOffset],
            ...(this.transmission !== kDefaultTransmission && { transmission: this.transmission }),
        });
    }

    override renderUI(ui: UIWidgets): void {
        ui.dropdown("BRDF", [...kBrdfModels], this.brdf, (v) => (this.brdf = v as BrdfModel));
        ui.dropdown("Shadows", [...kShadowModes], this.shadowMode, (v) => (this.shadowMode = v as ShadowMode));
        ui.checkbox("Env / sky light", this.envLighting, (v) => (this.envLighting = v));
        ui.checkbox("Analytic lights", this.analyticLights, (v) => (this.analyticLights = v));
        ui.checkbox("Emission", this.emissive, (v) => (this.emissive = v));
        ui.checkbox("Env background", this.envBackground, (v) => (this.envBackground = v));
        ui.dropdown("Env specular occlusion", [...kEnvOcclusionModes], this.envSpecularOcclusion, (v) => (this.envSpecularOcclusion = v as EnvOcclusionMode));
        ui.slider("Depth bias (world)", this.depthBias, 0, 0.1, 0.0005, (v) => (this.depthBias = v));
        ui.slider("Normal bias (texels)", this.normalBias, 0, 8, 0.1, (v) => (this.normalBias = v));
        ui.slider("PCF radius", this.pcfRadius, 0, 4, 1, (v) => (this.pcfRadius = Math.round(v)));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("shadowMap", "CascadedShadowMap.shadowMap").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kCascadeDataField, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("cookie", "Light cookie (rgb multiplier projected from `cookieLight`)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("lightingState", "SceneLighting ordering dependency").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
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

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
        this.shSource = null;
        this.glass?.setScene(scene);
    }

    /** The texture the lighting kernel writes: the output itself, or the pre-composite frame when glass is shown. */
    private lightingTarget(color: Texture, composite: boolean): Texture {
        if (!composite) return color;
        if (!this.litFrame || this.litFrame.width !== color.width || this.litFrame.height !== color.height) {
            this.litFrame?.destroy();
            this.litFrame = this.device.createTexture2D(color.width, color.height, ResourceFormat.RGBA32Float, 1, 1, undefined,
                ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        }
        return this.litFrame;
    }

    /** Whether the env specular term traces its visibility ray (see kEnvOcclusionModes). */
    private useEnvSpecOcclusion(): boolean {
        if (this.envSpecularOcclusion !== "Auto") return this.envSpecularOcclusion === "On";
        return !!this.scene && !!this.scene.getEnvMap() && this.scene.worldBounds !== null;
    }

    /** Projects the env map onto SH9 once per env map (GPU, one workgroup). */
    private updateEnvSH(ctx: RenderContext): void {
        const env = this.scene!.getEnvMap();
        if (this.shBuffer && this.shSource === env) return;
        if (!this.shBuffer) {
            this.shBuffer = new Buffer(this.device, {
                size: 9 * 16,
                structSize: 16,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "DeferredLighting::envSH",
            });
        }
        if (!this.shPass) {
            this.shPass = ComputePass.create(this.device, { path: kSHShaderFile, defines: this.scene!.getSceneDefines() });
        }
        const root = this.shPass.getRootVar();
        this.scene!.bindShaderData(root);
        root["gSH"] = this.shBuffer;
        this.shPass.execute(ctx, 64, 1);
        this.shSource = env;
    }

    /** Index of the cookie light among the active lights, or -1 when there is none. */
    private resolveCookieLight(): number {
        const lights = this.scene!.activeLights;
        if (this.cookieLight >= 0) return this.cookieLight < lights.length ? this.cookieLight : -1;
        return lights.findIndex((l) => l.type === LightType.Directional || l.type === LightType.Distant);
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color")!;
        if (!this.scene) {
            ctx.clearTexture(color, [0, 0, 0, 0]);
            return;
        }
        const scene = this.scene;
        const cascadeBuf = renderData.getBuffer(kCascadeDataField);
        const csm = cascadeBuf ? undefined : (renderData.dictionary.get(kCascadedShadowMapData) as CascadedShadowMapData | undefined);
        const shadowMap = renderData.getTexture("shadowMap");
        const useShadowMap = this.shadowMode === "ShadowMap" && !!shadowMap && (!!cascadeBuf || !!csm);
        const useCsmBuffer = useShadowMap && !!cascadeBuf;
        const shadowMode = this.shadowMode === "RayTraced" ? 2 : useShadowMap ? 1 : 0;
        const useEnv = this.envLighting && scene.useEnvLight;
        const outputs = kOptionalOutputs.map((o) => ({ ...o, tex: renderData.getTexture(o.name) }));

        const envOcclusion = useEnv && this.useEnvSpecOcclusion();
        const defines = scene.getSceneDefines().addAll({
            BRDF_MODEL: this.brdf === "Material" ? 0 : 1,
            SHADOW_MODE: shadowMode,
            HAS_FINITE_EMITTERS: scene.activeLights.some((light) => light.type >= LightType.Distant) ? 1 : 0,
            AREA_LIGHT_GRID: this.mAreaGrid,
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: useEnv ? 1 : 0,
            USE_ENV_BACKGROUND: this.envBackground && scene.useEnvBackground ? 1 : 0,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            ENV_SPEC_OCCLUSION: envOcclusion ? 1 : 0,
            is_valid_gViewW: renderData.getTexture("viewW") ? 1 : 0,
        });
        for (const o of outputs) defines.add(`is_valid_${o.texname}`, o.tex ? 1 : 0);
        // Cookie: only defined when a cookie is bound and the light exists, so the default shader is unchanged.
        const cookie = renderData.getTexture("cookie");
        const cookieLight = cookie && this.analyticLights && scene.useAnalyticLights ? this.resolveCookieLight() : -1;
        if (cookieLight >= 0) defines.add("USE_LIGHT_COOKIE", 1);
        // Per-instance clip of the visibility rays: only with a clip buffer bound and rays traced (the default define set
        // stays untouched; the shadow-map path clips in CascadedShadowMap).
        const clipBuffer = renderData.getBuffer(kClipBuffer);
        const clipCount = clipBuffer ? Math.floor(clipBuffer.size / kClipStride) : 0;
        const clip = clipBuffer !== undefined && clipCount > 0 && (shadowMode === 2 || envOcclusion);
        if (clip) defines.add("INSTANCE_CLIP", 1);
        // A1c flag: only defined when on, so the default shader (and its program key) is the pre-A1c one.
        if (this.backFaceShadingNormal) defines.add("BACKFACE_SHADING_NORMAL", 1);
        // D90 switch: only defined when on, so the default shader (and its program key) is unchanged.
        if (this.productionNormalsLod) defines.add("D90_PRODUCTION_FRAME", 1);
        if (useCsmBuffer) defines.add("USE_CSM_BUFFER", 1);
        defines.addAll(this.sampleGenerator.getDefines());
        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }
        if (useEnv) this.updateEnvSH(ctx);

        const root = this.pass.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gFrameDim"] = [color.width, color.height];
        const cam = scene.camera;
        const p = cam.getPosition(), t = cam.getTarget();
        const fwd = [t.x - p.x, t.y - p.y, t.z - p.z];
        const len = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!);
        cb["gCamForward"] = fwd.map((x) => x / len);
        const env = scene.getEnvMap();
        cb["gEnvSpecLodScale"] = env ? Math.max(0, env.texture.mipCount - 1) : 0;
        if (envOcclusion) {
            cb["gEnvSpecOcclusionMaxRoughness"] = this.envSpecularOcclusionMaxRoughness;
            cb["gEnvSpecOcclusionFade"] = this.envSpecularOcclusionFade ? 1 : 0;
        }
        if (useShadowMap) {
            if (useCsmBuffer) {
                root["gCascadeData"] = cascadeBuf!;
            } else {
                const mats: float4x4[] = [];
                for (let c = 0; c < kMaxCascades; c++) mats.push(csm!.viewProj[Math.min(c, csm!.cascadeCount - 1)]!);
                const pad = (a: number[]) => [0, 1, 2, 3].map((i) => a[Math.min(i, a.length - 1)]!);
                cb["gShadowLightIndex"] = csm!.lightIndex;
                cb["gCascadeCount"] = csm!.cascadeCount;
                cb["gCascadeViewProj"] = mats;
                cb["gCascadeSplits"] = pad(csm!.splits);
                cb["gCascadeTexelWorld"] = pad(csm!.texelWorld);
                cb["gCascadeDepthScale"] = pad(csm!.depthRange.map((r) => 1 / r));
                cb["gCascadeSize"] = csm!.size;
            }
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
        if (useEnv) root["gEnvSH"] = this.shBuffer!;
        if (clip) {
            root["InstanceClipCB"]["gClipCount"] = clipCount;
            root["gInstanceClip"] = clipBuffer!;
        }
        root["gVBuffer"] = renderData.getTexture("vbuffer")!;
        const viewW = renderData.getTexture("viewW");
        if (viewW) root["gViewW"] = viewW;
        if (cookieLight >= 0) {
            cb["gCookieLightIndex"] = cookieLight;
            cb["gCookieWorldSize"] = this.cookieWorldSize;
            cb["gCookieOffset"] = [this.cookieOffset[0] ?? 0, this.cookieOffset[1] ?? 0];
            cb["gCookieDim"] = [cookie!.width, cookie!.height];
            root["gCookie"] = cookie!;
        }
        const composite = this.transmission === "Auto" && scene.hasSpecularTransmission();
        const target = this.lightingTarget(color, composite);
        root["gOutputColor"] = target;
        for (const o of outputs) if (o.tex) root[o.texname] = o.tex;
        this.pass.execute(ctx, color.width, color.height);
        if (composite) {
            if (!this.glass) {
                this.glass = new GlassRefraction(this.device, new Properties({ ...kTransmissionGlass }));
                this.glass.setScene(scene);
            }
            this.glass.composite(ctx, target, renderData.getTexture("vbuffer")!, color);
        }
    }
}

registerRenderPass("DeferredLighting", (device, props) => new DeferredLighting(device, props), {
    desc: "Raster deferred direct lighting (analytic lights + shadow map, SH sky, emission) from a V-buffer",
});
