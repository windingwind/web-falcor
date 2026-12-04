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

import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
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

import { PropertyReader } from "../Utils/PropertyReader.js";
import { createPrincipledTablesBuffer } from "./PrincipledTables.js";

const kShaderFile = "RenderPasses/RasterLighting/DeferredLighting.cs.slang";
const kSHShaderFile = "RenderPasses/RasterLighting/EnvSH.cs.slang";

// Per-axis sample count for finite emitters. Per-pixel jitter stays fixed across replays.
const kDefaultAreaGrid = 16;
const kMaxAreaGrid = 16;

const kBrdfModels = ["Material", "LambertGGX"] as const;
const kShadowModes = ["None", "ShadowMap", "RayTraced"] as const;
const kSkyLightingModes = ["SkyVisibility", "Off"] as const;
type BrdfModel = (typeof kBrdfModels)[number];
type ShadowMode = (typeof kShadowModes)[number];
type SkyLightingMode = (typeof kSkyLightingModes)[number];
/**
 * Auto = on whenever the scene has an env map and geometry (i.e. a BVH to trace the reflection ray against), in every
 * shadow mode; the env specular visibility does not depend on how the analytic lights are shadowed. On / Off force it.
 */
const kEnvOcclusionModes = ["Auto", "On", "Off"] as const;
type EnvOcclusionMode = (typeof kEnvOcclusionModes)[number];
/** Default max roughness for environment specular occlusion. */
export const kDefaultEnvOcclusionMaxRoughness = 1;
/** Whether the occlusion strength fades out toward the maximum roughness. */
export const kDefaultEnvOcclusionFade = false;
// A1c back-face shading normal: always on since render-fix step 5 (old `backFaceShadingNormal` property accepted, ignored).
// Transmission (glass seen through) is the GlassRefraction graph node after this pass (render-fix step 8, conductor rule
// 12-01: no pass inside a pass); the old `transmission` property is accepted and ignored.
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
    transmission: "V1: wire a GlassRefraction pass via L.color -> Glass.color and GB.vbuffer -> Glass.vbuffer instead.",
};

const kOptionalOutputs = [
    { name: "visibility", texname: "gVisibility", format: ResourceFormat.R32Float, desc: "Visibility of the shadowed light (1 = lit)" },
    { name: "diffuse", texname: "gDiffuse", format: ResourceFormat.RGBA32Float, desc: "Direct diffuse radiance (Material model: whole analytic-light BSDF term)" },
    { name: "specular", texname: "gSpecular", format: ResourceFormat.RGBA32Float, desc: "Direct specular radiance" },
];

export class DeferredLighting extends RenderPass {
    /** Cycles Principled albedo tables (PrincipledTables.ts), owned by this pass, uploaded on first use. */
    private principledTables: Buffer | null = null;
    private pass: ComputePass | null = null;
    private passKey = "";
    private shPass: ComputePass | null = null;
    private shBuffer: Buffer | null = null;
    private shSource: unknown = null;
    private sampleGenerator: SampleGenerator;

    private brdf: BrdfModel = "Material";
    private mAreaGrid: number = kDefaultAreaGrid;
    private shadowMode: ShadowMode = "ShadowMap";
    private skyLighting: SkyLightingMode = "SkyVisibility";
    private analyticLights = true;
    private emissive = true;
    private envBackground = true;
    private envSpecularOcclusion: EnvOcclusionMode = "Auto";
    private envSpecularOcclusionMaxRoughness: number = kDefaultEnvOcclusionMaxRoughness;
    private envSpecularOcclusionFade = kDefaultEnvOcclusionFade;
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
        const envSpecularOcclusion = reader.structured<EnvOcclusionMode>("envSpecularOcclusion", this.envSpecularOcclusion, (value) => {
            if (typeof value !== "string" || !(kEnvOcclusionModes as readonly string[]).includes(value)) {
                throw new Error(`unknown envSpecularOcclusion '${String(value)}' (${kEnvOcclusionModes.join(", ")})`);
            }
            return value as EnvOcclusionMode;
        });
        const envSpecularOcclusionMaxRoughness = reader.number("envSpecularOcclusionMaxRoughness", this.envSpecularOcclusionMaxRoughness, 0, 1);
        const envSpecularOcclusionFade = reader.boolean("envSpecularOcclusionFade", this.envSpecularOcclusionFade);
        const depthBias = reader.number("depthBias", this.depthBias, -Infinity, Infinity);
        const normalBias = reader.number("normalBias", this.normalBias, -Infinity, Infinity);
        const pcfRadius = reader.integer("pcfRadius", this.pcfRadius, 0, 16);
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
        reader.rejectUnknown();
        this.brdf = brdf;
        this.shadowMode = shadowMode;
        this.mAreaGrid = areaGrid;
        const skyModeChanged = this.skyLighting !== skyLighting;
        this.skyLighting = skyLighting;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.envBackground = envBackground;
        this.envSpecularOcclusion = envSpecularOcclusion;
        this.envSpecularOcclusionMaxRoughness = envSpecularOcclusionMaxRoughness;
        this.envSpecularOcclusionFade = envSpecularOcclusionFade;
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
            brdf: this.brdf,
            shadowMode: this.shadowMode,
            areaLightGrid: this.mAreaGrid,
            skyLighting: this.skyLighting,
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            envBackground: this.envBackground,
            envSpecularOcclusion: this.envSpecularOcclusion,
            ...(this.envSpecularOcclusionMaxRoughness !== kDefaultEnvOcclusionMaxRoughness && {
                envSpecularOcclusionMaxRoughness: this.envSpecularOcclusionMaxRoughness,
            }),
            ...(this.envSpecularOcclusionFade !== kDefaultEnvOcclusionFade && { envSpecularOcclusionFade: this.envSpecularOcclusionFade }),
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
        // Optional: unconnected graphs use the pre-A125 SH sky path.
        r.addInput("skyIndirect", "SkyVisibility.skyIndirect (.rgb = irradianceVisible + bounce, .a = visibility)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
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

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        // Explicit shadow mode (P9 / arch conformance): ShadowMap requires a connected shadowMap edge; never silently fall back.
        if (this.shadowMode === "ShadowMap" && !compileData.connectedResources?.getField("shadowMap")) {
            throw new Error(
                "DeferredLighting: shadowMode 'ShadowMap' requires a connected 'shadowMap' edge (from CascadedShadowMap); connect CSM.shadowMap (and CSM.cascadeData) or set shadowMode to 'RayTraced' or 'None'.",
            );
        }
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
        this.shSource = null;
    }


    /** Whether the env specular term traces its visibility ray (see kEnvOcclusionModes). */
    private useEnvSpecOcclusion(): boolean {
        if (this.envSpecularOcclusion !== "Auto") return this.envSpecularOcclusion === "On";
        return !!this.scene && !!this.scene.getEnvMap() && this.scene.worldBounds !== null;
    }

    /** Projects the sky for secondary hits seen in sharp specular reflections. */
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
        const useEnv = this.skyLighting === "SkyVisibility" && scene.useEnvLight;
        const skyIndirect = renderData.getTexture("skyIndirect");
        const useSkyIndirect = useEnv && skyIndirect !== undefined;
        const outputs = kOptionalOutputs.map((o) => ({ ...o, tex: renderData.getTexture(o.name) }));

        const envOcclusion = useEnv && this.useEnvSpecOcclusion();
        const legacyEnvSpecOcc = envOcclusion && !useSkyIndirect;
        const vbuffer = renderData.getTexture("vbuffer")!;
        const defines = scene.getSceneDefines().addAll({
            BRDF_MODEL: this.brdf === "Material" ? 0 : 1,
            ADJUST_VBUFFER_SHADING_NORMALS: useSkyIndirect && getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0,
            SHADOW_MODE: shadowMode,
            HAS_FINITE_EMITTERS: scene.activeLights.some((light) => light.type >= LightType.Distant) ? 1 : 0,
            AREA_LIGHT_GRID: this.mAreaGrid,
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: useEnv ? 1 : 0,
            USE_ENV_BACKGROUND: this.envBackground && scene.useEnvBackground ? 1 : 0,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            is_valid_gViewW: renderData.getTexture("viewW") ? 1 : 0,
        });
        for (const o of outputs) defines.add(`is_valid_${o.texname}`, o.tex ? 1 : 0);
        // Cookie: only defined when a cookie is bound and the light exists, so the default shader is unchanged.
        const cookie = renderData.getTexture("cookie");
        const cookieLight = cookie && this.analyticLights && scene.useAnalyticLights ? this.resolveCookieLight() : -1;
        if (cookieLight >= 0) defines.add("USE_LIGHT_COOKIE", 1);
        // Connected V4 graphs keep their explicit sky path. Unconnected graphs
        // retain the SH diffuse and mirror-ray occlusion path from before A125.
        const env = scene.getEnvMap();
        if (useSkyIndirect) defines.add("SKY_INDIRECT_INPUT", 1);
        else if (useEnv) {
            defines.add("LEGACY_SKY_FALLBACK", 1);
            // The broad integral uses the LambertGGX closure and its Principled energy terms.
            // A single texel retains the existing solid-color sky lookup and visibility.
            if (this.brdf !== "Material" && env && (env.texture.width > 1 || env.texture.height > 1))
                defines.add("LEGACY_DIRECTIONAL_GLOSSY", 1);
        }
        if (legacyEnvSpecOcc) defines.add("ENV_SPEC_OCCLUSION", 1);
        // render-fix P9: in ShadowMap mode (with CSM edge connected, enforced at compile()), lights not covered by the
        // cascaded shadow map get ray-traced visibility when a BVH is present.
        const rtLights = this.shadowMode === "ShadowMap" && !!shadowMap && scene.worldBounds !== null && this.analyticLights && scene.useAnalyticLights;
        if (rtLights) defines.add("RT_LIGHT_VISIBILITY", 1);
        const useSkySpecOcc = useSkyIndirect && envOcclusion && scene.worldBounds !== null;
        const clipBuffer = renderData.getBuffer(kClipBuffer);
        const clipCount = clipBuffer ? Math.floor(clipBuffer.size / kClipStride) : 0;
        const clip = clipBuffer !== undefined && clipCount > 0 && (shadowMode === 2 || rtLights || legacyEnvSpecOcc || useSkySpecOcc);
        if (clip) defines.add("INSTANCE_CLIP", 1);
        defines.add("D90_PRODUCTION_FRAME", 1); // D90 always on (render-fix step 7)
        if (useCsmBuffer) defines.add("USE_CSM_BUFFER", 1);
        if (useSkySpecOcc) defines.add("SKY_SPECULAR_OCCLUSION", 1);
        defines.addAll(this.sampleGenerator.getDefines());
        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }

        if (useSkySpecOcc || (useEnv && !useSkyIndirect)) this.updateEnvSH(ctx);

        const root = this.pass.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gFrameDim"] = [color.width, color.height];
        const cam = scene.camera;
        const p = cam.getPosition(), t = cam.getTarget();
        const fwd = [t.x - p.x, t.y - p.y, t.z - p.z];
        const len = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!);
        cb["gCamForward"] = fwd.map((x) => x / len);
        cb["gEnvSpecLodScale"] = env ? Math.max(0, env.texture.mipCount - 1) : 0;
        if (useSkySpecOcc || legacyEnvSpecOcc) {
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
        if (useSkyIndirect) root["gSkyIndirect"] = skyIndirect!;
        if (useSkySpecOcc || (useEnv && !useSkyIndirect)) root["gEnvSH"] = this.shBuffer!;
        if (this.brdf === "LambertGGX") root["gPrincipledTables"] = (this.principledTables ??= createPrincipledTablesBuffer(this.device));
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
