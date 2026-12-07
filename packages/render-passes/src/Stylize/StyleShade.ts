/**
 * StyleShade: deferred re-shading of the scene with a per-material style table.
 *
 * Consumes a V-buffer like DeferredLighting and evaluates the same direct-lighting terms (analytic lights, SH9 sky
 * diffuse, env-map specular, emission, env background), but lets every material pick a shading style:
 *  - diffuseModel : lambert | wrap (wrap factor) | halfLambert | minnaert (minnaertK);
 *  - hemisphere ambient : lerp(groundColor, skyColor, 0.5 N.y + 0.5) * albedo, blended over the sky term by hemiMix;
 *  - flatMix      : blends the shaded diffuse towards the plain albedo (unlit look);
 *  - specModel    : ggx (the reference lobe) | blinn (normalized Blinn-Phong, shininess; <= 0 derives it from the
 *                   roughness) | hardSpec (one smooth threshold on the Blinn-Phong lobe: a crisp highlight, the lit and
 *                   shadowed diffuse are not touched);
 *  - specScale    : scales the specular (analytic + env).
 * There is deliberately no colour ramp or band-count mode.
 *
 * The top-level properties form the default record (all materials). `materials` is a list of overrides
 * `{ materialId, ...any record field }`; a material without an override uses the default record. Material ids come
 * from the optional `materialId` input (StyleAovs.materialId: raw id in g) or, when it is not connected, from the
 * V-buffer hit.
 *
 * Shadows are not computed here: connect a visibility texture (r = visibility of one light, e.g.
 * DeferredLighting.visibility or a visibility pass) to `visibility`; it is applied to the light given by `shadowLight`
 * (-1 = the CascadedShadowMap light from the graph dictionary if present, else the first directional light).
 *
 * Identity: styleMix = 0 gives DeferredLighting's LambertGGX colour (same terms, same visibility; equal up to fp32 rounding
 * differences of the separately compiled shaders); so does the
 * default record (lambert, hemiMix 0, flatMix 0, ggx, specScale 1) at any styleMix in {0, 1}.
 *
 * Inputs : vbuffer, viewW (optional), visibility (optional), materialId (optional).
 * Outputs: color, diffuse (optional), specular (optional).
 */

import {
    validateSkyReceiver,
    reflectSkyClip,
    bindSkyClip,
    readSkySampling,
    readSkyControl,
    validateSkyControl,
    type SkyControl,
    type SkySamplingProperties,
    DirectionalOcclusion,
    bindEnvironment,
    environmentSampler,
    readEnvironment,
    readEnvironmentImportance,
    reflectEnvironment,
    reflectEnvironmentImportance,
    skySamplingModeOf,
    validateEnvironment,
    validateEnvironmentImportance,
    skyEnvironmentSources,
} from "../RasterLighting/EnvironmentInputs.js";
import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
import {
    Buffer,
    ComputePass,
    FieldFlags,
    FieldType,
    LightType,
    MemoryType,
    SAMPLE_GENERATOR_UNIFORM,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    registerRenderPass,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { getCascadedShadowMapSourceInfo, kCascadeDataBytes, kCascadeDataField } from "../RasterLighting/CascadedShadowMap.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { dummyTexture, parseColour } from "./StyleCommon.js";

const kShaderFile = "RenderPasses/Stylize/StyleShade.cs.slang";

export const kStyleShadeDiffuseModels = ["lambert", "wrap", "halfLambert", "minnaert"] as const;
export const kStyleShadeSpecModels = ["ggx", "blinn", "hardSpec"] as const;
/** Max. number of per-material overrides. */
export const kStyleShadeMaxOverrides = 64;
const kRecordFloats = 20;

export interface StyleRecord {
    diffuseModel: string;
    wrap: number;
    minnaertK: number;
    specModel: string;
    skyColor: number[] | string;
    groundColor: number[] | string;
    hemiMix: number;
    flatMix: number;
    shininess: number;
    hardThreshold: number;
    hardSoftness: number;
    specScale: number;
}

export const kDefaultStyleRecord: StyleRecord = {
    diffuseModel: "lambert",
    wrap: 0.5,
    minnaertK: 1.2,
    specModel: "ggx",
    skyColor: [0.6, 0.7, 0.9],
    groundColor: [0.25, 0.2, 0.15],
    hemiMix: 0,
    flatMix: 0,
    shininess: 0,
    hardThreshold: 0.5,
    hardSoftness: 0.05,
    specScale: 1,
};
const kRecordKeys = Object.keys(kDefaultStyleRecord) as (keyof StyleRecord)[];

function index(name: string, v: unknown, names: readonly string[]): number {
    const i = typeof v === "number" ? Math.round(v) : names.indexOf(String(v));
    if (i < 0 || i >= names.length) throw new Error(`StyleShade: ${name} must be one of ${names.join("|")} (got ${String(v)})`);
    return i;
}

/** Packs a record into kRecordFloats floats (layout documented in StyleShade.cs.slang). */
export function packStyleRecord(r: StyleRecord, materialId: number): number[] {
    const sky = parseColour(r.skyColor), ground = parseColour(r.groundColor);
    return [
        index("diffuseModel", r.diffuseModel, kStyleShadeDiffuseModels), Number(r.wrap), Number(r.minnaertK), index("specModel", r.specModel, kStyleShadeSpecModels),
        sky[0], sky[1], sky[2], Number(r.hemiMix),
        ground[0], ground[1], ground[2], Number(r.flatMix),
        Number(r.shininess), Number(r.hardThreshold), Number(r.hardSoftness), Number(r.specScale),
        materialId, 0, 0, 0,
    ];
}

/** Rejects ramp / band properties: this pass has no colour-ramp or band-count mode. */
function assertNoRamp(keys: Iterable<string>, where: string): void {
    for (const k of keys) if (/^(ramp|band)/i.test(k)) throw new Error(`StyleShade: '${k}' (${where}) is not supported; StyleShade has no ramp/band mode`);
}

export class StyleShade extends RenderPass {
    private skySampling: SkySamplingProperties = { skySpecularSamples: 256, skySpecularSeed: 0 };
    private requirePrefiltered = false;
    private cubeSampler?: ReturnType<typeof environmentSampler>;
    private rec: StyleRecord = { ...kDefaultStyleRecord };
    private overrides: ({ materialId: number } & Partial<StyleRecord>)[] = [];
    private styleMix = 1;
    private shadowLight = -1;
    private envLighting = true;
    private analyticLights = true;
    private emissive = true;
    private envBackground = true;
    private envSpecularOcclusion: SkyControl = "On";

    private pass: ComputePass | null = null;
    private passKey = "";
    private styleBuffer: Buffer | null = null;
    private styleKey = "";

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    /** Validates the whole update before applying any of it; unknown keys or invalid values throw and keep previous state. */
    override setProperties(props: Properties): void {
        assertNoRamp([...props.entries()].map(([k]) => k), "property");
        const reader = new PropertyReader("StyleShade", props);
        const nextRec: StyleRecord = {
            ...this.rec,
            skyColor: Array.isArray(this.rec.skyColor) ? [...this.rec.skyColor] : this.rec.skyColor,
            groundColor: Array.isArray(this.rec.groundColor) ? [...this.rec.groundColor] : this.rec.groundColor,
        };
        for (const k of kRecordKeys) {
            (nextRec as unknown as Record<string, unknown>)[k] = reader.structured(
                k,
                nextRec[k],
                (value) => (Array.isArray(value) ? [...value] : value) as StyleRecord[typeof k],
            );
        }
        const styleMix = reader.number("styleMix", this.styleMix, -Infinity, Infinity);
        const shadowLight = reader.number("shadowLight", this.shadowLight, -Infinity, Infinity);
        if (props.has("skyLighting") && props.has("envLighting"))
            throw new RuntimeError("StyleShade: specify skyLighting or the historical envLighting key.");
        const enabled = reader.boolean("envLighting", this.envLighting);
        const skyLighting = reader.structured("skyLighting", enabled ? "SkyVisibility" : "Off", value => {
            if (value !== "SkyVisibility" && value !== "Off") throw new RuntimeError("expected SkyVisibility or Off");
            return value;
        });
        const envLighting = skyLighting === "SkyVisibility";
        const analyticLights = reader.boolean("analyticLights", this.analyticLights);
        const emissive = reader.boolean("emissive", this.emissive);
        const envBackground = reader.boolean("envBackground", this.envBackground);
        const nextOverrides = reader.structured<({ materialId: number } & Partial<StyleRecord>)[]>(
            "materials",
            this.overrides,
            (value) => {
                if (!Array.isArray(value)) throw new Error("materials must be a list of { materialId, ...style }");
                if (value.length > kStyleShadeMaxOverrides) {
                    throw new Error(`at most ${kStyleShadeMaxOverrides} material overrides`);
                }
                const parsed: ({ materialId: number } & Partial<StyleRecord>)[] = [];
                for (const m of value) {
                    if (!m || typeof m !== "object" || Array.isArray(m) || typeof (m as Record<string, unknown>)["materialId"] !== "number") {
                        throw new Error("every materials entry needs a numeric materialId");
                    }
                    assertNoRamp(Object.keys(m), "materials entry");
                    for (const k of Object.keys(m)) {
                        if (k !== "materialId" && !(kRecordKeys as string[]).includes(k)) {
                            throw new Error(`unknown style field '${k}'`);
                        }
                    }
                    parsed.push({ ...(m as Record<string, unknown>) } as unknown as { materialId: number });
                }
                return parsed;
            },
        );
        reader.enumeration("directionalOcclusion", DirectionalOcclusion.BentNormal, DirectionalOcclusion);
        const requirePrefiltered = reader.boolean("requirePrefiltered", this.requirePrefiltered);
        const skySampling = readSkySampling(reader, this.skySampling);
        const envSpecularOcclusion = readSkyControl("StyleShade", reader, props, this.envSpecularOcclusion);
        reader.rejectUnknown();
        if (skySamplingModeOf(skySampling) !== skySamplingModeOf(this.skySampling)) this.requestRecompile();
        this.skySampling = skySampling;
        packStyleRecord(nextRec, -1); // validates the enums and colours before mutating
        for (const o of nextOverrides) packStyleRecord({ ...nextRec, ...o }, o.materialId);
        if (requirePrefiltered !== this.requirePrefiltered || envLighting !== this.envLighting) this.requestRecompile();
        this.requirePrefiltered = requirePrefiltered;
        this.rec = nextRec;
        this.overrides = nextOverrides;
        this.styleMix = styleMix;
        this.shadowLight = shadowLight;
        this.envLighting = envLighting;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.envBackground = envBackground;
        if (envSpecularOcclusion !== this.envSpecularOcclusion) this.requestRecompile();
        this.envSpecularOcclusion = envSpecularOcclusion;
    }

    override getProperties(): Properties {
        return new Properties({
            ...this.skySampling,
            requirePrefiltered: this.requirePrefiltered,
            ...(this.rec as unknown as Record<string, PropertyValue>),
            materials: this.overrides.map((o) => ({ ...o })) as unknown as PropertyValue[],
            styleMix: this.styleMix,
            shadowLight: this.shadowLight,
            skyLighting: this.envLighting ? "SkyVisibility" : "Off",
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            envBackground: this.envBackground,
            ...(this.envSpecularOcclusion === "Off" && { envSpecularOcclusion: "Off" }),
        });
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Style mix", this.styleMix, 0, 1, 0.01, (v) => (this.styleMix = v));
        ui.dropdown("Diffuse", [...kStyleShadeDiffuseModels], String(this.rec.diffuseModel), (v) => (this.rec.diffuseModel = v));
        ui.slider("Wrap", this.rec.wrap, 0, 1, 0.01, (v) => (this.rec.wrap = v));
        ui.slider("Minnaert k", this.rec.minnaertK, 0.5, 3, 0.01, (v) => (this.rec.minnaertK = v));
        ui.slider("Hemisphere mix", this.rec.hemiMix, 0, 1, 0.01, (v) => (this.rec.hemiMix = v));
        ui.slider("Flat albedo mix", this.rec.flatMix, 0, 1, 0.01, (v) => (this.rec.flatMix = v));
        ui.dropdown("Specular", [...kStyleShadeSpecModels], String(this.rec.specModel), (v) => (this.rec.specModel = v));
        ui.slider("Shininess (0 = from roughness)", this.rec.shininess, 0, 512, 1, (v) => (this.rec.shininess = v));
        ui.slider("Hard spec threshold", this.rec.hardThreshold, 0, 1, 0.01, (v) => (this.rec.hardThreshold = v));
        ui.slider("Hard spec softness", this.rec.hardSoftness, 0, 0.5, 0.005, (v) => (this.rec.hardSoftness = v));
        ui.slider("Specular scale", this.rec.specScale, 0, 4, 0.01, (v) => (this.rec.specScale = v));
    }

    override validateGraph(name: string): void {
        validateSkyControl("StyleShade", name, this.envSpecularOcclusion);
    }

    override compile(_ctx: RenderContext, data: CompileData): void {
        const connCascade = data.connectedResources?.getField(kCascadeDataField);
        if (connCascade && (connCascade.type_ !== FieldType.RawBuffer || connCascade.width < kCascadeDataBytes)) {
            throw new RuntimeError(
                `StyleShade: input '${kCascadeDataField}' must be a RawBuffer (>= ${kCascadeDataBytes} B from CascadedShadowMap), got ${FieldType[connCascade.type_]} (${connCascade.width} B).`,
            );
        }
        validateSkyReceiver("StyleShade", data, this.scene, this.envLighting);
        validateEnvironment("StyleShade", data, this.device, this.requirePrefiltered);
        validateEnvironmentImportance("StyleShade", data, skySamplingModeOf(this.skySampling));
        if (this.requirePrefiltered && this.envLighting && !data.connectedResources?.getField("skyIndirect"))
            throw new RuntimeError("StyleShade: the prefiltered SkyVisibility diffuse profile requires skyIndirect.");
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        reflectSkyClip(r);
        reflectEnvironment(r, compileData, this.device, this.requirePrefiltered);
        reflectEnvironmentImportance(r, skySamplingModeOf(this.skySampling));
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("visibility", "Visibility of the shadowed light (r)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kCascadeDataField, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("materialId", "StyleAovs.materialId (raw material id in g)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("skyIndirect", "SkyVisibility.skyIndirect (.rgb = irradianceVisible + bounce, .a = visibility)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(this.requirePrefiltered && this.envLighting ? FieldFlags.None : FieldFlags.Optional);
        const out = (name: string, desc: string, optional: boolean) => {
            const f = r.addOutput(name, desc).texture2D(w, h).format(ResourceFormat.RGBA32Float)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
            if (optional) f.flags(FieldFlags.Optional);
        };
        out("color", "Re-shaded direct radiance", false);
        out("diffuse", "Diffuse radiance (analytic + ambient)", true);
        out("specular", "Specular radiance (analytic + env)", true);
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
    }

    private updateStyles(): number {
        const data = [packStyleRecord(this.rec, -1), ...this.overrides.map((o) => packStyleRecord({ ...this.rec, ...o }, o.materialId))].flat();
        const key = data.join(",");
        const bytes = (kStyleShadeMaxOverrides + 1) * kRecordFloats * 4;
        this.styleBuffer ??= new Buffer(this.device, {
            size: bytes, structSize: 16, bindFlags: ResourceBindFlags.ShaderResource, memoryType: MemoryType.DeviceLocal, name: "StyleShade::styles",
        });
        if (key !== this.styleKey) {
            const f = new Float32Array(bytes / 4);
            f.set(data);
            this.styleBuffer.setBlob(f);
            this.styleKey = key;
        }
        return data.length / kRecordFloats;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const color = rd.getTexture("color")!;
        if (!this.scene) {
            ctx.clearTexture(color, [0, 0, 0, 0]);
            return;
        }
        const scene = this.scene;
        const envPair = readEnvironment("StyleShade", rd, this.device, this.requirePrefiltered);
        const envImportance = readEnvironmentImportance("StyleShade", rd, skySamplingModeOf(this.skySampling), envPair);
        const useEnv = this.envLighting && (envPair?.active ?? scene.useEnvLight);
        const viewW = rd.getTexture("viewW"), vis = rd.getTexture("visibility"), mat = rd.getTexture("materialId");
        const skyIndirect = rd.getTexture("skyIndirect");
        if (this.requirePrefiltered && this.envLighting && !skyIndirect)
            throw new RuntimeError("StyleShade: skyIndirect is missing from the prefiltered SkyVisibility diffuse profile.");
        const skySource = skyIndirect && skyEnvironmentSources(rd).get(skyIndirect);
        if (skyIndirect && (skySource?.cube !== envPair?.cube || skySource?.sh !== envPair?.sh))
            throw new RuntimeError("StyleShade: skyIndirect and environment lighting must use the same source.");
        const useSkyIndirect = useEnv && skyIndirect !== undefined;
        const clip = rd.getBuffer("clipBuffer");
        const vbuffer = rd.getTexture("vbuffer")!;
        const diff = rd.getTexture("diffuse"), spec = rd.getTexture("specular");
        const cascadeBuf = rd.getBuffer(kCascadeDataField);
        if (cascadeBuf && cascadeBuf.size < kCascadeDataBytes) {
            throw new RuntimeError(
                `StyleShade: input '${kCascadeDataField}' must be at least ${kCascadeDataBytes} bytes, got ${cascadeBuf.size}.`,
            );
        }
        const useCsmBuffer = this.shadowLight < 0 && !!cascadeBuf;
        const defines = scene.getSceneDefines().addAll({
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: useEnv ? 1 : 0,
            USE_ENV_BACKGROUND: this.envBackground && (envPair?.active ?? scene.useEnvBackground) ? 1 : 0,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            ...(clip && { INSTANCE_CLIP: 1 }),
            SAMPLED_SKY_GGX: useEnv ? 1 : 0,
            ...(useCsmBuffer && { USE_CSM_BUFFER: 1 }),
            // V4: primary-hit sky visibility + one-bounce indirect irradiance arrive over the SkyVisibility.skyIndirect edge.
            ...(useSkyIndirect && { SKY_INDIRECT_INPUT: 1 }),
            HAS_FINITE_EMITTERS: scene.activeLights.some((light) => light.type >= LightType.Distant) ? 1 : 0,
            ADJUST_VBUFFER_SHADING_NORMALS: getVBufferNormalPolicy(rd, vbuffer) ? 1 : 0,
            SAMPLE_GENERATOR_TYPE: SAMPLE_GENERATOR_UNIFORM,
            BRDF_MODEL: 1, // the reference model is DeferredLighting's LambertGGX (also for the sky rays' secondary hits)
            is_valid_gViewW: viewW ? 1 : 0,
            is_valid_gVisibility: vis ? 1 : 0,
            is_valid_gMaterialId: mat ? 1 : 0,
            is_valid_gDiffuse: diff ? 1 : 0,
            is_valid_gSpecular: spec ? 1 : 0,
        });
        const useEnvImportance = useEnv && Boolean(envPair) && envImportance !== undefined;
        if (envPair) defines.add("ENV_PREFILTERED_INPUT", 1);
        if (useEnvImportance) defines.add("SKY_IMPORTANCE_MIS", 1);
        if (useEnv && !envPair) defines.add("LEGACY_TEXTURED_SH", 1);
        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }
        const records = this.updateStyles();

        let shadowLight = this.shadowLight;
        if (shadowLight < 0) {
            const fallback = scene.activeLights.findIndex((l) => l.type === LightType.Directional);
            const csmInfo = useCsmBuffer ? getCascadedShadowMapSourceInfo(rd, cascadeBuf!) : undefined;
            shadowLight = csmInfo?.active && csmInfo.lightIndex >= 0 ? csmInfo.lightIndex : fallback;
        }

        const root = this.pass.getRootVar();
        bindSkyClip(root, clip);
        scene.bindShaderData(root);
        const cb = root["CB"]!;
        cb["gSkySpecularSamples"] = this.skySampling.skySpecularSamples;
        cb["gSkySpecularSeed"] = this.skySampling.skySpecularSeed;
        cb["gSkyUnitVisibility"] = this.envSpecularOcclusion === "Off" ? 1 : 0;
        cb["gFrameDim"] = [color.width, color.height];
        cb["gShadowLightIndex"] = vis ? shadowLight : -1;
        cb["gRecordCount"] = records;
        cb["gStyleMix"] = Math.min(Math.max(this.styleMix, 0), 1);
        const env = scene.getEnvMap();
        cb["gEnvSpecLodScale"] = envPair ? envPair.cube.mipCount - 1 : (env?.texture.mipCount ?? 1) - 1;
        if (useEnv && envPair) root["gEnvSH"] = envPair.sh;
        if (envPair) bindEnvironment(root, envPair, this.cubeSampler ??= environmentSampler(this.device));
        if (useEnvImportance) root["gEnvImportance"] = envImportance!;
        if (useSkyIndirect) root["gSkyIndirect"] = skyIndirect!;
        if (useCsmBuffer) root["gCascadeData"] = cascadeBuf!;
        root["gStyles"] = this.styleBuffer!;
        root["gVBuffer"] = vbuffer;
        root["gViewW"] = viewW ?? dummyTexture(this.device, "ss:viewW");
        root["gVisibility"] = vis ?? dummyTexture(this.device, "ss:vis");
        root["gMaterialId"] = mat ?? dummyTexture(this.device, "ss:mat");
        root["gOutputColor"] = color;
        root["gDiffuse"] = diff ?? dummyTexture(this.device, "ss:outDiff");
        root["gSpecular"] = spec ?? dummyTexture(this.device, "ss:outSpec");
        this.pass.execute(ctx, color.width, color.height);
    }
}

registerRenderPass("StyleShade", (device, props) => new StyleShade(device, props), {
    desc: "Deferred re-shading with a per-material style table (wrap, half-Lambert, Minnaert, hemisphere ambient, flat albedo, Blinn / hard specular)",
});
