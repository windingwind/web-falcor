/**
 * WebFalcor forward alpha-blended render-graph pass (render-fix step 11, I10 BLEND; A189 winding, two-sided & skyLighting).
 *
 * Sits after lighting / glass refraction (`L.color` or `Glass.dst` -> `Blend.color`, `GB.depth` -> `Blend.depth`,
 * `Blend.dst` -> `T.src`; optional `SkyVis.skyIndirect`, `CSM.shadowMap`, and `CSM.cascadeData` edges).
 * - Scenes without effective glTF alphaMode BLEND materials: copies `color` to `dst` directly (byte-identical, zero shader cost).
 * - Scenes with BLEND materials: copies `color` to `dst`, then rasterizes alpha-blended mesh instances sorted
 *   back-to-front by world-space AABB center using vertex-pulled exact geometric face normals (`gScene.getFaceNormalW`),
 *   depth-tested (`LessEqual`, no depth write) against `depth`, with straight-alpha hardware blending
 *   (`alpha * src + (1 - alpha) * dst`, matching Cycles' Mix(Transparent, Principled, alpha)).
 * - `skyLighting` explicitly selects the environment lighting model (`"SH"` | `"SkyVisibility"` | `"Off"`, default `"SH"`):
 *   SkyVisibility evaluates lighting at each fragment. Only the historical LegacySkyIndirect control reads the opaque skyIndirect input.
 * - When `twoSidedSort` is enabled (default), each BLEND draw composites geometric back faces (`!sd.frontFacing`) before
 *   geometric front faces (`sd.frontFacing`), preventing underside triangles later in the index buffer from overwriting
 *   closer front surfaces on closed/bowl meshes.
 */
import {
    BlendFunc,
    BlendOp,
    BlendState,
    BlendStateDesc,
    ComparisonFunc,
    CullMode,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    FieldFlags,
    GraphicsState,
    InputClass,
    ParameterBlock,
    Properties,
    RasterizerState,
    RasterizerStateDesc,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    SAMPLE_GENERATOR_UNIFORM,
    RuntimeError,
    ShaderType,
    Topology,
    Vao,
    VertexBufferLayout,
    VertexLayout,
    makeRootVar,
    mergeWgslBindings,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type ShaderVar,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { kCascadeDataBytes, kCascadeDataField } from "./CascadedShadowMap.js";
import { kOpaqueRasterDepth } from "../GBuffer/GBufferProperties.js";
import { mipPyramidLevels } from "./SceneColorPyramid.js";
import {
    validateHistoricalControl,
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
    skyEnvironmentSources,
    skySamplingModeOf,
    validateEnvironment,
    validateEnvironmentImportance,
} from "./EnvironmentInputs.js";

const kShaderFile = "RenderPasses/RasterLighting/ForwardAlphaBlend.3d.slang";

type ShadowMode = "None" | "ShadowMap" | "RayTraced";
const kShadowModes: readonly ShadowMode[] = ["None", "ShadowMap", "RayTraced"];

type SkyLightingMode = "SH" | "SkyVisibility" | "LegacySkyIndirect" | "Off";
const kSkyLightingModes: readonly SkyLightingMode[] = ["SH", "SkyVisibility", "LegacySkyIndirect", "Off"];


export class ForwardAlphaBlend extends RenderPass {
    private shadowMode: ShadowMode = "ShadowMap";
    /** Pass-wide Cycles geometry cutoff in [0, 1]. Cycles authors it per object. */
    private shadowTerminatorGeometryOffset = 0.1;
    /** Pass-wide diffuse shading offset in [0, 0.99]. Cycles authors its closure-side offset per object. */
    private shadowTerminatorShadingOffset = 0;
    private useAnalyticLights = true;
    private skyGridSize = 4;
    private skySampling: SkySamplingProperties = { skySpecularSamples: 256, skySpecularSeed: 0 };
    private requirePrefiltered = false;
    private cubeSampler?: ReturnType<typeof environmentSampler>;
    private skyLighting: SkyLightingMode = "SH";
    private twoSidedSort = true;
    private adjustShadingNormals = true;
    private envSpecularOcclusion: SkyControl = "On";
    private depthBias = 0.002;
    private normalBias = 1.5;
    private pcfRadius = 1;
    private slabThickness = 0.05;

    private vars: ParameterBlock | null = null;
    private root: ShaderVar | null = null;
    private stateAll: GraphicsState | null = null;
    private stateBack: GraphicsState | null = null;
    private stateFront: GraphicsState | null = null;
    private pipelineLayout: GPUPipelineLayout | null = null;
    private programKey = "";
    private pullVao: Vao | null = null;

    constructor(device: Device, props: Properties = new Properties(), private readonly includeTransmission = false) {
        super(device);
        if (includeTransmission) {
            this.shadowMode = "None";
            this.skyLighting = "Off";
        }
        this.setProperties(props);
    }

    private get passName(): string { return this.includeTransmission ? "ForwardTranslucency" : "ForwardAlphaBlend"; }

    /** Validates the whole update atomically; unknown keys or invalid values throw without mutating state. */
    override setProperties(props: Properties): void {
        if (props.has("skyLighting") && props.has("useEnvLight")) {
            throw new RuntimeError("ForwardAlphaBlend: specify 'skyLighting' or the legacy 'useEnvLight' boolean, not both");
        }
        const reader = new PropertyReader(this.passName, props);
        const shadowTerminatorGeometryOffset = reader.number("shadowTerminatorGeometryOffset", this.shadowTerminatorGeometryOffset, 0, 1);
        const shadowTerminatorShadingOffset = reader.number("shadowTerminatorShadingOffset", this.shadowTerminatorShadingOffset, 0, 0.99);
        const shadowMode = reader.structured<ShadowMode>("shadowMode", this.shadowMode, (value) => {
            if (typeof value !== "string" || !(kShadowModes as readonly string[]).includes(value)) {
                throw new Error(`unknown shadowMode '${String(value)}' (${kShadowModes.join(", ")})`);
            }
            return value as ShadowMode;
        });
        const useAnalyticLights = reader.boolean("useAnalyticLights", this.useAnalyticLights);
        const fallbackSky: SkyLightingMode = !this.includeTransmission && props.has("useEnvLight")
            ? reader.boolean("useEnvLight", this.skyLighting !== "Off")
                ? "SH"
                : "Off"
            : this.skyLighting;
        const skyLighting = reader.structured<SkyLightingMode>("skyLighting", fallbackSky, (value) => {
            if (typeof value !== "string" || !(kSkyLightingModes as readonly string[]).includes(value)) {
                throw new Error(`unknown skyLighting '${String(value)}' (${kSkyLightingModes.join(", ")})`);
            }
            if (this.includeTransmission && value === "LegacySkyIndirect") {
                throw new Error("ForwardTranslucency does not support 'LegacySkyIndirect'; select 'SkyVisibility', 'SH' (with EnvPrefilterPass), or 'Off'.");
            }
            return value as SkyLightingMode;
        });
        const twoSidedSort = reader.boolean("twoSidedSort", this.twoSidedSort);
        const adjustShadingNormals = reader.boolean("adjustShadingNormals", this.adjustShadingNormals);
        reader.number("envSpecularOcclusionMaxRoughness", 1, 0, 1);
        reader.boolean("envSpecularOcclusionFade", false);
        const depthBias = reader.number("depthBias", this.depthBias, -Infinity, Infinity);
        const normalBias = reader.number("normalBias", this.normalBias, -Infinity, Infinity);
        const pcfRadius = reader.integer("pcfRadius", this.pcfRadius, 0, 16);
        const slabThickness = this.includeTransmission ? reader.number("slabThickness", this.slabThickness, 0, 1e6) : this.slabThickness;
        const importedDirection = reader.enumeration("directionalOcclusion", DirectionalOcclusion.BentNormal, DirectionalOcclusion);
        const skyGridSize = reader.integer("skyGridSize", this.skyGridSize, 1, 32);
        const requirePrefiltered = reader.boolean("requirePrefiltered", this.requirePrefiltered);
        const skySampling = readSkySampling(reader, this.skySampling);
        const envSpecularOcclusion = readSkyControl(this.passName, reader, props, this.envSpecularOcclusion);
        reader.rejectUnknown();
        if (skySamplingModeOf(skySampling) !== skySamplingModeOf(this.skySampling)) this.requestRecompile();
        this.skySampling = skySampling;
        if (requirePrefiltered !== this.requirePrefiltered) this.requestRecompile();
        this.skyGridSize = skyGridSize;
        this.requirePrefiltered = requirePrefiltered;
        const nextSkyLighting = !this.includeTransmission && skyLighting === "SkyVisibility" && importedDirection === DirectionalOcclusion.Legacy ? "LegacySkyIndirect" : skyLighting;
        const skyModeChanged = this.skyLighting !== nextSkyLighting;
        const shadowModeChanged = this.shadowMode !== shadowMode;
        this.shadowMode = shadowMode;
        this.shadowTerminatorGeometryOffset = shadowTerminatorGeometryOffset;
        this.shadowTerminatorShadingOffset = shadowTerminatorShadingOffset;
        this.useAnalyticLights = useAnalyticLights;
        this.skyLighting = nextSkyLighting;
        this.twoSidedSort = twoSidedSort;
        this.adjustShadingNormals = adjustShadingNormals;
        if (envSpecularOcclusion !== this.envSpecularOcclusion) this.requestRecompile();
        this.envSpecularOcclusion = envSpecularOcclusion;
        this.depthBias = depthBias;
        this.normalBias = normalBias;
        this.pcfRadius = pcfRadius;
        this.slabThickness = slabThickness;
        if (skyModeChanged || shadowModeChanged) this.requestRecompile();
    }

    override validateGraph(name: string): void {
        if (this.includeTransmission) return;
        validateSkyControl("ForwardAlphaBlend", name, this.envSpecularOcclusion);
        if (this.skyLighting === "LegacySkyIndirect") validateHistoricalControl("ForwardAlphaBlend", name, "skyLighting LegacySkyIndirect");
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        if (this.includeTransmission) {
            const color = compileData.connectedResources?.getField("color");
            const [w, h] = compileData.defaultTexDims;
            if (!color || color.mipCount !== mipPyramidLevels(w, h)) {
                throw new Error("ForwardTranslucency: color must provide the full opaque scene mip pyramid.");
            }
            const depth = compileData.connectedResources?.getField("depth");
            if (depth?.semantic_ !== kOpaqueRasterDepth) {
                throw new Error("ForwardTranslucency: connect opaque-only raster depth. Set GBufferRaster alphaBlendPolicy and transmissionPolicy to 'Exclude'. RT and untagged depth inputs are unsupported.");
            }
            validateEnvironment("ForwardTranslucency", compileData, this.device, this.requirePrefiltered);
            validateEnvironmentImportance("ForwardTranslucency", compileData, skySamplingModeOf(this.skySampling));
            if (this.shadowMode === "ShadowMap" && !compileData.connectedResources?.getField("shadowMap")) {
                throw new RuntimeError(
                    "ForwardTranslucency: shadowMode 'ShadowMap' requires a connected 'shadowMap' edge (from CascadedShadowMap); connect CSM.shadowMap (and CSM.cascadeData) or set shadowMode to 'RayTraced' or 'None'.",
                );
            }
            if (this.shadowMode === "ShadowMap" && !compileData.connectedResources?.getField(kCascadeDataField)) {
                throw new Error("ForwardTranslucency: ShadowMap requires the cascadeData edge alongside shadowMap.");
            }
            if (this.skyLighting === "SH" && !compileData.connectedResources?.getField("envIrradianceSH")) {
                throw new RuntimeError(
                    "ForwardTranslucency: skyLighting 'SH' requires connected 'envPrefiltered' and 'envIrradianceSH' edges (from EnvPrefilterPass); connect EnvPrefilterPass or set skyLighting to 'SkyVisibility' or 'Off'.",
                );
            }
            if (this.skyLighting === "SkyVisibility" && !compileData.connectedResources?.getField("skyIndirect")) {
                throw new Error(
                    "ForwardTranslucency: skyLighting 'SkyVisibility' requires a connected 'skyIndirect' edge (from SkyVisibility); connect SkyVis.skyIndirect -> Translucency.skyIndirect or set skyLighting to 'Off'.",
                );
            }
            return;
        }

        validateSkyReceiver("ForwardAlphaBlend", compileData, this.scene, this.skyLighting !== "Off");
        validateEnvironment("ForwardAlphaBlend", compileData, this.device, this.requirePrefiltered);
        validateEnvironmentImportance("ForwardAlphaBlend", compileData, skySamplingModeOf(this.skySampling));
        if (this.shadowMode === "ShadowMap" && !compileData.connectedResources?.getField("shadowMap")) {
            throw new RuntimeError(
                "ForwardAlphaBlend: shadowMode 'ShadowMap' requires a connected 'shadowMap' edge (from CascadedShadowMap); connect CSM.shadowMap (and CSM.cascadeData) or set shadowMode to 'RayTraced' or 'None'.",
            );
        }
        if (this.skyLighting !== "LegacySkyIndirect" && compileData.connectedResources?.getField("skyIndirect"))
            throw new RuntimeError("ForwardAlphaBlend: disconnect skyIndirect for fragment-local sky lighting.");
        if (this.skyLighting === "LegacySkyIndirect" && !compileData.connectedResources?.getField("skyIndirect")) {
            throw new RuntimeError(
                "ForwardAlphaBlend: skyLighting 'LegacySkyIndirect' requires a connected 'skyIndirect' edge (from SkyVisibility); connect SkyVis.skyIndirect -> Blend.skyIndirect or set skyLighting to 'SH' or 'Off'.",
            );
        }
    }

    override getProperties(): Properties {
        return new Properties({
            shadowMode: this.shadowMode,
            ...(this.shadowTerminatorGeometryOffset !== 0.1 ? { shadowTerminatorGeometryOffset: this.shadowTerminatorGeometryOffset } : {}),
            ...(this.shadowTerminatorShadingOffset !== 0 ? { shadowTerminatorShadingOffset: this.shadowTerminatorShadingOffset } : {}),
            useAnalyticLights: this.useAnalyticLights,
            skyLighting: this.skyLighting,
            ...this.skySampling,
            skyGridSize: this.skyGridSize,
            requirePrefiltered: this.requirePrefiltered,
            twoSidedSort: this.twoSidedSort,
            adjustShadingNormals: this.adjustShadingNormals,
            ...(this.envSpecularOcclusion === "Off" && { envSpecularOcclusion: "Off" }),
            depthBias: this.depthBias,
            normalBias: this.normalBias,
            pcfRadius: this.pcfRadius,
            ...(this.includeTransmission ? { slabThickness: this.slabThickness } : {}),
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        reflectSkyClip(r);
        reflectEnvironment(r, compileData, this.device, this.requirePrefiltered);
        reflectEnvironmentImportance(r, skySamplingModeOf(this.skySampling));
        const [w, h] = compileData.defaultTexDims;
        const color = r.addInput("color", this.includeTransmission ? "Opaque scene radiance mip pyramid" : "Lit opaque/glass scene radiance")
            .bindFlags(ResourceBindFlags.ShaderResource);
        const depth = r.addInput("depth", "Opaque scene depth buffer (D32Float)").bindFlags(ResourceBindFlags.DepthStencil);
        if (this.includeTransmission) {
            color.texture2D(w, h, 1, mipPyramidLevels(w, h)).format(ResourceFormat.RGBA32Float);
            depth.texture2D(w, h).format(ResourceFormat.D32Float);
        }
        r.addInput("skyIndirect", "SkyVisibility.skyIndirect (RGBA32Float: .rgb = irradianceVisible + bounce, .a = visibility)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("shadowMap", "CascadedShadowMap.shadowMap").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kCascadeDataField, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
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
        r.addOutput("dst", "Scene radiance with alpha-blended surfaces composited")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource);
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.vars = null;
        this.root = null;
        this.stateAll = null;
        this.stateBack = null;
        this.stateFront = null;
        this.pipelineLayout = null;
        this.programKey = "";
        this.pullVao = null;
    }

    /** Vertex-pulling layout: only the per-instance draw-ID stream (geometry + triangleIndex come from scene buffers). */
    private getPullVao(): Vao {
        if (this.pullVao) return this.pullVao;
        const vertexLayout = new VertexLayout();
        const ib = new VertexBufferLayout();
        ib.addElement("DRAW_ID", 0, ResourceFormat.R32Uint, 1, 0);
        ib.stride = 4;
        ib.setInputClass(InputClass.PerInstanceData, 1);
        vertexLayout.addBufferLayout(0, ib);
        this.pullVao = new Vao(Topology.TriangleList, vertexLayout, [this.scene!.getMeshDrawData().drawIDBuffer]);
        return this.pullVao;
    }

    private makeGraphicsState(
        vs: ReturnType<ReturnType<typeof this.device.programManager.createProgram>["getActiveVersion"]>["getKernel"] extends (...a: never[]) => infer K ? K : never,
        ps: typeof vs,
    ): GraphicsState {
        const state = new GraphicsState(this.device).setKernels(vs, ps);
        state.setVao(this.getPullVao());
        state.setRasterizerState(RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.None)));
        state.setDepthStencilState(
            DepthStencilState.create(
                new DepthStencilStateDesc()
                    .setDepthEnabled(true)
                    .setDepthWriteMask(false)
                    .setDepthFunc(ComparisonFunc.LessEqual),
            ),
        );
        state.setBlendState(
            BlendState.create(
                new BlendStateDesc()
                    .setRtBlend(0, true)
                    .setRtParams(0, BlendOp.Add, BlendOp.Add, BlendFunc.SrcAlpha, BlendFunc.OneMinusSrcAlpha, BlendFunc.One, BlendFunc.OneMinusSrcAlpha),
            ),
        );
        return state;
    }

    private ensureProgram(effectiveShadowMode: number, rtLightVis: boolean, skyLightingMode: number, envSpecOcc: boolean, prefiltered: boolean, clip: boolean, useMis: boolean): void {
        const useAnalytic = this.useAnalyticLights && this.scene!.useAnalyticLights;
        const hasEnv = this.includeTransmission && (prefiltered || this.scene!.getEnvMap() !== null);
        const scene = this.scene!;
        const defines = scene.getSceneDefines();
        const key = `${defines.key()}|${this.includeTransmission ? 1 : 0}|${hasEnv ? 1 : 0}|${useMis ? 1 : 0}|${this.envSpecularOcclusion}|${this.skyGridSize}|${prefiltered}|${clip}|${effectiveShadowMode}|${rtLightVis ? 1 : 0}|${useAnalytic ? 1 : 0}|${skyLightingMode}|${envSpecOcc ? 1 : 0}|${this.adjustShadingNormals ? 1 : 0}|${this.shadowTerminatorGeometryOffset}|${this.shadowTerminatorShadingOffset}`;
        if (this.vars && this.programKey === key) return;
        if (clip) defines.add("INSTANCE_CLIP", 1);
        defines.add("SHADOW_MODE", effectiveShadowMode);
        if (this.includeTransmission) {
            defines.add("FORWARD_TRANSMISSION", 1);
            defines.add("FORWARD_HAS_ENV", hasEnv ? 1 : 0);
        }
        defines.add("SHADOW_TERMINATOR_GEOMETRY_OFFSET", this.shadowTerminatorGeometryOffset);
        defines.add("SHADOW_TERMINATOR_SHADING_OFFSET", this.shadowTerminatorShadingOffset);
        defines.add("RT_LIGHT_VISIBILITY", rtLightVis ? 1 : 0);
        defines.add("USE_ANALYTIC_LIGHTS", useAnalytic ? 1 : 0);
        if (prefiltered && (skyLightingMode !== 0 || this.includeTransmission)) defines.add("ENV_PREFILTERED_INPUT", 1);
        defines.add("SAMPLE_GENERATOR_TYPE", SAMPLE_GENERATOR_UNIFORM);
        defines.add("USE_EMISSIVE", 1);
        defines.add("SKY_FRAGMENT_GRID", this.skyGridSize);
        defines.add("SKY_LIGHTING_MODE", skyLightingMode);
        defines.add("SAMPLED_SKY_GGX", envSpecOcc ? 1 : 0);
        if (useMis) defines.add("SKY_IMPORTANCE_MIS", 1);
        defines.add("ADJUST_SHADING_NORMALS", this.adjustShadingNormals ? 1 : 0);

        const program = this.device.programManager.createProgram(
            {
                path: kShaderFile,
                entryPoints: [
                    { name: "vsMain", type: ShaderType.Vertex },
                    { name: "psMain", type: ShaderType.Pixel },
                    { name: "psBack", type: ShaderType.Pixel },
                    { name: "psFront", type: ShaderType.Pixel },
                ],
            },
            defines,
        );
        const version = program.getActiveVersion();
        const vs = version.getKernel("vsMain", ShaderType.Vertex);
        const psAll = version.getKernel("psMain", ShaderType.Pixel);
        const psBack = version.getKernel("psBack", ShaderType.Pixel);
        const psFront = version.getKernel("psFront", ShaderType.Pixel);
        const vars = new ParameterBlock(
            this.device,
            version.reflection,
            mergeWgslBindings(vs.bindings, psAll.bindings, psBack.bindings, psFront.bindings),
        );
        const root = makeRootVar(vars);

        const groupIndices = vars.getGroupIndices();
        const maxGroup = groupIndices.length ? Math.max(...groupIndices) : -1;
        const layouts: GPUBindGroupLayout[] = [];
        for (let g = 0; g <= maxGroup; g++) {
            layouts.push(vars.getBindGroupLayout(g) ?? this.device.gpuDevice.createBindGroupLayout({ entries: [] }));
        }
        this.vars = vars;
        this.root = root;
        this.stateAll = this.makeGraphicsState(vs, psAll);
        this.stateBack = this.makeGraphicsState(vs, psBack);
        this.stateFront = this.makeGraphicsState(vs, psFront);
        this.pipelineLayout = this.device.gpuDevice.createPipelineLayout({ bindGroupLayouts: layouts });
        this.programKey = key;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const envPair = readEnvironment(this.passName, renderData, this.device, this.requirePrefiltered);
        const envImportance = readEnvironmentImportance(
            this.passName,
            renderData,
            skySamplingModeOf(this.skySampling),
            envPair,
        );
        const color = renderData.getTexture("color")!;
        const depth = renderData.getTexture("depth")!;
        const dst = renderData.getTexture("dst")!;

        // Always start from the lit opaque/glass scene; scenes without BLEND materials end here (byte-identical).
        if (color.format === dst.format) ctx.copyTexture(dst, color);
        else ctx.blit(color, dst);
        if (!this.scene || (!this.includeTransmission && !this.scene.hasAlphaBlend())) return;

        const draws = this.scene.getAlphaBlendDrawsSorted(this.scene.camera.getPosition(), this.includeTransmission);
        if (draws.length === 0) return;

        const shadowMap = renderData.getTexture("shadowMap");
        const cascadeData = renderData.getBuffer(kCascadeDataField);
        const skyIndirect = renderData.getTexture("skyIndirect");
        const hasCsm = this.shadowMode === "ShadowMap" && shadowMap !== undefined && cascadeData !== undefined;
        const hasBvh = this.scene.worldBounds !== null;
        const effectiveShadowMode = this.shadowMode === "RayTraced" && hasBvh ? 2 : hasCsm ? 1 : 0;
        const rtLightVis = this.shadowMode === "ShadowMap" && hasBvh;
        const env = this.scene.getEnvMap();

        // Explicit skyLighting mode (R6/P9): selected solely by this.skyLighting, never silently by edge presence.
        let skyLightingMode = 0;
        if (envPair ? envPair.active : env !== null) {
            if (this.skyLighting === "SkyVisibility" || this.skyLighting === "LegacySkyIndirect") {
                if (!this.includeTransmission && this.skyLighting === "SkyVisibility") {
                    skyLightingMode = 3;
                } else {
                    if (!skyIndirect) {
                        throw new RuntimeError(
                            `${this.passName}: skyLighting '${this.skyLighting}' requires a connected 'skyIndirect' edge (from SkyVisibility).`,
                        );
                    }
                    const skySource = skyEnvironmentSources(renderData).get(skyIndirect);
                    if ((!this.includeTransmission || envPair) && (skySource?.cube !== envPair?.cube || skySource?.sh !== envPair?.sh))
                        throw new RuntimeError(`${this.passName}: skyIndirect and environment lighting must use the same source.`);
                    skyLightingMode = 2;
                }
            } else if (this.skyLighting === "SH") {
                skyLightingMode = 1;
            }
        }
        const envSpecOcc = !this.includeTransmission && skyLightingMode !== 0;

        const clip = renderData.getBuffer("clipBuffer");
        const useMis = envSpecOcc && Boolean(envPair) && envImportance !== undefined;
        this.ensureProgram(effectiveShadowMode, rtLightVis, skyLightingMode, envSpecOcc, Boolean(envPair), Boolean(clip), useMis);

        const root = this.root!;
        bindSkyClip(root,clip);
        this.scene.bindShaderData(root);
        const cam = this.scene.camera;
        const p = cam.getPosition(), t = cam.getTarget();
        const dx = t.x - p.x, dy = t.y - p.y, dz = t.z - p.z;
        const len = Math.hypot(dx, dy, dz) || 1;
        const cb = root["PerFrameCB"];
        cb["gSkySpecularSamples"] = this.skySampling.skySpecularSamples;
        cb["gSkySpecularSeed"] = this.skySampling.skySpecularSeed;
        cb["gSkyUnitVisibility"] = this.envSpecularOcclusion === "Off" ? 1 : 0;
        cb["gCamForward"] = [dx / len, dy / len, dz / len];
        cb["gEnvSpecLodScale"] = envPair ? envPair.cube.mipCount - 1 : env ? Math.max(0, env.texture.mipCount - 1) : 0;
        cb["gDepthBias"] = this.depthBias;
        cb["gNormalBias"] = this.normalBias;
        cb["gPcfRadius"] = this.pcfRadius;

        if (this.includeTransmission) {
            root["gOpaqueRadiance"] = color;
            cb["gSlabThickness"] = this.slabThickness;
            cb["gOpaqueMipCount"] = color.mipCount;
        }
        if (envPair && (skyLightingMode !== 0 || this.includeTransmission)) bindEnvironment(root, envPair, this.cubeSampler ??= environmentSampler(this.device));
        if (useMis) root["gEnvImportance"] = envImportance!;
        if (skyLightingMode === 2) root["gSkyIndirect"] = skyIndirect!;
        else if (skyLightingMode === 1 && envPair) root["gEnvSH"] = envPair.sh;
        if (effectiveShadowMode === 1) {
            root["gShadowMap"] = shadowMap!;
            root["gCascadeData"] = cascadeData!;
        }

        const fbo = new Fbo();
        fbo.attachColorTarget(dst, 0);
        fbo.attachDepthStencilTarget(depth);
        const vao = this.getPullVao();
        const groups = this.vars!.getGroupIndices().map((g) => ({ index: g, group: this.vars!.getBindGroup(g) }));

        const gsoAll = !this.twoSidedSort ? (this.stateAll!.setFbo(fbo), this.stateAll!.getGSO(this.pipelineLayout!)) : null;
        const gsoBack = this.twoSidedSort ? (this.stateBack!.setFbo(fbo), this.stateBack!.getGSO(this.pipelineLayout!)) : null;
        const gsoFront = this.twoSidedSort ? (this.stateFront!.setFbo(fbo), this.stateFront!.getGSO(this.pipelineLayout!)) : null;

        const desc = fbo.getGpuRenderPassDescriptor();
        const tw = this.device.profilerHook?.passTimestampWrites();
        if (tw) desc.timestampWrites = tw;
        const pass = ctx.getEncoder().beginRenderPass(desc);
        pass.setViewport(0, 0, fbo.width, fbo.height, 0, 1);
        for (const { index, group } of groups) pass.setBindGroup(index, group);
        vao.vertexBuffers.forEach((vb, i) => pass.setVertexBuffer(i, vb.gpuBuffer));
        if (this.twoSidedSort) {
            for (const draw of draws) {
                pass.setPipeline(gsoBack!.gpuPipeline);
                pass.draw(draw.indexCount, 1, 0, draw.firstInstance);
                pass.setPipeline(gsoFront!.gpuPipeline);
                pass.draw(draw.indexCount, 1, 0, draw.firstInstance);
            }
        } else {
            pass.setPipeline(gsoAll!.gpuPipeline);
            for (const draw of draws) {
                pass.draw(draw.indexCount, 1, 0, draw.firstInstance);
            }
        }
        pass.end();
    }
}

registerRenderPass("ForwardAlphaBlend", (device, props) => new ForwardAlphaBlend(device, props));

/**
 * Single forward draw stage for BLEND and transmissive meshes.
 * The `slabThickness` property supplies the normal thickness in world units for
 * solid materials that carry no authored volume thickness.
 */
export class ForwardTranslucency extends ForwardAlphaBlend {
    constructor(device: Device, props: Properties) {
        super(device, props, true);
    }
}

registerRenderPass("ForwardTranslucency", (device, props) => new ForwardTranslucency(device, props));
