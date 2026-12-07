/**
 * LocalSpecular (A385 / D143 Option 1): stochastic BVH local specular for blocked broad GGX rays as its own
 * parameterised render-graph node (following Lumen / HDRP RTR).
 *
 * Composes freely with SkyVisibility, DeferredLighting, and the separate optional SSR node:
 *  - Upstream of DeferredLighting: wire `LocalSpecular.localSpecular -> DeferredLighting.skyBounce`
 *    (with `DeferredLighting.indirectSpecular = true`) so blocked broad GGX rays in `DeferredLighting`
 *    receive directional BVH-traced local radiance instead of diffuse hemisphere average. Optionally wire
 *    `SkyVisibility.skyBounce -> LocalSpecular.skyBounce` for enclosed multi-bounce cavity ambient.
 *  - Downstream with SSR: wire `DeferredLighting.color -> LocalSpecular.color` and
 *    `SSR.reflection -> LocalSpecular.ssrReflection`; `LocalSpecular.dst` outputs
 *    `color + ssr.rgb + (1 - ssr.a) * localSpec` (confidence-blended SSR + BVH local specular).
 */
import { bindEnvironment, environmentSampler, readEnvironment, reflectEnvironment, validateEnvironment, skyEnvironmentSources } from "./EnvironmentInputs.js";
import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
import {
    ComputePass,
    DefineList,
    Field,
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
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type Texture,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/RasterLighting/LocalSpecular.cs.slang";
const kClipBuffer = "clipBuffer";
const kClipStride = 16;
const kSeedMax = 0xffffffff;

export class LocalSpecular extends RenderPass {
    private raysPerPixel = 4;
    private minRoughness = 0.1;
    private maxRoughness = 1.0;
    private resolve = true;
    private resolveRadius = 2;
    private bounceShading = true;
    private analyticLights = true;
    private emissive = true;
    private requirePrefiltered = false;
    private seed = 0;

    private cubeSampler?: ReturnType<typeof environmentSampler>;
    private tracePass: ComputePass | null = null;
    private traceKey = "";
    private resolvePass: ComputePass | null = null;
    private resolveKey = "";
    private compositePass: ComputePass | null = null;
    private compositeKey = "";
    private emptyCompositePass: ComputePass | null = null;
    private emptyCompositeKey = "";
    private scratch: Record<string, Texture> = {};

    constructor(device: Device, props: Properties = new Properties()) {
        super(device);
        this.setProperties(props);
    }

    /** Validates all properties atomically; unknown or invalid values throw without mutating state. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("LocalSpecular", props);
        const raysPerPixel = reader.integer("raysPerPixel", this.raysPerPixel, 1, 32);
        const minRoughness = reader.number("minRoughness", this.minRoughness, 0, 1);
        const maxRoughness = reader.number("maxRoughness", this.maxRoughness, 0, 1);
        const resolve = reader.boolean("resolve", this.resolve);
        const resolveRadius = reader.integer("resolveRadius", this.resolveRadius, 1, 6);
        const bounceShading = reader.boolean("bounceShading", this.bounceShading);
        const analyticLights = reader.boolean("analyticLights", this.analyticLights);
        const emissive = reader.boolean("emissive", this.emissive);
        const requirePrefiltered = reader.boolean("requirePrefiltered", this.requirePrefiltered);
        const seed = reader.integer("seed", this.seed, 0, kSeedMax);
        reader.rejectUnknown();
        if (minRoughness > maxRoughness) {
            throw new RuntimeError(`LocalSpecular: 'minRoughness' (${minRoughness}) must be <= 'maxRoughness' (${maxRoughness}).`);
        }
        if (requirePrefiltered !== this.requirePrefiltered) this.requestRecompile();
        this.raysPerPixel = raysPerPixel;
        this.minRoughness = minRoughness;
        this.maxRoughness = maxRoughness;
        this.resolve = resolve;
        this.resolveRadius = resolveRadius;
        this.bounceShading = bounceShading;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.requirePrefiltered = requirePrefiltered;
        this.seed = seed;
    }

    override getProperties(): Properties {
        return new Properties({
            raysPerPixel: this.raysPerPixel,
            minRoughness: this.minRoughness,
            maxRoughness: this.maxRoughness,
            resolve: this.resolve,
            resolveRadius: this.resolveRadius,
            bounceShading: this.bounceShading,
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            requirePrefiltered: this.requirePrefiltered,
            seed: this.seed,
        });
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Rays per pixel", this.raysPerPixel, 1, 16, 1, (v) => (this.raysPerPixel = Math.round(v)));
        ui.slider("Min roughness", this.minRoughness, 0, 1, 0.01, (v) => (this.minRoughness = Math.min(v, this.maxRoughness)));
        ui.slider("Max roughness", this.maxRoughness, 0, 1, 0.01, (v) => (this.maxRoughness = Math.max(v, this.minRoughness)));
        ui.checkbox("Resolve", this.resolve, (v) => (this.resolve = v));
        ui.slider("Resolve radius", this.resolveRadius, 1, 6, 1, (v) => (this.resolveRadius = Math.round(v)));
        ui.checkbox("Bounce shading", this.bounceShading, (v) => (this.bounceShading = v));
    }

    private validateFloat4Tex2DField(name: string, field: Field | undefined, dims: [number, number]): void {
        if (!field) return;
        if (field.type_ !== FieldType.Texture2D || field.sampleCount > 1 || field.arraySize > 1) {
            throw new RuntimeError(
                `LocalSpecular: input '${name}' must be a single-sampled non-array Texture2D, got ${FieldType[field.type_]} (sampleCount=${field.sampleCount}, arraySize=${field.arraySize}).`,
            );
        }
        if (field.format_ !== ResourceFormat.Unknown && field.format_ !== ResourceFormat.RGBA32Float && field.format_ !== ResourceFormat.RGBA16Float) {
            const fmtName = ResourceFormat[field.format_] ?? String(field.format_);
            throw new RuntimeError(`LocalSpecular: input '${name}' requires RGBA32Float or RGBA16Float format, got ${fmtName}.`);
        }
        if ((field.width > 0 && field.width !== dims[0]) || (field.height > 0 && field.height !== dims[1])) {
            throw new RuntimeError(`LocalSpecular: input '${name}' dimensions (${field.width}x${field.height}) must match full-frame dimensions (${dims[0]}x${dims[1]}).`);
        }
    }

    private validateFloat4Tex2DRuntime(name: string, tex: Texture | undefined, w: number, h: number): void {
        if (!tex) return;
        if (tex.type !== ResourceType.Texture2D || (tex.format !== ResourceFormat.RGBA32Float && tex.format !== ResourceFormat.RGBA16Float)) {
            throw new RuntimeError(`LocalSpecular: input '${name}' requires a Texture2D with RGBA32Float or RGBA16Float format.`);
        }
        if (tex.width !== w || tex.height !== h) {
            throw new RuntimeError(`LocalSpecular: input '${name}' dimensions (${tex.width}x${tex.height}) must match full-frame dimensions (${w}x${h}).`);
        }
    }

    override compile(_ctx: RenderContext, data: CompileData): void {
        validateEnvironment("LocalSpecular", data, this.device, this.requirePrefiltered);
        const connected = data.connectedResources;
        if (connected) {
            this.validateFloat4Tex2DField("skyBounce", connected.getField("skyBounce"), data.defaultTexDims);
            this.validateFloat4Tex2DField("color", connected.getField("color"), data.defaultTexDims);
            this.validateFloat4Tex2DField("ssrReflection", connected.getField("ssrReflection"), data.defaultTexDims);
        }
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        reflectEnvironment(r, compileData, this.device, this.requirePrefiltered);
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("skyBounce", "Optional SkyVisibility.skyBounce for multi-bounce cavity ambient on secondary hits")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("color", "Optional lit scene colour (DeferredLighting.color) for post-lighting composition")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("ssrReflection", "Optional SSR.reflection (rgb = conf*L*DFG, a = conf) for confidence-blended composition")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput(kClipBuffer, "Per-instance clip entries (GBufferRaster clipBuffer)")
            .rawBuffer(0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);

        r.addOutput("localSpecular", "Resolved local specular radiance (.rgb) and blocked ray fraction (.a)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "Optional composited colour (color + confidence-blended SSR/BVH local specular)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("reflection", "Optional confidence-blended local specular contribution (.rgb) and coverage (.a)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.tracePass = null;
        this.traceKey = "";
        this.resolvePass = null;
        this.resolveKey = "";
        this.compositePass = null;
        this.compositeKey = "";
    }

    private scratchTex(name: string, w: number, h: number): Texture {
        let t = this.scratch[name];
        if (!t || t.width !== w || t.height !== h) {
            t = this.device.createTexture2D(w, h, ResourceFormat.RGBA32Float, 1, 1, undefined,
                ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
            this.scratch[name] = t;
        }
        return t;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const localSpecOut = renderData.getTexture("localSpecular")!;
        const dstOut = renderData.getTexture("dst");
        const reflOut = renderData.getTexture("reflection");
        const W = localSpecOut.width, H = localSpecOut.height;

        const skyBounce = renderData.getTexture("skyBounce");
        const colorIn = renderData.getTexture("color");
        const ssrIn = renderData.getTexture("ssrReflection");
        this.validateFloat4Tex2DRuntime("skyBounce", skyBounce, W, H);
        this.validateFloat4Tex2DRuntime("color", colorIn, W, H);
        this.validateFloat4Tex2DRuntime("ssrReflection", ssrIn, W, H);

        const envPair = readEnvironment("LocalSpecular", renderData, this.device, this.requirePrefiltered);
        const isEnvOverride = envPair !== undefined;
        const skyBounceSource = skyBounce ? skyEnvironmentSources(renderData).get(skyBounce) : undefined;
        if (skyBounce && (skyBounceSource ? skyBounceSource.cube !== envPair?.cube || skyBounceSource.sh !== envPair?.sh : isEnvOverride)) {
            throw new RuntimeError(
                "LocalSpecular: cannot combine 'skyBounce' (from another environment) with the selected environment input on 'envPrefiltered'/'envIrradianceSH'; set Scene.envMap so all passes share one environment or disconnect 'skyBounce'.",
            );
        }
        if (envPair) {
            skyEnvironmentSources(renderData).set(localSpecOut, envPair);
        }

        const scene = this.scene;
        if (!scene || scene.worldBounds === null) {
            ctx.clearTexture(localSpecOut, [0, 0, 0, 0]);
            if (dstOut || reflOut) {
                const emptyDefines = new DefineList().addAll({
                    EMPTY_SCENE_COMPOSITE: 1,
                    COLOR_INPUT: colorIn ? 1 : 0,
                    SSR_INPUT: ssrIn ? 1 : 0,
                    WRITE_DST: dstOut ? 1 : 0,
                    WRITE_REFLECTION: reflOut ? 1 : 0,
                });
                const eKey = emptyDefines.key();
                if (!this.emptyCompositePass || eKey !== this.emptyCompositeKey) {
                    this.emptyCompositePass = ComputePass.create(this.device, {
                        path: kShaderFile,
                        csEntry: "compositeEmpty",
                        defines: emptyDefines,
                    });
                    this.emptyCompositeKey = eKey;
                }
                const root = this.emptyCompositePass.getRootVar();
                root["CB"]["gFrameDim"] = [W, H];
                if (colorIn) root["gColor"] = colorIn;
                if (ssrIn) root["gSSR"] = ssrIn;
                if (dstOut) root["gDst"] = dstOut;
                if (reflOut) root["gReflectionOut"] = reflOut;
                this.emptyCompositePass.execute(ctx, W, H);
            }
            return;
        }

        const vbuffer = renderData.getTexture("vbuffer")!;
        const viewW = renderData.getTexture("viewW");
        const clipBuffer = renderData.getBuffer(kClipBuffer);
        const clipCount = clipBuffer ? Math.floor(clipBuffer.size / kClipStride) : 0;
        const clip = clipBuffer !== undefined && clipCount > 0;
        const useEnv = (envPair?.active ?? scene.useEnvLight);
        const adjNormals = getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0;

        const baseDefines = scene.getSceneDefines().addAll({
            ADJUST_VBUFFER_SHADING_NORMALS: adjNormals,
            HAS_FINITE_EMITTERS: scene.activeLights.some((light) => light.type >= LightType.Distant) ? 1 : 0,
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: useEnv ? 1 : 0,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            BOUNCE_SHADING: this.bounceShading ? 1 : 0,
            SKY_BOUNCE_INPUT: skyBounce ? 1 : 0,
            COLOR_INPUT: colorIn ? 1 : 0,
            SSR_INPUT: ssrIn ? 1 : 0,
            WRITE_DST: dstOut ? 1 : 0,
            WRITE_REFLECTION: reflOut ? 1 : 0,
            is_valid_gViewW: viewW ? 1 : 0,
        });
        if (envPair) baseDefines.add("ENV_PREFILTERED_INPUT", 1);
        if (clip) baseDefines.add("INSTANCE_CLIP", 1);

        const camPos = scene.camera.getPosition();
        const env = scene.getEnvMap();
        const lodScale = envPair ? envPair.cube.mipCount - 1 : (env?.texture.mipCount ?? 1) - 1;
        const bindCommon = (cp: ComputePass) => {
            const root = cp.getRootVar();
            scene.bindShaderData(root);
            const cb = root["CB"];
            cb["gFrameDim"] = [W, H];
            cb["gRaysPerPixel"] = this.raysPerPixel;
            cb["gSeed"] = this.seed >>> 0;
            cb["gMinRoughness"] = this.minRoughness;
            cb["gMaxRoughness"] = this.maxRoughness;
            cb["gResolveRadius"] = this.resolve ? this.resolveRadius : 0;
            cb["gEnvSpecLodScale"] = lodScale;
            cb["gCamPos"] = [camPos.x, camPos.y, camPos.z];
            root["gVBuffer"] = vbuffer;
            if (viewW) root["gViewW"] = viewW;
            if (skyBounce) root["gSkyBounce"] = skyBounce;
            if (envPair) bindEnvironment(root, envPair, this.cubeSampler ??= environmentSampler(this.device));
            if (clip) {
                root["InstanceClipCB"]["gClipCount"] = clipCount;
                root["gInstanceClip"] = clipBuffer!;
            }
            return root;
        };

        const guideTex = this.scratchTex("guide", W, H);
        const traceTarget = this.resolve ? this.scratchTex("traced", W, H) : localSpecOut;

        // 1. Trace stochastic BVH GGX rays for blocked broad lobes.
        const tKey = baseDefines.key();
        if (!this.tracePass || tKey !== this.traceKey) {
            this.tracePass = ComputePass.create(this.device, { path: kShaderFile, csEntry: "trace", defines: baseDefines });
            this.traceKey = tKey;
        }
        {
            const root = bindCommon(this.tracePass);
            root["gTraceOut"] = traceTarget;
            root["gGuideOut"] = guideTex;
            this.tracePass.execute(ctx, W, H);
        }

        // 2. Optional edge-aware spatial bilateral resolve.
        if (this.resolve) {
            const rKey = baseDefines.key();
            if (!this.resolvePass || rKey !== this.resolveKey) {
                this.resolvePass = ComputePass.create(this.device, { path: kShaderFile, csEntry: "resolve", defines: baseDefines });
                this.resolveKey = rKey;
            }
            const root = bindCommon(this.resolvePass);
            root["gTraced"] = traceTarget;
            root["gGuide"] = guideTex;
            root["gLocalSpecOut"] = localSpecOut;
            this.resolvePass.execute(ctx, W, H);
        }

        // 3. Optional post-lighting composition (with DeferredLighting.color and/or SSR.reflection).
        if (dstOut || reflOut) {
            const cKey = baseDefines.key();
            if (!this.compositePass || cKey !== this.compositeKey) {
                this.compositePass = ComputePass.create(this.device, { path: kShaderFile, csEntry: "composite", defines: baseDefines });
                this.compositeKey = cKey;
            }
            const root = bindCommon(this.compositePass);
            root["gResolved"] = localSpecOut;
            if (colorIn) root["gColor"] = colorIn;
            if (ssrIn) root["gSSR"] = ssrIn;
            if (dstOut) root["gDst"] = dstOut;
            if (reflOut) root["gReflectionOut"] = reflOut;
            this.compositePass.execute(ctx, W, H);
        }
    }
}

registerRenderPass("LocalSpecular", (device, props) => new LocalSpecular(device, props));
