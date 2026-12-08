/**
 * WebFalcor primary-hit sky visibility + one-bounce indirect diffuse render-graph pass (render-fix V4).
 *
 * Traces stratified cosine-weighted hemisphere rays per primary G-buffer pixel against the scene BVH, shading opaque
 * hits via the shared secondary-hit model (`SkyVisibility.slangh`), and outputs `skyIndirect` (RGBA32Float:
 * `.rgb = irradianceVisible + irradianceBounce`, `.a = visibility`) over a graph edge to `DeferredLighting` / `StyleShade`.
 * Every control is a validated, scriptable pass property (`PropertyReader` + `rejectUnknown`).
 */
import { DirectionalOcclusion, bindEnvironment, environmentSampler, readEnvironment, reflectEnvironment, validateEnvironment, skyEnvironmentSources } from "./EnvironmentInputs.js";
import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/RasterLighting/SkyVisibility.cs.slang";
const kClipBuffer = "clipBuffer";
const kClipStride = 16;

type BrdfModel = "Material" | "LambertGGX";
const kBrdfModels: readonly BrdfModel[] = ["Material", "LambertGGX"];
type RngMode = "ScreenSpace" | "WorldSpace";
const kRngModes: readonly RngMode[] = ["ScreenSpace", "WorldSpace"];
const kDefaultGridSize = 8;
/**
 * Diffuse bounces of the sky-visibility estimate. 3 matches the Cycles diffuse-bounce default of the Blender COMPAT import
 * (A414: Cabinet deferred 0.800 -> 0.891 of Cycles, Classroom 0.530 -> 0.604, no scene worse; the 1-bounce estimate was the
 * dominant raster energy deficit). Property `bounces` (1..8) sets it per node; a graph that omits the key means this default.
 */
const kDefaultBounces = 3;

export class SkyVisibility extends RenderPass {
    private directionalOcclusion = DirectionalOcclusion.Legacy;
    private requirePrefiltered = false;
    private cubeSampler?: ReturnType<typeof environmentSampler>;
    private gridSize = kDefaultGridSize;
    private bounces = kDefaultBounces;
    private brdf: BrdfModel = "LambertGGX";
    private analyticLights = true;
    private emissive = true;
    private envLighting = true;
    private rngMode: RngMode = "ScreenSpace";
    private worldRngQuantizeScale = 1.0;
    private worldRngOrigin: [number, number, number] | null = null;

    private pass: ComputePass | null = null;
    private passKey = "";

    constructor(device: Device, props: Properties = new Properties()) {
        super(device);
        this.setProperties(props);
    }

    /** Validates the whole update atomically; unknown keys or invalid values throw without mutating state. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("SkyVisibility", props);
        const gridSize = reader.integer("gridSize", this.gridSize, 1, 32);
        const bounces = reader.integer("bounces", this.bounces, 1, 8);
        const brdf = reader.structured<BrdfModel>("brdf", this.brdf, (value) => {
            if (typeof value !== "string" || !(kBrdfModels as readonly string[]).includes(value)) {
                throw new Error(`unknown brdf '${String(value)}' (${kBrdfModels.join(", ")})`);
            }
            return value as BrdfModel;
        });
        const analyticLights = reader.boolean("analyticLights", this.analyticLights);
        const emissive = reader.boolean("emissive", this.emissive);
        const envLighting = reader.boolean("envLighting", this.envLighting);
        const directionalOcclusion = reader.enumeration("directionalOcclusion", this.directionalOcclusion, DirectionalOcclusion);
        const requirePrefiltered = reader.boolean("requirePrefiltered", this.requirePrefiltered);
        const rngMode = reader.structured<RngMode>("rngMode", this.rngMode, (value) => {
            if (typeof value !== "string" || !(kRngModes as readonly string[]).includes(value)) {
                throw new Error(`unknown rngMode '${String(value)}' (${kRngModes.join(", ")})`);
            }
            return value as RngMode;
        });
        const worldRngQuantizeScale = reader.number("worldRngQuantizeScale", this.worldRngQuantizeScale, 0.25, 4.0);
        const worldRngOrigin = reader.structured<[number, number, number] | null>("worldRngOrigin", this.worldRngOrigin, (value) => {
            if (value === null) return null;
            if (!Array.isArray(value) || value.length !== 3 || value.some((v) => typeof v !== "number" || !Number.isFinite(v))) {
                throw new Error("worldRngOrigin must be null or [x, y, z] of finite numbers");
            }
            return [value[0]!, value[1]!, value[2]!];
        });
        reader.rejectUnknown();
        if (requirePrefiltered !== this.requirePrefiltered) this.requestRecompile();
        if (directionalOcclusion !== this.directionalOcclusion) this.requestRecompile();
        this.directionalOcclusion = directionalOcclusion;
        this.requirePrefiltered = requirePrefiltered;
        this.gridSize = gridSize;
        this.bounces = bounces;
        this.brdf = brdf;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.envLighting = envLighting;
        this.rngMode = rngMode;
        this.worldRngQuantizeScale = worldRngQuantizeScale;
        this.worldRngOrigin = worldRngOrigin;
    }

    override getProperties(): Properties {
        return new Properties({
            directionalOcclusion: DirectionalOcclusion[this.directionalOcclusion],
            requirePrefiltered: this.requirePrefiltered,
            gridSize: this.gridSize,
            ...(this.bounces !== kDefaultBounces ? { bounces: this.bounces } : {}),
            brdf: this.brdf,
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            envLighting: this.envLighting,
            ...(this.rngMode !== "ScreenSpace" ? { rngMode: this.rngMode } : {}),
            ...(this.worldRngQuantizeScale !== 1.0 ? { worldRngQuantizeScale: this.worldRngQuantizeScale } : {}),
            ...(this.worldRngOrigin !== null ? { worldRngOrigin: [...this.worldRngOrigin] } : {}),
        });
    }

    override compile(_ctx: RenderContext, data: CompileData): void {
        validateEnvironment("SkyVisibility", data, this.device, this.requirePrefiltered);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        reflectEnvironment(r, compileData, this.device, this.requirePrefiltered);
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kClipBuffer, "Per-instance clip entries (GBufferRaster clipBuffer)")
            .rawBuffer(0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("skyIndirect", "Primary-hit indirect sky irradiance (.rgb) and visibility (.a)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        r.addOutput("skyBounce", "Primary-hit bounced radiance from occluded directions (.rgb) and occluded fraction (.a)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        if (this.directionalOcclusion === DirectionalOcclusion.BentNormal) {
            r.addOutput("bentNormal", "World-space unit direction of the transmitted cosine-weighted sky")
                .texture2D(w, h).format(ResourceFormat.RGBA32Float)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        }
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const dst = renderData.getTexture("skyIndirect")!;
        const skyBounce = renderData.getTexture("skyBounce");
        const bent = this.directionalOcclusion === DirectionalOcclusion.BentNormal ? renderData.getTexture("bentNormal") : undefined;
        const envPair = readEnvironment("SkyVisibility", renderData, this.device, this.requirePrefiltered);
        if (envPair) {
            const sources = skyEnvironmentSources(renderData);
            sources.set(dst, envPair);
            if (skyBounce) sources.set(skyBounce, envPair);
        }
        const scene = this.scene;
        const useEnv = !!scene && this.envLighting && (envPair?.active ?? scene.useEnvLight) && scene.worldBounds !== null;
        if (!scene || !useEnv) {
            if (bent) ctx.clearTexture(bent, [0, 0, 0, 0]);
            if (skyBounce) ctx.clearTexture(skyBounce, [0, 0, 0, 0]);
            ctx.clearTexture(dst, [0, 0, 0, 1]);
            return;
        }
        const clipBuffer = renderData.getBuffer(kClipBuffer);
        const clipCount = clipBuffer ? Math.floor(clipBuffer.size / kClipStride) : 0;
        const clip = clipBuffer !== undefined && clipCount > 0;

        const vbuffer = renderData.getTexture("vbuffer")!;
        const defines = scene.getSceneDefines().addAll({
            LEGACY_SKY_DIRECTIONS: this.directionalOcclusion === DirectionalOcclusion.Legacy ? 1 : 0,
            BRDF_MODEL: this.brdf === "Material" ? 0 : 1,
            ADJUST_VBUFFER_SHADING_NORMALS: getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0,
            HAS_FINITE_EMITTERS: scene.hasFiniteEmitters ? 1 : 0,
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: 1,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            DIRECTIONAL_SKY: this.directionalOcclusion === DirectionalOcclusion.BentNormal ? 1 : 0,
            WRITE_BENT_NORMAL: bent ? 1 : 0,
            WRITE_SKY_BOUNCE: skyBounce ? 1 : 0,
            SKY_VISIBILITY_GRID: this.gridSize,
            RNG_MODE_WORLD_SPACE: this.rngMode === "WorldSpace" ? 1 : 0,
            SKY_SECONDARY_TRACED: 1,
            is_valid_gViewW: renderData.getTexture("viewW") ? 1 : 0,
        });
        if (this.bounces > 1) defines.add("SKY_VISIBILITY_BOUNCES", this.bounces);
        if (envPair) defines.add("ENV_PREFILTERED_INPUT", 1);
        if (clip) defines.add("INSTANCE_CLIP", 1);

        if (useEnv && !envPair) defines.add("LEGACY_TEXTURED_SH", 1);
        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }

        const root = this.pass.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gFrameDim"] = [dst.width, dst.height];
        const env = scene.getEnvMap();
        cb["gEnvSpecLodScale"] = envPair ? envPair.cube.mipCount - 1 : (env?.texture.mipCount ?? 1) - 1;
        const cam = scene.camera;
        const camPos = cam.getPosition();
        const origin = this.worldRngOrigin ?? [camPos.x, camPos.y, camPos.z];
        const tanHalfFovY = cam.getFrameHeight() / Math.max(2 * cam.getFocalLength(), 1e-4);
        cb["gWorldRngPixelScale"] = (2 * tanHalfFovY) / Math.max(dst.height, 1);
        cb["gWorldRngOrigin"] = origin;
        cb["gWorldRngQuantizeScale"] = this.worldRngQuantizeScale;
        root["gVBuffer"] = vbuffer;
        const viewW = renderData.getTexture("viewW");
        if (viewW) root["gViewW"] = viewW;
        if (envPair) root["gEnvSH"] = envPair.sh;
        if (envPair) bindEnvironment(root, envPair, this.cubeSampler ??= environmentSampler(this.device));
        if (clip) {
            root["InstanceClipCB"]["gClipCount"] = clipCount;
            root["gInstanceClip"] = clipBuffer!;
        }
        if (bent) root["gBentNormal"] = bent;
        if (skyBounce) root["gSkyBounce"] = skyBounce;
        root["gSkyIndirect"] = dst;
        this.pass.execute(ctx, dst.width, dst.height);
    }
}

registerRenderPass("SkyVisibility", (device, props) => new SkyVisibility(device, props));
