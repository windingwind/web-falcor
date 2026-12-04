/**
 * WebFalcor primary-hit sky visibility + one-bounce indirect diffuse render-graph pass (render-fix V4).
 *
 * Traces stratified cosine-weighted hemisphere rays per primary G-buffer pixel against the scene BVH, shading opaque
 * hits via the shared secondary-hit model (`SkyVisibility.slangh`), and outputs `skyIndirect` (RGBA32Float:
 * `.rgb = irradianceVisible + irradianceBounce`, `.a = visibility`) over a graph edge to `DeferredLighting` / `StyleShade`.
 * Every control is a validated, scriptable pass property (`PropertyReader` + `rejectUnknown`).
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
    registerRenderPass,
    type CompileData,
    type Device,
    type EnvMap,
    type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { createPrincipledTablesBuffer } from "./PrincipledTables.js";

const kShaderFile = "RenderPasses/RasterLighting/SkyVisibility.cs.slang";
const kSHShaderFile = "RenderPasses/RasterLighting/EnvSH.cs.slang";
const kClipBuffer = "clipBuffer";
const kClipStride = 16;

type BrdfModel = "Material" | "LambertGGX";
const kBrdfModels: readonly BrdfModel[] = ["Material", "LambertGGX"];
const kDefaultGridSize = 8;

export class SkyVisibility extends RenderPass {
    private gridSize = kDefaultGridSize;
    private brdf: BrdfModel = "LambertGGX";
    private analyticLights = true;
    private emissive = true;
    private envLighting = true;

    private pass: ComputePass | null = null;
    private passKey = "";
    private shPass: ComputePass | null = null;
    private shBuffer: Buffer | null = null;
    private shSource: EnvMap | null = null;
    private principledTables: Buffer | null = null;

    constructor(device: Device, props: Properties = new Properties()) {
        super(device, "SkyVisibility");
        this.setProperties(props);
    }

    /** Validates the whole update atomically; unknown keys or invalid values throw without mutating state. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("SkyVisibility", props);
        const gridSize = reader.integer("gridSize", this.gridSize, 1, 32);
        const brdf = reader.structured<BrdfModel>("brdf", this.brdf, (value) => {
            if (typeof value !== "string" || !(kBrdfModels as readonly string[]).includes(value)) {
                throw new Error(`unknown brdf '${String(value)}' (${kBrdfModels.join(", ")})`);
            }
            return value as BrdfModel;
        });
        const analyticLights = reader.boolean("analyticLights", this.analyticLights);
        const emissive = reader.boolean("emissive", this.emissive);
        const envLighting = reader.boolean("envLighting", this.envLighting);
        reader.rejectUnknown();
        this.gridSize = gridSize;
        this.brdf = brdf;
        this.analyticLights = analyticLights;
        this.emissive = emissive;
        this.envLighting = envLighting;
    }

    override getProperties(): Properties {
        return new Properties({
            gridSize: this.gridSize,
            brdf: this.brdf,
            analyticLights: this.analyticLights,
            emissive: this.emissive,
            envLighting: this.envLighting,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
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
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
        this.shSource = null;
    }

    private updateEnvSH(ctx: RenderContext): void {
        const env = this.scene!.getEnvMap();
        if (this.shBuffer && this.shSource === env) return;
        if (!this.shBuffer) {
            this.shBuffer = new Buffer(this.device, {
                size: 9 * 16,
                structSize: 16,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "SkyVisibility::envSH",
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

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const dst = renderData.getTexture("skyIndirect")!;
        const scene = this.scene;
        const useEnv = !!scene && this.envLighting && scene.useEnvLight && scene.worldBounds !== null;
        if (!scene || !useEnv) {
            ctx.clearTexture(dst, [0, 0, 0, 1]);
            return;
        }
        const clipBuffer = renderData.getBuffer(kClipBuffer);
        const clipCount = clipBuffer ? Math.floor(clipBuffer.size / kClipStride) : 0;
        const clip = clipBuffer !== undefined && clipCount > 0;

        const vbuffer = renderData.getTexture("vbuffer")!;
        const defines = scene.getSceneDefines().addAll({
            BRDF_MODEL: this.brdf === "Material" ? 0 : 1,
            ADJUST_VBUFFER_SHADING_NORMALS: getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0,
            HAS_FINITE_EMITTERS: scene.activeLights.some((light) => light.type >= LightType.Distant) ? 1 : 0,
            USE_ANALYTIC_LIGHTS: this.analyticLights && scene.useAnalyticLights ? 1 : 0,
            USE_ENV_LIGHT: 1,
            USE_EMISSIVE: this.emissive ? 1 : 0,
            SKY_VISIBILITY_GRID: this.gridSize,
            is_valid_gViewW: renderData.getTexture("viewW") ? 1 : 0,
        });
        if (clip) defines.add("INSTANCE_CLIP", 1);

        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }
        this.updateEnvSH(ctx);
        if (this.brdf !== "Material" && !this.principledTables) {
            this.principledTables = createPrincipledTablesBuffer(this.device);
        }

        const root = this.pass.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gFrameDim"] = [dst.width, dst.height];
        const env = scene.getEnvMap();
        cb["gEnvSpecLodScale"] = env ? Math.max(0, env.texture.mipCount - 1) : 0;
        root["gVBuffer"] = vbuffer;
        const viewW = renderData.getTexture("viewW");
        if (viewW) root["gViewW"] = viewW;
        root["gEnvSH"] = this.shBuffer!;
        if (this.brdf !== "Material") root["gPrincipledTables"] = this.principledTables!;
        if (clip) {
            root["InstanceClipCB"]["gClipCount"] = clipCount;
            root["gInstanceClip"] = clipBuffer!;
        }
        root["gSkyIndirect"] = dst;
        this.pass.execute(ctx, dst.width, dst.height);
    }
}

registerRenderPass("SkyVisibility", (device, props) => new SkyVisibility(device, props));
