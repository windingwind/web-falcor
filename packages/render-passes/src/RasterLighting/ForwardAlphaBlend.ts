/**
 * WebFalcor forward alpha-blended render-graph pass (render-fix step 11, I10 BLEND).
 *
 * Sits after lighting / glass refraction (`L.color` or `Glass.dst` -> `Blend.color`, `GB.depth` -> `Blend.depth`,
 * `Blend.dst` -> `T.src`; optional `CSM.shadowMap` and `CSM.cascadeData` edges).
 * - Scenes without glTF alphaMode BLEND materials: copies `color` to `dst` directly (byte-identical, zero shader cost).
 * - Scenes with BLEND materials: copies `color` to `dst`, then rasterizes all alpha-blended mesh instances sorted
 *   back-to-front by world-space AABB center, depth-tested (`LessEqual`, no depth write) against `depth`, with
 *   straight-alpha hardware blending (`alpha * src + (1 - alpha) * dst`, matching Cycles' Mix(Transparent, Principled, alpha)).
 */
import {
    BlendFunc,
    BlendOp,
    BlendState,
    BlendStateDesc,
    Buffer,
    ComparisonFunc,
    ComputePass,
    CullMode,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    FieldFlags,
    GraphicsState,
    InputClass,
    MemoryType,
    ParameterBlock,
    Properties,
    RasterizerState,
    RasterizerStateDesc,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ShaderType,
    Topology,
    Vao,
    VertexBufferLayout,
    VertexLayout,
    float3,
    makeRootVar,
    mergeWgslBindings,
    registerRenderPass,
    type CompileData,
    type Device,
    type EnvMap,
    type RenderContext,
    type ShaderVar,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { kCascadeDataBytes, kCascadeDataField } from "./CascadedShadowMap.js";
import { createPrincipledTablesBuffer } from "./PrincipledTables.js";

const kShaderFile = "RenderPasses/RasterLighting/ForwardAlphaBlend.3d.slang";
const kSHShaderFile = "RenderPasses/RasterLighting/EnvSH.cs.slang";

type ShadowMode = "None" | "ShadowMap" | "RayTraced";
const kShadowModes: readonly ShadowMode[] = ["None", "ShadowMap", "RayTraced"];

export class ForwardAlphaBlend extends RenderPass {
    private shadowMode: ShadowMode = "ShadowMap";
    private useAnalyticLights = true;
    private useEnvLight = true;
    private depthBias = 0.002;
    private normalBias = 1.5;
    private pcfRadius = 1;

    private vars: ParameterBlock | null = null;
    private root: ShaderVar | null = null;
    private state: GraphicsState | null = null;
    private pipelineLayout: GPUPipelineLayout | null = null;
    private programKey = "";
    private vao: Vao | null = null;

    private shPass: ComputePass | null = null;
    private shBuffer: Buffer | null = null;
    private shSource: EnvMap | null = null;
    private principledTables: Buffer | null = null;

    constructor(device: Device, props: Properties = new Properties()) {
        super(device, "ForwardAlphaBlend");
        this.setProperties(props);
    }

    /** Validates the whole update atomically; unknown keys or invalid values throw without mutating state. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("ForwardAlphaBlend", props);
        const shadowMode = reader.structured<ShadowMode>("shadowMode", this.shadowMode, (value) => {
            if (typeof value !== "string" || !(kShadowModes as readonly string[]).includes(value)) {
                throw new Error(`unknown shadowMode '${String(value)}' (${kShadowModes.join(", ")})`);
            }
            return value as ShadowMode;
        });
        const useAnalyticLights = reader.boolean("useAnalyticLights", this.useAnalyticLights);
        const useEnvLight = reader.boolean("useEnvLight", this.useEnvLight);
        const depthBias = reader.number("depthBias", this.depthBias, -Infinity, Infinity);
        const normalBias = reader.number("normalBias", this.normalBias, -Infinity, Infinity);
        const pcfRadius = reader.integer("pcfRadius", this.pcfRadius, 0, 16);
        reader.rejectUnknown();
        this.shadowMode = shadowMode;
        this.useAnalyticLights = useAnalyticLights;
        this.useEnvLight = useEnvLight;
        this.depthBias = depthBias;
        this.normalBias = normalBias;
        this.pcfRadius = pcfRadius;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        if (this.shadowMode === "ShadowMap" && !compileData.connectedResources?.getField("shadowMap")) {
            throw new Error(
                "ForwardAlphaBlend: shadowMode 'ShadowMap' requires a connected 'shadowMap' edge (from CascadedShadowMap); connect CSM.shadowMap (and CSM.cascadeData) or set shadowMode to 'RayTraced' or 'None'.",
            );
        }
    }

    override getProperties(): Properties {
        return new Properties({
            shadowMode: this.shadowMode,
            useAnalyticLights: this.useAnalyticLights,
            useEnvLight: this.useEnvLight,
            depthBias: this.depthBias,
            normalBias: this.normalBias,
            pcfRadius: this.pcfRadius,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("color", "Lit opaque/glass scene radiance").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("depth", "Opaque scene depth buffer (D32Float)").bindFlags(ResourceBindFlags.DepthStencil);
        r.addInput("shadowMap", "CascadedShadowMap.shadowMap").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(kCascadeDataField, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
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
        this.state = null;
        this.pipelineLayout = null;
        this.programKey = "";
        this.vao = null;
        this.shSource = null;
    }

    private getVao(): Vao {
        if (this.vao) return this.vao;
        const vertexLayout = new VertexLayout();
        const vb = new VertexBufferLayout();
        vb.addElement("POSITION", 0, ResourceFormat.RGB32Float, 1, 0);
        vb.addElement("PACKED_NORMAL_TANGENT_CURVE_RADIUS", 16, ResourceFormat.RGB32Float, 1, 1);
        vb.addElement("TEXCOORD", 32, ResourceFormat.RG32Float, 1, 2);
        vb.stride = 48;
        const ib = new VertexBufferLayout();
        ib.addElement("DRAW_ID", 0, ResourceFormat.R32Uint, 1, 3);
        ib.stride = 4;
        ib.setInputClass(InputClass.PerInstanceData, 1);
        vertexLayout.addBufferLayout(0, vb).addBufferLayout(1, ib);
        const drawData = this.scene!.getMeshDrawData();
        this.vao = new Vao(Topology.TriangleList, vertexLayout, [drawData.vertexBuffer, drawData.drawIDBuffer], drawData.indexBuffer, ResourceFormat.R32Uint);
        return this.vao;
    }

    private ensureProgram(effectiveShadowMode: number, rtLightVis: boolean, useEnv: boolean): void {
        const key = `${effectiveShadowMode}|${rtLightVis ? 1 : 0}|${this.useAnalyticLights ? 1 : 0}|${useEnv ? 1 : 0}`;
        if (this.vars && this.programKey === key) return;

        const scene = this.scene!;
        const defines = scene.getSceneDefines();
        defines.add("SHADOW_MODE", effectiveShadowMode);
        defines.add("RT_LIGHT_VISIBILITY", rtLightVis ? 1 : 0);
        defines.add("USE_ANALYTIC_LIGHTS", this.useAnalyticLights ? 1 : 0);
        defines.add("USE_ENV_LIGHT", useEnv ? 1 : 0);

        const program = this.device.programManager.createProgram(
            {
                path: kShaderFile,
                entryPoints: [
                    { name: "vsMain", type: ShaderType.Vertex },
                    { name: "psMain", type: ShaderType.Pixel },
                ],
            },
            defines,
        );
        const version = program.getActiveVersion();
        const vs = version.getKernel("vsMain", ShaderType.Vertex);
        const ps = version.getKernel("psMain", ShaderType.Pixel);
        const vars = new ParameterBlock(this.device, version.reflection, mergeWgslBindings(vs.bindings, ps.bindings));
        const root = makeRootVar(vars);

        const state = new GraphicsState(this.device).setKernels(vs, ps);
        state.setVao(this.getVao());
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

        const groupIndices = vars.getGroupIndices();
        const maxGroup = groupIndices.length ? Math.max(...groupIndices) : -1;
        const layouts: GPUBindGroupLayout[] = [];
        for (let g = 0; g <= maxGroup; g++) {
            layouts.push(vars.getBindGroupLayout(g) ?? this.device.gpuDevice.createBindGroupLayout({ entries: [] }));
        }
        this.vars = vars;
        this.root = root;
        this.state = state;
        this.pipelineLayout = this.device.gpuDevice.createPipelineLayout({ bindGroupLayouts: layouts });
        this.programKey = key;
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
                name: "ForwardAlphaBlend::envSH",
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
        const color = renderData.getTexture("color")!;
        const depth = renderData.getTexture("depth")!;
        const dst = renderData.getTexture("dst")!;

        // Always start from the lit opaque/glass scene; scenes without BLEND materials end here (byte-identical).
        if (color.format === dst.format) ctx.copyTexture(dst, color);
        else ctx.blit(color, dst);
        if (!this.scene || !this.scene.hasAlphaBlend()) return;

        const draws = this.scene.getAlphaBlendDrawsSorted(this.scene.camera.getPosition());
        if (draws.length === 0) return;

        const shadowMap = renderData.getTexture("shadowMap");
        const cascadeData = renderData.getBuffer(kCascadeDataField);
        const hasCsm = this.shadowMode === "ShadowMap" && shadowMap !== undefined && cascadeData !== undefined;
        const hasBvh = this.scene.worldBounds !== null;
        const effectiveShadowMode = this.shadowMode === "RayTraced" && hasBvh ? 2 : hasCsm ? 1 : 0;
        const rtLightVis = this.shadowMode === "ShadowMap" && hasBvh;
        const useEnv = this.useEnvLight && this.scene.getEnvMap() !== null;

        if (useEnv) this.updateEnvSH(ctx);
        if (!this.principledTables) this.principledTables = createPrincipledTablesBuffer(this.device);

        this.ensureProgram(effectiveShadowMode, rtLightVis, useEnv);

        const root = this.root!;
        this.scene.bindShaderData(root);
        const cam = this.scene.camera;
        const p = cam.getPosition(), t = cam.getTarget();
        const dx = t.x - p.x, dy = t.y - p.y, dz = t.z - p.z;
        const len = Math.hypot(dx, dy, dz) || 1;
        const cb = root["PerFrameCB"];
        cb["gCamForward"] = [dx / len, dy / len, dz / len];
        const env = this.scene.getEnvMap();
        cb["gEnvSpecLodScale"] = env ? Math.max(0, Math.log2(Math.max(env.width, env.height)) - 1) : 0;
        cb["gDepthBias"] = this.depthBias;
        cb["gNormalBias"] = this.normalBias;
        cb["gPcfRadius"] = this.pcfRadius;

        root["gPrincipledTables"] = this.principledTables;
        if (useEnv) root["gEnvSH"] = this.shBuffer!;
        if (effectiveShadowMode === 1) {
            root["gShadowMap"] = shadowMap!;
            root["gCascadeData"] = cascadeData!;
        }

        const fbo = new Fbo();
        fbo.attachColorTarget(dst, 0);
        fbo.attachDepthStencilTarget(depth);
        const state = this.state!;
        state.setFbo(fbo);
        const gso = state.getGSO(this.pipelineLayout!);
        const vao = state.getVao()!;
        const groups = this.vars!.getGroupIndices().map((g) => ({ index: g, group: this.vars!.getBindGroup(g) }));

        const desc = fbo.getGpuRenderPassDescriptor();
        const tw = this.device.profilerHook?.passTimestampWrites();
        if (tw) desc.timestampWrites = tw;
        const pass = ctx.getEncoder().beginRenderPass(desc);
        pass.setPipeline(gso.gpuPipeline);
        for (const { index, group } of groups) pass.setBindGroup(index, group);
        vao.vertexBuffers.forEach((vb, i) => pass.setVertexBuffer(i, vb.gpuBuffer));
        pass.setIndexBuffer(vao.indexBuffer!.gpuBuffer, vao.getGpuIndexFormat());
        for (const draw of draws) pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.baseVertex, draw.firstInstance);
        pass.end();
    }
}

registerRenderPass("ForwardAlphaBlend", (device, props) => new ForwardAlphaBlend(device, props));
