/**
 * RainOcclusionMap: shared top-down orthographic depth map for roof/canopy rain occlusion (A339 / M7-RAIN-b).
 *
 * Renders opaque and alpha-tested scene geometry top-down along -upAxis into an R32Float depth texture centered on
 * scene.camera.position (snapped to texel increments to prevent shimmer under camera translation) and writes the
 * 64-byte row-major world-to-ortho-NDC matrix into `occlusionMatrix`.
 *
 * Consumers (RainLayer, Ripples, SurfaceWetness) connect `occlusionDepth` -> `rainOcclusionDepth` and
 * `occlusionMatrix` -> `rainOcclusionMatrix` with `skyOcclusion: "OcclusionMap"` for O(1) sky-occlusion lookups
 * instead of per-drop / per-pixel BVH ray traces.
 *
 * Outputs: occlusionDepth (Texture2D R32Float, resolution x resolution), occlusionMatrix (RawBuffer 64 B).
 */

import {
    CullMode,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    FieldFlags,
    FieldType,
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
    ResourceType,
    RuntimeError,
    ShaderType,
    Texture,
    Topology,
    Vao,
    VertexBufferLayout,
    VertexLayout,
    float4x4,
    makeRootVar,
    mergeWgslBindings,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type ShaderVar,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/RasterLighting/ShadowMap.3d.slang";
/** Byte size of the `occlusionMatrix` buffer (1 x float4x4 = 64 B). */
export const kRainOcclusionMatrixBytes = 64;

const kDefaults = {
    box: 32,
    resolution: 1024,
    upAxis: [0, 1, 0] as number[],
};
export type RainOcclusionMapParams = typeof kDefaults;

type V3 = [number, number, number];
const dot3 = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm3 = (a: V3): V3 => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
};

/** Declares the optional `rainOcclusionDepth` and `rainOcclusionMatrix` inputs on consumer passes. */
export function addRainOcclusionInputs(r: RenderPassReflection): void {
    r.addInput("rainOcclusionDepth", "RainOcclusionMap.occlusionDepth (R32Float top-down depth)")
        .texture2D(0, 0)
        .format(ResourceFormat.R32Float)
        .bindFlags(ResourceBindFlags.ShaderResource)
        .flags(FieldFlags.Optional);
    r.addInput("rainOcclusionMatrix", "RainOcclusionMap.occlusionMatrix (64 B world-to-ortho-NDC matrix)")
        .rawBuffer(kRainOcclusionMatrixBytes)
        .bindFlags(ResourceBindFlags.ShaderResource)
        .flags(FieldFlags.Optional);
}

/** Validates connected `rainOcclusionDepth` and `rainOcclusionMatrix` inputs at compile time (R6/R7). */
export function validateRainOcclusionInputs(passName: string, requireMap: boolean, compileData: CompileData): void {
    const connDepth = compileData.connectedResources?.getField("rainOcclusionDepth");
    const connMat = compileData.connectedResources?.getField("rainOcclusionMatrix");
    if (connDepth) {
        if (connDepth.type_ !== FieldType.Texture2D || connDepth.sampleCount > 1 || connDepth.arraySize > 1) {
            throw new RuntimeError(
                `${passName}: input 'rainOcclusionDepth' must be a single-sampled non-array Texture2D, got ${FieldType[connDepth.type_]} (sampleCount=${connDepth.sampleCount}, arraySize=${connDepth.arraySize}).`,
            );
        }
        if (connDepth.format_ !== ResourceFormat.R32Float) {
            const fmtName = ResourceFormat[connDepth.format_] ?? String(connDepth.format_);
            throw new RuntimeError(
                `${passName}: input 'rainOcclusionDepth' must have format R32Float, got ${fmtName}.`,
            );
        }
    }
    if (connMat && (connMat.type_ !== FieldType.RawBuffer || connMat.width < kRainOcclusionMatrixBytes)) {
        throw new RuntimeError(
            `${passName}: input 'rainOcclusionMatrix' must be a RawBuffer of at least ${kRainOcclusionMatrixBytes} bytes, got ${FieldType[connMat.type_]} (${connMat.width} B).`,
        );
    }
    if (requireMap && (!connDepth || !connMat)) {
        throw new RuntimeError(
            `${passName}: skyOcclusion 'OcclusionMap' requires both 'rainOcclusionDepth' and 'rainOcclusionMatrix' edges connected (from RainOcclusionMap).`,
        );
    }
}

/** Runtime validation of `rainOcclusionDepth` (single-layer, single-sample R32Float Texture2D) and `rainOcclusionMatrix` (>= 64 B). */
export function requireRainOcclusionResources(passName: string, rd: RenderData): { depth: Texture; matrix: NonNullable<ReturnType<RenderData["getBuffer"]>> } {
    const depth = rd.getTexture("rainOcclusionDepth");
    const matrix = rd.getBuffer("rainOcclusionMatrix");
    if (!depth || !matrix || matrix.size < kRainOcclusionMatrixBytes) {
        throw new RuntimeError(
            `${passName}: skyOcclusion 'OcclusionMap' requires connected 'rainOcclusionDepth' and 'rainOcclusionMatrix' (>= ${kRainOcclusionMatrixBytes} B).`,
        );
    }
    if (depth.type !== ResourceType.Texture2D || depth.sampleCount > 1 || depth.arraySize > 1 || depth.format !== ResourceFormat.R32Float) {
        throw new RuntimeError(
            `${passName}: input 'rainOcclusionDepth' must be a single-sampled non-array R32Float Texture2D, got ${ResourceType[depth.type]} ${ResourceFormat[depth.format]} (sampleCount=${depth.sampleCount}, arraySize=${depth.arraySize}).`,
        );
    }
    return { depth, matrix };
}

export class RainOcclusionMap extends RenderPass {
    private p: RainOcclusionMapParams = JSON.parse(JSON.stringify(kDefaults));
    private state: GraphicsState | null = null;
    private pipelineLayout: GPUPipelineLayout | null = null;
    private vars: ParameterBlock | null = null;
    private root: ShaderVar | null = null;
    private vao: Vao | null = null;
    private depth: Texture | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader("RainOcclusionMap", props);
        const box = reader.number("box", this.p.box, 4, 256);
        const resolution = reader.integer("resolution", this.p.resolution, 128, 2048);
        const upAxis = reader.vector3("upAxis", this.p.upAxis as Vector3, -1e6, 1e6);
        reader.rejectUnknown();
        if (Math.hypot(upAxis[0], upAxis[1], upAxis[2]) <= 1e-6) {
            throw new Error(`RainOcclusionMap: upAxis must be a non-zero vector, got ${JSON.stringify(upAxis)}`);
        }
        const resChanged = resolution !== this.p.resolution;
        this.p = { box, resolution, upAxis };
        if (resChanged) this.requestRecompile();
    }

    override getProperties(): Properties {
        return new Properties(JSON.parse(JSON.stringify(this.p)));
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Box (m)", this.p.box, 4, 256, 1, (v) => (this.p.box = v));
        ui.slider("Resolution", this.p.resolution, 128, 2048, 64, (v) => {
            const next = Math.round(v);
            if (next !== this.p.resolution) {
                this.p.resolution = next;
                this.requestRecompile();
            }
        });
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const S = this.p.resolution;
        r.addOutput("occlusionDepth", "Top-down orthographic rain occlusion depth (R32Float)")
            .texture2D(S, S)
            .format(ResourceFormat.R32Float)
            .bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource);
        r.addOutput("occlusionMatrix", "World-to-ortho-NDC matrix (64 B = 4 x float4)")
            .rawBuffer(kRainOcclusionMatrixBytes)
            .bindFlags(ResourceBindFlags.ShaderResource);
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.state = null;
        this.vao = null;
        this.vars = null;
        this.root = null;
        this.pipelineLayout = null;
    }

    private build(): void {
        const defines = this.scene!.getSceneDefines();
        defines.add("USE_ALPHA_TEST", 1);
        const program = this.device.programManager.createProgram(
            { path: kShaderFile, entryPoints: [{ name: "vsMain", type: ShaderType.Vertex }, { name: "psMain", type: ShaderType.Pixel }] },
            defines,
        );
        const version = program.getActiveVersion();
        const vs = version.getKernel("vsMain", ShaderType.Vertex);
        const ps = version.getKernel("psMain", ShaderType.Pixel);
        const bindings = mergeWgslBindings(vs.bindings, ps.bindings);
        this.vars = new ParameterBlock(this.device, version.reflection, bindings);
        this.root = makeRootVar(this.vars);

        const state = new GraphicsState(this.device).setKernels(vs, ps);
        state.setVao(this.getVao());
        state.setRasterizerState(RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.None)));
        state.setDepthStencilState(DepthStencilState.create(new DepthStencilStateDesc()));
        const groupIndices = this.vars.getGroupIndices();
        const maxGroup = groupIndices.length ? Math.max(...groupIndices) : -1;
        const layouts: GPUBindGroupLayout[] = [];
        for (let g = 0; g <= maxGroup; g++) {
            layouts.push(this.vars.getBindGroupLayout(g) ?? this.device.gpuDevice.createBindGroupLayout({ entries: [] }));
        }
        this.pipelineLayout = this.device.gpuDevice.createPipelineLayout({ bindGroupLayouts: layouts });
        this.state = state;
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

    /** Computes the texel-snapped top-down orthographic world-to-NDC matrix centered on scene.camera.position. */
    computeMatrix(): float4x4 {
        const scene = this.scene!;
        const camPos = scene.camera.getPosition();
        const pos: V3 = [camPos.x, camPos.y, camPos.z];
        const up = norm3([Number(this.p.upAxis[0]), Number(this.p.upAxis[1]), Number(this.p.upAxis[2])]);
        const f: V3 = [-up[0], -up[1], -up[2]]; // looking straight down along -upAxis
        const ref: V3 = Math.abs(f[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0];
        const lr = norm3(cross3(f, ref));
        const lu = cross3(lr, f);

        const radius = 0.5 * this.p.box;
        const texel = this.p.box / this.p.resolution;
        const cr = Math.round(dot3(pos, lr) / texel) * texel;
        const cu = Math.round(dot3(pos, lu) / texel) * texel;

        let dmin = dot3(pos, f) - radius;
        let dmax = dot3(pos, f) + radius;
        const b = scene.worldBounds;
        if (b) {
            for (let i = 0; i < 8; i++) {
                const corner: V3 = [i & 1 ? b.max[0] : b.min[0], i & 2 ? b.max[1] : b.min[1], i & 4 ? b.max[2] : b.min[2]];
                const d = dot3(corner, f);
                dmin = Math.min(dmin, d);
                dmax = Math.max(dmax, d);
            }
        }
        const range = Math.max(dmax - dmin, 1e-4);
        dmin -= range * 1e-3;
        const rangeP = (dmax - dmin) * (1 + 1e-3);

        const m = new float4x4();
        const setRow = (row: number, a: V3, s: number, o: number) => {
            m.data[row * 4 + 0] = a[0] * s;
            m.data[row * 4 + 1] = a[1] * s;
            m.data[row * 4 + 2] = a[2] * s;
            m.data[row * 4 + 3] = o;
        };
        setRow(0, lr, 1 / radius, -cr / radius);
        setRow(1, lu, 1 / radius, -cu / radius);
        setRow(2, f, 1 / rangeP, -dmin / rangeP);
        m.data[15] = 1;
        return m;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const depthOut = rd.getTexture("occlusionDepth");
        const matBuf = rd.getBuffer("occlusionMatrix");
        if (!depthOut || !matBuf) return;

        ctx.clearTexture(depthOut, [1, 1, 1, 1]);
        if (!this.scene) {
            ctx.updateBuffer(matBuf, float4x4.identity().data);
            return;
        }

        const viewProj = this.computeMatrix();
        ctx.updateBuffer(matBuf, viewProj.data);

        if (!this.state) this.build();
        if (!this.depth || this.depth.width !== depthOut.width || this.depth.height !== depthOut.height) {
            this.depth?.destroy();
            this.depth = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: depthOut.width,
                height: depthOut.height,
                format: ResourceFormat.D32Float,
                bindFlags: ResourceBindFlags.DepthStencil,
                name: "RainOcclusionMap::depth",
            });
        }
        ctx.clearDsv(this.depth.getDSV(), 1, 0);

        const fbo = new Fbo();
        fbo.attachColorTarget(depthOut, 0);
        fbo.attachDepthStencilTarget(this.depth);
        const state = this.state!;
        state.setFbo(fbo);
        const gso = state.getGSO(this.pipelineLayout!);
        const vao = state.getVao()!;
        const allDraws = this.scene.getMeshDrawData().draws;
        const draws = this.scene.hasAlphaBlend() || this.scene.hasUnlit() ? allDraws.filter((d) => !this.scene!.isAlphaBlendInstance(d.firstInstance) && !this.scene!.isUnlitInstance(d.firstInstance)) : allDraws;

        this.scene.bindShaderData(this.root!);
        this.root!["PerCascadeCB"]["gLightViewProj"] = viewProj;
        const groups = this.vars!.getGroupIndices().map((g) => ({ index: g, group: this.vars!.getBindGroup(g) }));

        const desc = fbo.getGpuRenderPassDescriptor();
        const tw = this.device.profilerHook?.passTimestampWrites();
        if (tw) desc.timestampWrites = tw;
        const pass = ctx.getEncoder().beginRenderPass(desc);
        pass.setPipeline(gso.gpuPipeline);
        vao.vertexBuffers.forEach((vb, i) => pass.setVertexBuffer(i, vb.gpuBuffer));
        pass.setIndexBuffer(vao.indexBuffer!.gpuBuffer, vao.getGpuIndexFormat());
        for (const { index, group } of groups) pass.setBindGroup(index, group);
        pass.setViewport(0, 0, depthOut.width, depthOut.height, 0, 1);
        for (const draw of draws) pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.baseVertex, draw.firstInstance);
        pass.end();
    }
}

registerRenderPass("RainOcclusionMap", (device, props) => new RainOcclusionMap(device, props), {
    desc: "Top-down orthographic depth map (R32F) + matrix for shared O(1) rain occlusion across RainLayer, Ripples, and SurfaceWetness",
});
