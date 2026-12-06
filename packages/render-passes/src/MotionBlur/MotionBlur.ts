/**
 * MotionBlur: post-process motion blur from screen-space motion vectors with the reconstruction filter of
 * McGuire, Hennessy, Bukowski and Osman (2012, "A Reconstruction Filter for Plausible Motion Blur"):
 * tile-max velocity (tileSize x tileSize), 3x3 neighbour max, then a jittered gather of sampleCount taps along the
 * neighbourhood's dominant velocity with soft depth comparison (foreground/background) and cone/cylinder weights.
 * Native Falcor 8 has no motion-blur pass; this is a web-falcor addition.
 *
 * Inputs : color (linear colour), mvec (GBufferRaster/GBufferRT mvec: previous minus current position in UV units),
 *          posW (GBuffer posW, w = 0: no geometry; view depth = (posW - camera position) . camera forward),
 *          viewDepth (optional R32Float GBufferRaster/GBufferRT.viewDepth, 0 on miss).
 * Outputs: dst (RGBA32Float).
 * The blur spans the motion during an exposure of `shutter` frame intervals centred on the current frame
 * (half-extent V = 0.5 * shutter * mvec * frameDim pixels, clamped to tileSize). Sky/background pixels (posW.w == 0)
 * reproject their world ray at infinity through the previous camera viewProj (C4), so camera rotation blurs the sky
 * while pure translation keeps sky velocity at zero. Tiles are classified into static, uniform-velocity, and mixed
 * neighborhoods (Guertin et al. 2014 / McGuire 2012).
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    Texture,
    float4x4,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { cameraFrame } from "../DepthOfField/DepthOfField.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/MotionBlur/MotionBlur.cs.slang";

export class MotionBlur extends RenderPass {
    private p = { shutter: 0.5, tileSize: 20, sampleCount: 15, softZ: 0.02, noise: true };
    private tilePass: ComputePass | null = null;
    private neighborPass: ComputePass | null = null;
    private gatherPass: ComputePass | null = null;
    private passUseViewDepth: boolean | null = null;
    private tileMax: Texture | null = null;
    private neighborMax: Texture | null = null;
    private frame = 0;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader("MotionBlur", props);
        const shutter = reader.number("shutter", this.p.shutter, 0, 100);
        const tileSize = reader.roundedInteger("tileSize", this.p.tileSize, 1, 256);
        const sampleCount = reader.roundedInteger("sampleCount", this.p.sampleCount, 1, 256);
        const softZ = reader.number("softZ", this.p.softZ, 0, 100);
        const noise = reader.boolean("noise", this.p.noise);
        reader.rejectUnknown();

        this.p = { shutter, tileSize, sampleCount, softZ, noise };
    }

    override getProperties(): Properties {
        return new Properties({ ...this.p });
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Shutter (frames)", this.p.shutter, 0, 2, 0.01, (v) => (this.p.shutter = v));
        ui.slider("Tile size / max blur (px)", this.p.tileSize, 2, 64, 1, (v) => (this.p.tileSize = v));
        ui.slider("Samples", this.p.sampleCount, 3, 63, 2, (v) => (this.p.sampleCount = v));
        ui.slider("Soft depth (relative)", this.p.softZ, 0.001, 0.5, 0.001, (v) => (this.p.softZ = v));
        ui.checkbox("Noise", this.p.noise, (v) => (this.p.noise = v));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("color", "Linear colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("mvec", "Screen-space motion vectors (UV units, previous - current)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("posW", "World position (w = 0: background)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewDepth", "Optional camera-axis view depth (R32Float, 0 on miss)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("dst", "Motion-blurred colour")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    private tex(old: Texture | null, w: number, h: number, name: string): Texture {
        if (old && old.width === w && old.height === h) return old;
        return new Texture(this.device, {
            type: ResourceType.Texture2D, width: w, height: h, format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource, name,
        });
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const color = rd.getTexture("color");
        const mvec = rd.getTexture("mvec");
        const posW = rd.getTexture("posW");
        const viewDepth = rd.getTexture("viewDepth");
        const dst = rd.getTexture("dst");
        if (!color || !mvec || !posW || !dst) return;
        const useViewDepth = viewDepth !== undefined;
        const W = dst.width, H = dst.height;
        const K = Math.max(2, Math.round(this.p.tileSize));
        const TW = Math.ceil(W / K), TH = Math.ceil(H / K);
        this.tileMax = this.tex(this.tileMax, TW, TH, "MotionBlur::tileMax");
        this.neighborMax = this.tex(this.neighborMax, TW, TH, "MotionBlur::neighborMax");
        if (!this.tilePass || this.passUseViewDepth !== useViewDepth) {
            const defines = useViewDepth ? { USE_VIEW_DEPTH: 1 } : undefined;
            this.tilePass = ComputePass.create(this.device, { path: kShaderFile, csEntry: "tileMaxMain", defines });
            this.neighborPass = ComputePass.create(this.device, { path: kShaderFile, csEntry: "neighborMaxMain", defines });
            this.gatherPass = ComputePass.create(this.device, { path: kShaderFile, csEntry: "gatherMain", defines });
            this.passUseViewDepth = useViewDepth;
        }
        const [camPos, camFwd] = cameraFrame(this.scene);
        const camData = this.scene?.camera.getData();
        const camU = camData ? [camData.cameraU.x, camData.cameraU.y, camData.cameraU.z] : [1, 0, 0];
        const camV = camData ? [camData.cameraV.x, camData.cameraV.y, camData.cameraV.z] : [0, 1, 0];
        const camW = camData ? [camData.cameraW.x, camData.cameraW.y, camData.cameraW.z] : [0, 0, -1];
        const prevVP = camData ? camData.prevViewProjMatNoJitter : new float4x4();
        const hasSkyReproj = camData ? 1 : 0;
        const passes = [this.tilePass, this.neighborPass!, this.gatherPass!];
        for (const pass of passes) {
            const cb = pass.getRootVar()["CB"]!;
            cb["gFrameDim"] = [W, H];
            cb["gTileDim"] = [TW, TH];
            cb["gTileSize"] = K;
            cb["gHalfExtentScale"] = 0.5 * this.p.shutter;
            cb["gSampleCount"] = Math.max(3, Math.round(this.p.sampleCount) | 1);
            cb["gSoftZ"] = this.p.softZ;
            cb["gNoise"] = this.p.noise ? 1 : 0;
            cb["gFrame"] = this.frame;
            cb["gHasSkyReproj"] = hasSkyReproj;
            cb["gCamPos"] = camPos;
            cb["gCamFwd"] = camFwd;
            cb["gCamU"] = camU;
            cb["gCamV"] = camV;
            cb["gCamW"] = camW;
            cb["gPrevViewProj"] = prevVP;
        }
        // Every kernel sees every resource; slots a kernel doesn't use get a read-only stand-in, never its own output.
        const bind = (pass: ComputePass, tileIn: Texture, out: Texture) => {
            const root = pass.getRootVar();
            root["gColor"] = color;
            root["gMvec"] = mvec;
            root["gPosW"] = posW;
            if (useViewDepth) root["gViewDepth"] = viewDepth!;
            root["gTileIn"] = tileIn;
            root["gOut"] = out;
        };
        bind(this.tilePass, color, this.tileMax);
        this.tilePass.execute(ctx, TW, TH);
        bind(this.neighborPass!, this.tileMax, this.neighborMax);
        this.neighborPass!.execute(ctx, TW, TH);
        bind(this.gatherPass!, this.neighborMax, dst);
        this.gatherPass!.execute(ctx, W, H);
        this.frame++;
    }
}

registerRenderPass("MotionBlur", (device, props) => new MotionBlur(device, props), { desc: "Motion blur from motion vectors (McGuire 2012 reconstruction)" });
