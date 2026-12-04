/**
 * AutoExposureMeanPass: Falcor's ToneMapper auto exposure as a graph node (A188, P0-6; it was a hidden sub-pass of
 * ToneMapper). Upstream Luminance.ps.slang writes log2 luminance (BT.601 weights) into a power-of-two texture, the mip
 * chain averages it, and exposure = 0.042 / exp2(mean). No histogram, EV clamp or adaptation: use
 * AutoExposureHistogramPass for that; this node reproduces native ToneMapper(autoExposure = true) images.
 *
 * Input : color (linear HDR).
 * Output: exposure (1 x 1 RGBA32Float) = (linear exposure, equivalent EV100 = log2(1 / (1.2 * exposure)),
 *         mean luminance, 0). Connect it to ToneMapper.exposure (ToneMapper autoExposure = true).
 * No properties.
 */

import {
    ComputePass,
    Fbo,
    FullScreenPass,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    Texture,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "AutoExposureMeanPass";
const kLuminanceFile = "RenderPasses/ToneMapper/Luminance.ps.slang";
const kResolveFile = "RenderPasses/AutoExposure/AutoExposureMean.cs.slang";

export class AutoExposureMeanPass extends RenderPass {
    private mLuminancePass: FullScreenPass | null = null;
    private mResolve: ComputePass | null = null;
    private mLuminanceTex: Texture | null = null;
    private mLuminanceFbo = new Fbo();

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        new PropertyReader(kPassName, props).rejectUnknown();
    }

    override getProperties(): Properties {
        return new Properties({});
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("color", "Linear HDR colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("exposure", "1x1: linear exposure, equivalent EV100, mean luminance")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    /** Mirrors ToneMapper::createLuminanceFbo: the largest power of two not above the source size, full mip chain. */
    private luminanceTarget(src: Texture): Texture {
        const w = 1 << Math.floor(Math.log2(src.width));
        const h = 1 << Math.floor(Math.log2(src.height));
        // Upstream uses R32Float for fp32 sources; linear-filtering r32float needs float32-filterable.
        const format = this.device.hasFeature("float32-filterable") ? ResourceFormat.R32Float : ResourceFormat.R16Float;
        const current = this.mLuminanceTex;
        if (current && current.width === w && current.height === h && current.format === format) return current;
        this.mLuminanceTex = new Texture(this.device, {
            type: ResourceType.Texture2D,
            width: w,
            height: h,
            format,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget,
            name: `${kPassName}::luminance`,
        });
        this.mLuminanceFbo.attachColorTarget(this.mLuminanceTex, 0);
        return this.mLuminanceTex;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color")!;
        const exposure = renderData.getTexture("exposure")!;
        const luminance = this.luminanceTarget(color);

        this.mLuminancePass ??= FullScreenPass.create(this.device, { path: kLuminanceFile });
        const lumRoot = this.mLuminancePass.getRootVar();
        lumRoot["gColorTex"] = color;
        lumRoot["gColorSampler"] = this.device.createSampler();
        this.mLuminancePass.execute(ctx, this.mLuminanceFbo);
        luminance.generateMips(ctx);

        this.mResolve ??= ComputePass.create(this.device, { path: kResolveFile, csEntry: "main" });
        const root = this.mResolve.getRootVar();
        root["gLuminanceTex"] = luminance;
        root["gLuminanceTexSampler"] = this.device.createSampler();
        root["gExposure"] = exposure;
        this.mResolve.execute(ctx, 1);
    }
}

registerRenderPass("AutoExposureMeanPass", (device, props) => new AutoExposureMeanPass(device, props), {
    desc: "Falcor's log-luminance mean auto exposure (key 0.042, no clamp or adaptation); feeds ToneMapper.exposure",
});
