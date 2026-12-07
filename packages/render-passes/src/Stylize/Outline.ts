/**
 * Outline: depth and normal discontinuity edge outlines composited over the image (A428 / N2).
 *
 * Inputs:  src (colour), depth (normalised depth in r, far = 1), normal (world/view normal rgb).
 * Outputs: dst (RGBA32Float outlined colour).
 */
import {
    ComputePass,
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

const kPassName = "Outline";
const kShaderPath = "RenderPasses/Stylize/Outline.cs.slang";

interface OutlineParams {
    readonly threshold: number;
    readonly thickness: number;
    readonly opacity: number;
    readonly color: number;
}

const kDefaults: OutlineParams = {
    threshold: 0.15,
    thickness: 1,
    opacity: 1.0,
    color: 0.05,
};

export class Outline extends RenderPass {
    private mParams: OutlineParams = { ...kDefaults };
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: OutlineParams = {
            threshold: reader.number("threshold", cur.threshold, 0, 10),
            thickness: reader.number("thickness", cur.thickness, 0.25, 16),
            opacity: reader.number("opacity", cur.opacity, 0, 1),
            color: reader.number("color", cur.color, 0, 1),
        };
        reader.rejectUnknown();
        this.mParams = next;
    }

    override getProperties(): Properties {
        return new Properties({ ...this.mParams });
    }

    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("src", "colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("depth", "normalised depth (r), far = 1").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("normal", "normal (rgb)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "outlined colour")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src");
        const depth = rd.getTexture("depth");
        const normal = rd.getTexture("normal");
        const dst = rd.getTexture("dst");
        if (!src || !depth || !normal || !dst) return;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderPath });
        const scale = dst.width / 512;
        const k = 2 * Math.max(1, Math.round(this.mParams.thickness * scale)) - 1;
        const root = this.mPass.getRootVar();
        root["CB"]["frameDim"] = [dst.width, dst.height];
        root["CB"]["threshold"] = this.mParams.threshold;
        root["CB"]["halfK"] = (k - 1) >> 1;
        root["CB"]["opacity"] = this.mParams.opacity;
        root["CB"]["color"] = this.mParams.color;
        root["CB"]["scale"] = scale;
        root["src"] = src;
        root["depth"] = depth;
        root["normal"] = normal;
        root["dst"] = dst;
        this.mPass.execute(ctx, dst.width, dst.height);
    }
}

registerRenderPass(kPassName, (d, p) => new Outline(d, p), {
    desc: "Depth and normal discontinuity edge outlines composited over colour.",
});
