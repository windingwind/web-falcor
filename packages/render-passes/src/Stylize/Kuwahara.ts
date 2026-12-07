/**
 * Kuwahara: softmax-weighted 4-quadrant Kuwahara painterly smoothing filter (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float Kuwahara-filtered colour).
 */
import {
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
import { NprStageRunner, ipx } from "./NprStageRunner.js";

const kPassName = "Kuwahara";
const kShaderPath = "RenderPasses/Stylize/Kuwahara.cs.slang";

interface KuwaharaParams {
    readonly radius: number;
}

const kDefaults: KuwaharaParams = {
    radius: 3,
};

export class Kuwahara extends RenderPass {
    private mParams: KuwaharaParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: KuwaharaParams = {
            radius: reader.roundedInteger("radius", cur.radius, 1, 16),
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
        r.addOutput("dst", "Kuwahara output")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src");
        const dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const W = dst.width;
        const H = dst.height;
        const scale = W / 512;
        this.mRunner.resetFrame();
        this.mRunner.run(
            ctx,
            [W, H],
            scale,
            { radius: this.mParams.radius },
            0,
            { r: ipx(this.mParams.radius, scale) },
            { t0: src },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Kuwahara(d, p), {
    desc: "Soft (softmax-weighted) 4-quadrant Kuwahara filter.",
});
