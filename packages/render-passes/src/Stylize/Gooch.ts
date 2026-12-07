/**
 * Gooch: cool-to-warm NPR shading (A428 / N2).
 *
 * Inputs:  src (colour), shading (white-diffuse shading in r).
 * Outputs: dst (RGBA32Float Gooch-shaded colour).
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
import { NprStageRunner } from "./NprStageRunner.js";

const kPassName = "Gooch";
const kShaderPath = "RenderPasses/Stylize/Gooch.cs.slang";

interface GoochParams {
    readonly cool: number;
    readonly warm: number;
    readonly strength: number;
}

const kDefaults: GoochParams = {
    cool: 0.5,
    warm: 0.5,
    strength: 0.7,
};

export class Gooch extends RenderPass {
    private mParams: GoochParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: GoochParams = {
            cool: reader.number("cool", cur.cool, 0, 2),
            warm: reader.number("warm", cur.warm, 0, 2),
            strength: reader.number("strength", cur.strength, 0, 1),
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
        r.addInput("shading", "white-diffuse shading (r)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "Gooch output")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src");
        const shading = rd.getTexture("shading");
        const dst = rd.getTexture("dst");
        if (!src || !shading || !dst) return;
        const W = dst.width;
        const H = dst.height;
        this.mRunner.resetFrame();
        this.mRunner.run(
            ctx,
            [W, H],
            W / 512,
            { cool: this.mParams.cool, warm: this.mParams.warm, strength: this.mParams.strength },
            0,
            {},
            { t0: src, t1: shading },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Gooch(d, p), {
    desc: "Gooch cool-to-warm NPR shading.",
});
