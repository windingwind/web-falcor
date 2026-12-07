/**
 * Xdog: extended Difference-of-Gaussians line darkening on luminance (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float XDoG-stylised colour).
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
import { NprStageRunner, f32 } from "./NprStageRunner.js";

const kPassName = "Xdog";
const kShaderPath = "RenderPasses/Stylize/Xdog.cs.slang";

interface XdogParams {
    readonly sigma: number;
    readonly threshold: number;
    readonly strength: number;
}

const kDefaults: XdogParams = {
    sigma: 1.2,
    threshold: 0.01,
    strength: 0.9,
};

export class Xdog extends RenderPass {
    private mParams: XdogParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: XdogParams = {
            sigma: reader.number("sigma", cur.sigma, 0.3, 10),
            threshold: reader.number("threshold", cur.threshold, -1, 1),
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
        r.addOutput("dst", "XDoG output")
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
        const cbParams = {
            p_sigma: this.mParams.sigma,
            threshold: this.mParams.threshold,
            strength: this.mParams.strength,
        };
        this.mRunner.resetFrame();
        const l = this.mRunner.tex("l", W, H);
        const b1 = this.mRunner.tex("b1", W, H);
        const b2 = this.mRunner.tex("b2", W, H);
        const s = f32(f32(this.mParams.sigma) * scale);
        this.mRunner.run(ctx, [W, H], scale, cbParams, 4, {}, { t0: src }, l, W, H);
        this.mRunner.blur2(ctx, [W, H], scale, cbParams, l, s, b1, W, H);
        this.mRunner.blur2(ctx, [W, H], scale, cbParams, l, f32(f32(1.6) * s), b2, W, H);
        this.mRunner.run(ctx, [W, H], scale, cbParams, 3, {}, { t0: src, t1: b1, t2: b2 }, dst, W, H);
    }
}

registerRenderPass(kPassName, (d, p) => new Xdog(d, p), {
    desc: "XDoG-style luminance Difference-of-Gaussians line darkening.",
});
