/**
 * Halftone: rotated-grid luminance halftone dots (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float halftone colour).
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
import { NprStageRunner, f32, gaussSupport } from "./NprStageRunner.js";

const kPassName = "Halftone";
const kShaderPath = "RenderPasses/Stylize/Halftone.cs.slang";

interface HalftoneParams {
    readonly cell: number;
    readonly angle: number;
    readonly strength: number;
}

const kDefaults: HalftoneParams = {
    cell: 8.0,
    angle: 0.4,
    strength: 0.9,
};

export class Halftone extends RenderPass {
    private mParams: HalftoneParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: HalftoneParams = {
            cell: reader.number("cell", cur.cell, 1, 128),
            angle: reader.number("angle", cur.angle, -Math.PI * 2, Math.PI * 2),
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
        r.addOutput("dst", "Halftone output")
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
        const cbParams = { cell: this.mParams.cell, angle: this.mParams.angle, strength: this.mParams.strength };
        const a = f32(this.mParams.angle);
        const rot = { ca: f32(Math.cos(a)), sa: f32(Math.sin(a)) };
        this.mRunner.resetFrame();
        const lum = this.mRunner.tex("lum", W, H);
        const tmp = this.mRunner.tex(`tmp${W}x${H}`, W, H);
        const s = f32(f32(f32(this.mParams.cell) * f32(0.3)) * scale);
        this.mRunner.run(ctx, [W, H], scale, cbParams, 4, rot, { t0: src }, lum, W, H);
        this.mRunner.run(ctx, [W, H], scale, cbParams, 1, { dim: [W, H], ...gaussSupport(s) }, { t0: lum }, tmp, W, H);
        this.mRunner.run(ctx, [W, H], scale, cbParams, 3, { dim: [W, H], ...gaussSupport(s), ...rot }, { t0: tmp, t1: src }, dst, W, H);
    }
}

registerRenderPass(kPassName, (d, p) => new Halftone(d, p), {
    desc: "Rotated-grid luminance halftone dots.",
});
