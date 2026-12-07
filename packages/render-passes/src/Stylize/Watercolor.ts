/**
 * Watercolor: wet-edge blur, pigment edge darkening, paper + granulation noise (A428 / N2).
 *
 * Inputs:  src (colour), depth (normalised depth r), normal (normal rgb).
 * Outputs: dst (RGBA32Float watercolour colour).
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

const kPassName = "Watercolor";
const kShaderPath = "RenderPasses/Stylize/Watercolor.cs.slang";

interface WatercolorParams {
    readonly wetness: number;
    readonly edge: number;
    readonly paper: number;
    readonly granulation: number;
    readonly grain_scale: number;
    readonly strength: number;
}

const kDefaults: WatercolorParams = {
    wetness: 2.5,
    edge: 0.6,
    paper: 0.5,
    granulation: 0.5,
    grain_scale: 5.0,
    strength: 1.0,
};

export class Watercolor extends RenderPass {
    private mParams: WatercolorParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: WatercolorParams = {
            wetness: reader.finiteNumber("wetness", cur.wetness, 0.1, 24.0),
            edge: reader.finiteNumber("edge", cur.edge, 0.0, 2.0),
            paper: reader.finiteNumber("paper", cur.paper, 0.0, 2.0),
            granulation: reader.finiteNumber("granulation", cur.granulation, 0.0, 2.0),
            grain_scale: reader.finiteNumber("grain_scale", cur.grain_scale, 0.5, 64.0),
            strength: reader.finiteNumber("strength", cur.strength, 0.0, 1.0),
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
        r.addInput("depth", "normalised depth (r)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("normal", "normal (rgb)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "Watercolor output")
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
        const W = dst.width;
        const H = dst.height;
        const scale = W / 512;
        const frameDim = [W, H] as const;
        const cbParams = {
            wetness: this.mParams.wetness,
            edge: this.mParams.edge,
            paper: this.mParams.paper,
            granulation: this.mParams.granulation,
            grain_scale: this.mParams.grain_scale,
            strength: this.mParams.strength,
        };
        const s = f32(f32(this.mParams.wetness) * scale);
        const gs = f32(this.mParams.grain_scale);
        const w2 = Math.max(1, Math.floor(W / 2));
        const h2 = Math.max(1, Math.floor(H / 2));
        const r3 = (v: number) => f32(Math.round(v * 1000) / 1000);
        const cells = {
            cP0: r3(8 * gs),
            cP1: r3((8 * gs) / 2),
            cP2: r3((8 * gs) / 4),
            cG: r3(gs),
            cN: r3(Math.max(1, gs / 3)),
        };

        this.mRunner.resetFrame();
        const c = this.mRunner.tex("c", W, H);
        const cb = this.mRunner.tex("cb", W, H);
        const l2 = this.mRunner.tex("l2", w2, h2);
        const lb = this.mRunner.tex("lb", w2, h2);
        const e = this.mRunner.tex("e", W, H);
        const eb = this.mRunner.tex("eb", W, H);

        // Stage 1: colour preparation
        this.mRunner.run(ctx, frameDim, scale, cbParams, 4, {}, { t0: src }, c, W, H);
        // Stage 2: wet colour blur
        this.mRunner.blur2(ctx, frameDim, scale, cbParams, c, s, cb, W, H);
        // Stage 3: half-res luminance pool + blur
        this.mRunner.run(ctx, frameDim, scale, cbParams, 5, { dim: [w2, h2] }, { t0: cb }, l2, w2, h2);
        this.mRunner.blur2(ctx, frameDim, scale, cbParams, l2, s, lb, w2, h2);
        // Stage 4: geometry edges + blur
        this.mRunner.run(ctx, frameDim, scale, cbParams, 6, {}, { t1: depth, t2: normal }, e, W, H);
        this.mRunner.blur2(ctx, frameDim, scale, cbParams, e, f32(0.5 * s), eb, W, H);
        // Stage 5: pigment pooling, paper grain, granulation composite
        this.mRunner.run(
            ctx,
            frameDim,
            scale,
            cbParams,
            7,
            { hdim: [w2, h2], ...cells },
            { t0: src, t1: cb, t2: lb, t3: eb },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Watercolor(d, p), {
    desc: "Watercolour stylization (wet blur, edge darkening, paper and granulation noise).",
});
