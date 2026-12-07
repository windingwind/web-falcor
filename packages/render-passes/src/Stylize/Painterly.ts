/**
 * Painterly: structure-tensor LIC + brush-streak noise painterly stylization (A428 / N2).
 *
 * Inputs:  src (colour), normal (world/view normal rgb).
 * Outputs: dst (RGBA32Float painterly colour).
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

const kPassName = "Painterly";
const kShaderPath = "RenderPasses/Stylize/Painterly.cs.slang";

interface PainterlyParams {
    readonly length: number;
    readonly smooth: number;
    readonly texture: number;
    readonly strength: number;
}

const kDefaults: PainterlyParams = {
    length: 8.0,
    smooth: 4.0,
    texture: 0.5,
    strength: 1.0,
};

export class Painterly extends RenderPass {
    private mParams: PainterlyParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: PainterlyParams = {
            length: reader.finiteNumber("length", cur.length, 0.5, 64.0),
            smooth: reader.finiteNumber("smooth", cur.smooth, 0.0, 32.0),
            texture: reader.finiteNumber("texture", cur.texture, 0.0, 2.0),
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
        r.addInput("normal", "normal (rgb)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "Painterly output")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src");
        const normal = rd.getTexture("normal");
        const dst = rd.getTexture("dst");
        if (!src || !normal || !dst) return;
        const W = dst.width;
        const H = dst.height;
        const scale = W / 512;
        const frameDim = [W, H] as const;
        const cbParams = {
            p_length: this.mParams.length,
            p_smooth: this.mParams.smooth,
            p_texture: this.mParams.texture,
            strength: this.mParams.strength,
        };
        const w2 = Math.max(1, Math.floor(W / 2));
        const h2 = Math.max(1, Math.floor(H / 2));
        const L = f32(this.mParams.length);
        const nh = Math.ceil(L / 3);

        this.mRunner.resetFrame();
        const J = this.mRunner.tex("J", W, H);
        const J2 = this.mRunner.tex("J2", w2, h2);
        const JB = this.mRunner.tex("JB", w2, h2);
        const S = this.mRunner.tex("S", W, H);

        // Stage 1: structure tensor (E, F, G)
        this.mRunner.run(ctx, frameDim, scale, cbParams, 4, {}, { t0: src, t1: normal }, J, W, H);
        // Stage 2: 2x average pool
        this.mRunner.run(ctx, frameDim, scale, cbParams, 5, { dim: [w2, h2] }, { t0: J }, J2, w2, h2);
        // Stage 3: smooth tensor field
        this.mRunner.blur2(ctx, frameDim, scale, cbParams, J2, f32(f32(f32(this.mParams.smooth) * scale) / 2), JB, w2, h2);
        // Stage 4: luminance + value noise
        this.mRunner.run(ctx, frameDim, scale, cbParams, 6, {}, { t0: src }, S, W, H);
        // Stage 5: LIC integration + brush streaks
        this.mRunner.run(
            ctx,
            frameDim,
            scale,
            cbParams,
            7,
            { hdim: [w2, h2], nh, sig: f32(L / 3), sqk: f32(Math.sqrt(2 * nh + 1)) },
            { t0: src, t1: JB, t2: S },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Painterly(d, p), {
    desc: "Painterly strokes (structure-tensor LIC + brush-streak noise).",
});
