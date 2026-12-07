/**
 * Sketch: jittered multi-stroke pencil/ink sketch lines (A428 / N2).
 *
 * Inputs:  src (colour), depth (normalised depth r), normal (normal rgb).
 * Outputs: dst (RGBA32Float sketch colour).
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
import { NprStageRunner, ipx, pyRound } from "./NprStageRunner.js";

const kPassName = "Sketch";
const kShaderPath = "RenderPasses/Stylize/Sketch.cs.slang";

interface SketchParams {
    readonly strokes: number;
    readonly jitter: number;
    readonly threshold: number;
    readonly wash: number;
    readonly strength: number;
}

const kDefaults: SketchParams = {
    strokes: 2,
    jitter: 1.5,
    threshold: 0.1,
    wash: 0.5,
    strength: 1.0,
};

export class Sketch extends RenderPass {
    private mParams: SketchParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: SketchParams = {
            strokes: reader.roundedInteger("strokes", cur.strokes, 1, 8),
            jitter: reader.finiteNumber("jitter", cur.jitter, 0.0, 16.0),
            threshold: reader.finiteNumber("threshold", cur.threshold, 0.001, 2.0),
            wash: reader.finiteNumber("wash", cur.wash, 0.0, 1.0),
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
        r.addOutput("dst", "Sketch output")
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
            strokes: this.mParams.strokes,
            jitter: this.mParams.jitter,
            threshold: this.mParams.threshold,
            wash: this.mParams.wash,
            strength: this.mParams.strength,
        };
        const k = 2 * ipx(1, scale) - 1;

        this.mRunner.resetFrame();
        const e = this.mRunner.tex("e", W, H);
        const e2 = this.mRunner.tex("e2", W, H);

        // Stage 1: edge field
        this.mRunner.run(ctx, frameDim, scale, cbParams, 4, {}, { t0: src, t1: depth, t2: normal }, e, W, H);
        // Stage 2: optional max-pool dilation
        if (k > 1) {
            this.mRunner.run(ctx, frameDim, scale, cbParams, 5, { r: (k - 1) >> 1 }, { t0: e }, e2, W, H);
        }
        // Stage 3: jittered multi-stroke composite
        this.mRunner.run(
            ctx,
            frameDim,
            scale,
            cbParams,
            6,
            { ns: Math.max(1, pyRound(this.mParams.strokes)) },
            { t0: src, t1: k > 1 ? e2 : e },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Sketch(d, p), {
    desc: "Jittered multi-stroke sketch lines.",
});
