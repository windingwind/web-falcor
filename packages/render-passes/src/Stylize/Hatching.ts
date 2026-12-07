/**
 * Hatching: screen-space luminance-driven hatching and cross-hatching (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float hatched colour).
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

const kPassName = "Hatching";
const kShaderPath = "RenderPasses/Stylize/Hatching.cs.slang";

interface HatchingParams {
    readonly angle: number;
    readonly period: number;
    readonly strength: number;
    readonly cross: number;
}

const kDefaults: HatchingParams = {
    angle: 0.8,
    period: 8.0,
    strength: 0.8,
    cross: 0.5,
};

export class Hatching extends RenderPass {
    private mParams: HatchingParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: HatchingParams = {
            angle: reader.number("angle", cur.angle, -Math.PI * 2, Math.PI * 2),
            period: reader.number("period", cur.period, 1, 128),
            strength: reader.number("strength", cur.strength, 0, 1),
            cross: reader.number("cross", cur.cross, 0, 1),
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
        r.addOutput("dst", "Hatching output")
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
        const a = f32(this.mParams.angle);
        this.mRunner.resetFrame();
        this.mRunner.run(
            ctx,
            [W, H],
            W / 512,
            {
                angle: this.mParams.angle,
                period: this.mParams.period,
                strength: this.mParams.strength,
                p_cross: this.mParams.cross,
            },
            0,
            { ca: f32(Math.cos(a)), sa: f32(Math.sin(a)) },
            { t0: src },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Hatching(d, p), {
    desc: "Luminance-driven screen-space hatching and cross-hatching.",
});
