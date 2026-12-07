/**
 * Curves: lift / gamma / gain tonal curve grading (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float curve-graded colour).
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

const kPassName = "Curves";
const kShaderPath = "RenderPasses/Stylize/Curves.cs.slang";

interface CurvesParams {
    readonly lift: number;
    readonly gamma: number;
    readonly gain: number;
}

const kDefaults: CurvesParams = {
    lift: 0.0,
    gamma: 1.0,
    gain: 1.0,
};

export class Curves extends RenderPass {
    private mParams: CurvesParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: CurvesParams = {
            lift: reader.finiteNumber("lift", cur.lift, -1.0, 1.0),
            gamma: reader.finiteNumber("gamma", cur.gamma, 0.1, 5.0),
            gain: reader.finiteNumber("gain", cur.gain, 0.0, 4.0),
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
        r.addOutput("dst", "Curves output")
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
            {
                lift: this.mParams.lift,
                gamma: this.mParams.gamma,
                gain: this.mParams.gain,
            },
            0,
            {},
            { t0: src },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Curves(d, p), {
    desc: "Lift, gamma, and gain tonal curves.",
});
