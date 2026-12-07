/**
 * Posterise: soft per-channel colour posterisation (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float posterised colour).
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
import { NprStageRunner, pyRound } from "./NprStageRunner.js";

const kPassName = "Posterise";
const kShaderPath = "RenderPasses/Stylize/Posterise.cs.slang";

interface PosteriseParams {
    readonly levels: number;
    readonly softness: number;
}

const kDefaults: PosteriseParams = {
    levels: 5,
    softness: 0.05,
};

export class Posterise extends RenderPass {
    private mParams: PosteriseParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: PosteriseParams = {
            levels: reader.number("levels", cur.levels, 2, 64),
            softness: reader.number("softness", cur.softness, 0, 1),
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
        r.addOutput("dst", "posterised colour")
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
        this.mRunner.resetFrame();
        this.mRunner.run(
            ctx,
            [W, H],
            W / 512,
            { levels: this.mParams.levels, softness: this.mParams.softness },
            0,
            { L: pyRound(this.mParams.levels) },
            { t0: src },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Posterise(d, p), {
    desc: "Soft per-channel colour posterisation.",
});
