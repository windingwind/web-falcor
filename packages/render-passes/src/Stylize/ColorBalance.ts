/**
 * ColorBalance: saturation, colour temperature, and green-magenta tint grading (A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float colour-balanced colour).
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

const kPassName = "ColorBalance";
const kShaderPath = "RenderPasses/Stylize/ColorBalance.cs.slang";

interface ColorBalanceParams {
    readonly saturation: number;
    readonly temperature: number;
    readonly tint: number;
}

const kDefaults: ColorBalanceParams = {
    saturation: 1.0,
    temperature: 0.0,
    tint: 0.0,
};

export class ColorBalance extends RenderPass {
    private mParams: ColorBalanceParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: ColorBalanceParams = {
            saturation: reader.finiteNumber("saturation", cur.saturation, 0.0, 4.0),
            temperature: reader.finiteNumber("temperature", cur.temperature, -1.0, 1.0),
            tint: reader.finiteNumber("tint", cur.tint, -1.0, 1.0),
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
        r.addOutput("dst", "ColorBalance output")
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
                saturation: this.mParams.saturation,
                temperature: this.mParams.temperature,
                tint: this.mParams.tint,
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

registerRenderPass(kPassName, (d, p) => new ColorBalance(d, p), {
    desc: "Saturation, temperature, and tint colour balance.",
});
