/**
 * Lut: 3D-LUT colour grading look (17^3 lattice, trilinear interpolation; A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float graded colour).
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

const kPassName = "Lut";
const kShaderPath = "RenderPasses/Stylize/Lut.cs.slang";

export const kLutLookNames = [
    "teal_orange",
    "bleach_bypass",
    "sepia",
    "cross_process",
    "mono",
    "warm",
    "cool",
] as const;

export type LutLookName = (typeof kLutLookNames)[number];

interface LutParams {
    readonly name: LutLookName;
    readonly strength: number;
}

const kDefaults: LutParams = {
    name: "teal_orange",
    strength: 1.0,
};

function parseLookName(value: unknown): LutLookName {
    if (typeof value === "string" && (kLutLookNames as readonly string[]).includes(value)) {
        return value as LutLookName;
    }
    throw new Error(`expected one of ${kLutLookNames.join(", ")}, got ${JSON.stringify(value)}`);
}

export class Lut extends RenderPass {
    private mParams: LutParams = { ...kDefaults };
    private readonly mRunner: NprStageRunner;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRunner = new NprStageRunner(device, kPassName, kShaderPath);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: LutParams = {
            name: reader.structured("name", cur.name, parseLookName),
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
        r.addOutput("dst", "LUT graded colour")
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
        const nameId = kLutLookNames.indexOf(this.mParams.name);
        this.mRunner.resetFrame();
        this.mRunner.run(
            ctx,
            [W, H],
            W / 512,
            { nameId, strength: this.mParams.strength },
            0,
            {},
            { t0: src },
            dst,
            W,
            H,
        );
    }
}

registerRenderPass(kPassName, (d, p) => new Lut(d, p), {
    desc: "3D-LUT colour grading look (17^3 lattice, trilinear interpolation).",
});
