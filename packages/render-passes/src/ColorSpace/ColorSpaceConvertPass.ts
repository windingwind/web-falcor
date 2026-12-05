/**
 * ColorSpaceConvertPass: linear RGB colour-space conversion as a graph node (A220, audit §6).
 *
 * Input : src (float colour, linear, in `from`).
 * Output: dst (same size, `outputFormat`), linear in `to`; alpha unchanged. Per-texel 3x3 only (ColorSpaces.ts derives
 *         it from primaries and white points with Bradford adaptation); no transfer function, no gamut clipping
 *         (out-of-gamut values stay negative; NaN and Inf pass through).
 *
 * Properties (all validated; unknown names throw and leave the pass unchanged):
 *   from, to      : Rec709 | Rec2020 | DisplayP3 | ACEScg | ACES2065_1. Defaults Rec709 -> ACEScg. from == to is an
 *                   error: an identity node is a graph mistake, not a feature.
 *   outputFormat  : RGBA16Float (default) | RGBA32Float. Float only: conversions leave [0, 1] and an unorm or sRGB
 *                   target would silently clip or re-encode.
 * The pass declares its colour space only through these properties. The engine's working space stays linear Rec.709
 * (R6: it assumes no neighbour); use one node to enter another space for grading and a second to come back.
 */

import {
    FieldType,
    FullScreenPass,
    Fbo,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    RuntimeError,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { ColorSpace, colorSpaceMatrix } from "./ColorSpaces.js";

const kPassName = "ColorSpaceConvertPass";
const kShaderFile = "RenderPasses/ColorSpace/ColorSpaceConvert.ps.slang";

/** Float targets only (see the header). */
export const kColorSpaceConvertFormats = [ResourceFormat.RGBA16Float, ResourceFormat.RGBA32Float] as const;

export class ColorSpaceConvertPass extends RenderPass {
    private mFrom = ColorSpace.Rec709;
    private mTo = ColorSpace.ACEScg;
    private mOutputFormat = ResourceFormat.RGBA16Float;
    private pass: FullScreenPass | null = null;
    private fbo = new Fbo();

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        const from = reader.enumeration("from", this.mFrom, ColorSpace);
        const to = reader.enumeration("to", this.mTo, ColorSpace);
        const outputFormat = reader.enumeration("outputFormat", this.mOutputFormat, ResourceFormat);
        reader.rejectUnknown();
        if (from === to) throw new RuntimeError(`${kPassName}: 'from' and 'to' are both ${ColorSpace[from]}; remove the node instead of converting a space to itself`);
        if (!(kColorSpaceConvertFormats as readonly ResourceFormat[]).includes(outputFormat)) {
            throw new RuntimeError(`${kPassName}: outputFormat must be RGBA16Float or RGBA32Float, got ${ResourceFormat[outputFormat]}`);
        }
        if (outputFormat !== this.mOutputFormat) this.requestRecompile(); // reflected I/O changes
        this.mFrom = from;
        this.mTo = to;
        this.mOutputFormat = outputFormat;
    }

    override getProperties(): Properties {
        return new Properties({ from: ColorSpace[this.mFrom]!, to: ColorSpace[this.mTo]!, outputFormat: ResourceFormat[this.mOutputFormat]! });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("src", `Linear colour in ${ColorSpace[this.mFrom]}`).bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", `Linear colour in ${ColorSpace[this.mTo]}`)
            .texture2D(w, h)
            .format(this.mOutputFormat)
            .bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource);
        return r;
    }

    /** src must be a single-layer single-sample float Texture2D of the output size (the shader loads texel for texel). */
    override compile(_ctx: RenderContext, compileData: CompileData): void {
        const field = compileData.connectedResources?.getField("src");
        if (!field) return; // unconnected: the graph reports the missing required input
        const [w, h] = [field.width || compileData.defaultTexDims[0], field.height || compileData.defaultTexDims[1]];
        const layers = field.arraySize || 1, samples = field.sampleCount || 1;
        const floating = [ResourceFormat.RGBA16Float, ResourceFormat.RGBA32Float, ResourceFormat.R11G11B10Float].includes(field.format_);
        if (field.type_ !== FieldType.Texture2D || layers !== 1 || samples !== 1 || !floating) {
            throw new RuntimeError(`${kPassName}: 'src' must be a single-layer single-sample float Texture2D (RGBA16Float, RGBA32Float or R11G11B10Float), got ${FieldType[field.type_]} layers=${layers} samples=${samples} ${ResourceFormat[field.format_]}`);
        }
        const [dw, dh] = compileData.defaultTexDims;
        if (w !== dw || h !== dh) throw new RuntimeError(`${kPassName}: 'src' is ${w}x${h} but the output is ${dw}x${dh}; this node does not resample`);
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const src = renderData.getTexture("src")!;
        const dst = renderData.getTexture("dst")!;
        this.pass ??= FullScreenPass.create(this.device, { path: kShaderFile });
        const m = colorSpaceMatrix(this.mFrom, this.mTo);
        const root = this.pass.getRootVar();
        root["gSrc"] = src;
        const cb = root["PerImageCB"]!;
        cb["gRow0"] = [m[0], m[1], m[2], 0];
        cb["gRow1"] = [m[3], m[4], m[5], 0];
        cb["gRow2"] = [m[6], m[7], m[8], 0];
        this.fbo.attachColorTarget(dst, 0);
        this.pass.execute(ctx, this.fbo);
    }
}

registerRenderPass("ColorSpaceConvertPass", (device, props) => new ColorSpaceConvertPass(device, props), {
    desc: "Linear RGB colour-space conversion (Rec709, Rec2020, DisplayP3, ACEScg, ACES2065-1) from primaries and white points",
});
