/**
 * DisplayTransform: the display half of the colour pipeline as a graph node (A220), after OCIO's split of a view transform
 * (ToneMapper: exposure and tone curve, linear and display-referred) from a display (primaries and transfer function).
 *
 * Input : src (linear, display-referred, primaries `inputSpace`; ToneMapper with a float outputFormat and clamp as wanted).
 * Output: dst = transfer(clip(M * src)), M from `inputSpace` to the display's primaries (ColorSpaces.ts).
 * Params: inputSpace (Rec709 default, Rec2020, DisplayP3, ACEScg, ACES2065_1);
 *         display: sRGB (default; primaries Rec.709, piecewise sRGB OETF), DisplayP3 (P3 primaries, sRGB OETF, as Apple's Display
 *         P3 and Blender's), Rec1886 (Rec.709 primaries, power 2.4), Rec2020 (Rec.2020 primaries, power 2.4, as Blender's),
 *         Linear (Rec.709 primaries, no transfer, no clipping). Rec2100PQ is reserved: rejected with an error, not implemented;
 *         outputFormat: RGBA8UnormSrgb (default), RGBA8Unorm, RGB10A2Unorm, RGBA16Float, RGBA32Float.
 * The node owns the output encoding. RGBA8UnormSrgb (display sRGB or DisplayP3 only) makes the sRGB-suffixed render target apply
 * the piecewise OETF in hardware, which is what ToneMapper's default output did implicitly: the shader then writes the
 * clipped linear value, so the default output is unchanged. Every other format gets the OETF in the shader, so the
 * encoding is applied exactly once. SDR displays clip to [0,1] (gamut and range, no gamut mapping); Linear keeps
 * out-of-range values and needs a float format. The default format does not follow `display` silently: choosing a display
 * that RGBA8UnormSrgb cannot encode without an explicit outputFormat is an error.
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
    ResourceFormat,
    RuntimeError,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { ColorSpace, colorSpaceMatrix } from "../ColorSpace/ColorSpaces.js";

const kPassName = "DisplayTransform";
const kShaderFile = "RenderPasses/DisplayTransform/DisplayTransform.ps.slang";

export enum DisplayType {
    sRGB = 0,
    DisplayP3 = 1,
    Rec1886 = 2,
    Rec2020 = 3,
    Linear = 4,
    /** Reserved (SMPTE ST 2084 / BT.2100); rejected until it has its own design and tests. */
    Rec2100PQ = 5,
}

export const kDisplayTransformFormats = [
    ResourceFormat.RGBA8UnormSrgb,
    ResourceFormat.RGBA8Unorm,
    ResourceFormat.RGB10A2Unorm,
    ResourceFormat.RGBA16Float,
    ResourceFormat.RGBA32Float,
] as const;

const kFloatFormats: readonly ResourceFormat[] = [ResourceFormat.RGBA16Float, ResourceFormat.RGBA32Float];

/** Primaries the display encodes. */
const kDisplayPrimaries: Readonly<Record<Exclude<DisplayType, DisplayType.Rec2100PQ>, ColorSpace>> = {
    [DisplayType.sRGB]: ColorSpace.Rec709,
    [DisplayType.DisplayP3]: ColorSpace.DisplayP3,
    [DisplayType.Rec1886]: ColorSpace.Rec709,
    [DisplayType.Rec2020]: ColorSpace.Rec2020,
    [DisplayType.Linear]: ColorSpace.Rec709,
};

/** Shader transfer code: 0 none, 1 piecewise sRGB, 2 power 1/2.4 (DisplayTransform.ps.slang). */
function shaderTransfer(display: DisplayType, format: ResourceFormat): number {
    if (display === DisplayType.Linear) return 0;
    if (display === DisplayType.Rec1886 || display === DisplayType.Rec2020) return 2;
    return format === ResourceFormat.RGBA8UnormSrgb ? 0 : 1; // sRGB OETF: by the target in hardware, or in the shader
}

export class DisplayTransform extends RenderPass {
    private mInputSpace = ColorSpace.Rec709;
    private mDisplay = DisplayType.sRGB;
    private mOutputFormat = ResourceFormat.RGBA8UnormSrgb;
    private pass: FullScreenPass | null = null;
    private fbo = new Fbo();

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        const inputSpace = reader.enumeration("inputSpace", this.mInputSpace, ColorSpace);
        const display = reader.enumeration("display", this.mDisplay, DisplayType);
        const outputFormat = reader.enumeration("outputFormat", this.mOutputFormat, ResourceFormat);
        reader.rejectUnknown();
        if (display === DisplayType.Rec2100PQ) {
            throw new RuntimeError(`${kPassName}: display Rec2100PQ is reserved and not implemented (PQ / HDR output needs its own design); use sRGB, DisplayP3, Rec1886, Rec2020 or Linear`);
        }
        if (!(kDisplayTransformFormats as readonly ResourceFormat[]).includes(outputFormat)) {
            throw new RuntimeError(`${kPassName}: outputFormat must be one of RGBA8UnormSrgb, RGBA8Unorm, RGB10A2Unorm, RGBA16Float, RGBA32Float, got ${ResourceFormat[outputFormat]}`);
        }
        if (outputFormat === ResourceFormat.RGBA8UnormSrgb && display !== DisplayType.sRGB && display !== DisplayType.DisplayP3) {
            throw new RuntimeError(`${kPassName}: outputFormat RGBA8UnormSrgb applies the sRGB OETF in hardware and only fits display sRGB or DisplayP3; for ${DisplayType[display]} set outputFormat explicitly (RGBA8Unorm, RGB10A2Unorm or a float format)`);
        }
        if (display === DisplayType.Linear && !kFloatFormats.includes(outputFormat)) {
            throw new RuntimeError(`${kPassName}: display Linear keeps out-of-range values and needs outputFormat RGBA16Float or RGBA32Float, got ${ResourceFormat[outputFormat]}`);
        }
        if (outputFormat !== this.mOutputFormat) this.requestRecompile(); // reflected I/O changes
        this.mInputSpace = inputSpace;
        this.mDisplay = display;
        this.mOutputFormat = outputFormat;
    }

    override getProperties(): Properties {
        return new Properties({ inputSpace: ColorSpace[this.mInputSpace]!, display: DisplayType[this.mDisplay]!, outputFormat: ResourceFormat[this.mOutputFormat]! });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("src", `Linear display-referred colour in ${ColorSpace[this.mInputSpace]}`).bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", `Colour encoded for the ${DisplayType[this.mDisplay]} display`)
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
        const floating = [...kFloatFormats, ResourceFormat.R11G11B10Float].includes(field.format_);
        if (field.type_ !== FieldType.Texture2D || layers !== 1 || samples !== 1 || !floating) {
            throw new RuntimeError(`${kPassName}: 'src' must be a single-layer single-sample linear float Texture2D (RGBA16Float, RGBA32Float or R11G11B10Float; an 8-bit or sRGB source would be encoded twice), got ${FieldType[field.type_]} layers=${layers} samples=${samples} ${ResourceFormat[field.format_]}`);
        }
        const [dw, dh] = compileData.defaultTexDims;
        if (w !== dw || h !== dh) throw new RuntimeError(`${kPassName}: 'src' is ${w}x${h} but the output is ${dw}x${dh}; this node does not resample`);
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const src = renderData.getTexture("src")!;
        const dst = renderData.getTexture("dst")!;
        this.pass ??= FullScreenPass.create(this.device, { path: kShaderFile });
        const display = this.mDisplay as Exclude<DisplayType, DisplayType.Rec2100PQ>;
        const m = this.mInputSpace === kDisplayPrimaries[display] ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : colorSpaceMatrix(this.mInputSpace, kDisplayPrimaries[display]);
        const root = this.pass.getRootVar();
        root["gSrc"] = src;
        const cb = root["PerImageCB"]!;
        cb["gRow0"] = [m[0], m[1], m[2], 0];
        cb["gRow1"] = [m[3], m[4], m[5], 0];
        cb["gRow2"] = [m[6], m[7], m[8], 0];
        cb["gTransfer"] = shaderTransfer(this.mDisplay, this.mOutputFormat);
        cb["gClip"] = this.mDisplay === DisplayType.Linear ? 0 : 1;
        this.fbo.attachColorTarget(dst, 0);
        this.pass.execute(ctx, this.fbo);
    }
}

registerRenderPass("DisplayTransform", (device, props) => new DisplayTransform(device, props), {
    desc: "Display transform: gamut conversion to the display primaries and the display's transfer function (sRGB, Display P3, Rec.1886, Rec.2020, Linear)",
});
