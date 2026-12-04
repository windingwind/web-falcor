import {
    ComputePass,
    FieldType,
    FormatType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    getFormatType,
    isDepthFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
} from "@web-falcor/falcor";
import { PropertyReader } from "./PropertyReader.js";

const kPassName = "MaskBlend";
const kShaderFile = "RenderPasses/Utils/MaskBlend.cs.slang";

export enum MaskBlendMode {
    Mix = 0,
    Add = 1,
    Multiply = 2,
}

const kInputs = {
    a: "Base color",
    b: "Blend color",
    mask: "Linear coverage in the red channel",
} as const;

/**
 * Composites same-size color images through a scalar coverage texture.
 * Feather is a box-filter radius in pixels ([0, 8], default 0). Invert complements the filtered coverage.
 * Mix interpolates RGBA. Add and Multiply apply the operation to RGB and interpolate alpha as in Mix.
 * All modes preserve HDR values. dst is RGBA32Float at the size of a.
 */
export class MaskBlend extends RenderPass {
    private mSettings = { mode: MaskBlendMode.Mix, feather: 0, invert: false };
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = {
            mode: reader.enumeration("mode", this.mSettings.mode, MaskBlendMode),
            feather: reader.number("feather", this.mSettings.feather, 0, 8),
            invert: reader.boolean("invert", this.mSettings.invert),
        };
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    override getProperties(): Properties {
        return new Properties({ ...this.mSettings, mode: MaskBlendMode[this.mSettings.mode]! });
    }

    override reflect(data: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        for (const [name, description] of Object.entries(kInputs)) {
            reflection.addInput(name, description).texture2D(0, 0, 1, 0).bindFlags(ResourceBindFlags.ShaderResource);
        }
        const [width, height] = this.outputSize(data);
        reflection.addOutput("dst", "Masked composite").texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        return reflection;
    }

    override compile(_context: RenderContext, data: CompileData): void {
        const [width, height] = this.outputSize(data);
        const [defaultWidth, defaultHeight] = data.defaultTexDims;
        for (const name of Object.keys(kInputs)) {
            const input = data.connectedResources?.getField(name);
            if (!input) continue; // Required connections are checked by RenderGraph.
            if (input.type_ !== FieldType.Texture2D || input.sampleCount !== 1 || input.arraySize !== 1) {
                throw new Error(`${kPassName}: '${name}' must be a single-sampled 2D texture`);
            }
            if ((input.width || defaultWidth) !== width || (input.height || defaultHeight) !== height) {
                throw new Error(`${kPassName}: '${name}' must have the same size as 'a' (${width} × ${height})`);
            }
            const format = input.format_ === ResourceFormat.Unknown
                ? (data.defaultTexFormat ?? ResourceFormat.RGBA32Float)
                : input.format_;
            const type = getFormatType(format);
            if (isDepthFormat(format) || (type !== FormatType.Float && type !== FormatType.Unorm &&
                type !== FormatType.Snorm && !(type === FormatType.UnormSrgb && name !== "mask"))) {
                throw new Error(`${kPassName}: unsupported format ${ResourceFormat[format]} for '${name}'`);
            }
        }
    }

    private outputSize(data: CompileData): [number, number] {
        const a = data.connectedResources?.getField("a");
        return [a?.width || data.defaultTexDims[0], a?.height || data.defaultTexDims[1]];
    }

    override execute(context: RenderContext, data: RenderData): void {
        const dst = data.getTexture("dst")!;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        const cb = root["CB"]!;
        cb["gFrameDim"] = [dst.width, dst.height];
        cb["gMode"] = this.mSettings.mode;
        cb["gFeather"] = this.mSettings.feather;
        cb["gInvert"] = this.mSettings.invert ? 1 : 0;
        root["gA"] = data.getTexture("a")!;
        root["gB"] = data.getTexture("b")!;
        root["gMask"] = data.getTexture("mask")!;
        root["gDst"] = dst;
        this.mPass.execute(context, dst.width, dst.height);
    }
}

registerRenderPass(kPassName, (device, properties) => new MaskBlend(device, properties), {
    replaceable: false,
    desc: "Blend two images through a linear coverage mask with optional feathering and inversion",
});
