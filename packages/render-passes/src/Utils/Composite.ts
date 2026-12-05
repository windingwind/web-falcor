/**
 * Composite pass mirroring Source/RenderPasses/Utils/Composite: blends inputs
 * A and B (add/multiply with scales) into the output. Uses the WebFalcor
 * override shader (write-only output texture, docs §4.3).
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    Texture,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";

import { PropertyReader } from "./PropertyReader.js";

const kShaderFile = "RenderPasses/Utils/Composite/Composite.cs.slang";

export enum CompositeMode {
    Add = 0,
    Multiply = 1,
}

const kScaleLimit = 1e6;

/** A CompositeMode name ("Add", "Multiply") or value. */
function parseMode(value: unknown): CompositeMode {
    const mode = typeof value === "string" && Object.hasOwn(CompositeMode, value) ? CompositeMode[value as keyof typeof CompositeMode] : value;
    if (mode !== CompositeMode.Add && mode !== CompositeMode.Multiply) throw new Error(`expected Add or Multiply, got ${JSON.stringify(value)}`);
    return mode;
}

/** A ResourceFormat name or value. */
export function parseFormat(value: unknown): ResourceFormat {
    const format = typeof value === "string" && Object.hasOwn(ResourceFormat, value) ? ResourceFormat[value as keyof typeof ResourceFormat] : value;
    if (typeof format !== "number" || ResourceFormat[format] === undefined) throw new Error(`expected a ResourceFormat name, got ${JSON.stringify(value)}`);
    return format;
}

/** Mirrors CompositeMode.slangh OUTPUT_FORMAT_*. */
function outputFormatDefine(format: ResourceFormat): number {
    const name = ResourceFormat[format] ?? "";
    if (name.endsWith("Uint")) return 1;
    if (name.endsWith("Sint") || name.endsWith("Int")) return 2;
    return 0;
}

export class Composite extends RenderPass {
    private mode = CompositeMode.Add;
    private scaleA = 1;
    private scaleB = 1;
    private outputFormat = ResourceFormat.RGBA32Float;
    private frameDim: [number, number] = [0, 0];
    private pass: ComputePass | null = null;
    private passKey = "";
    private dummy: Texture | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    /** Validates the whole update first; an invalid or unknown property leaves the pass unchanged. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("Composite", props);
        const mode = reader.structured<CompositeMode>("mode", this.mode, parseMode);
        const scaleA = reader.number("scaleA", this.scaleA, -kScaleLimit, kScaleLimit);
        const scaleB = reader.number("scaleB", this.scaleB, -kScaleLimit, kScaleLimit);
        const outputFormat = reader.structured<ResourceFormat>("outputFormat", this.outputFormat, parseFormat);
        reader.rejectUnknown();
        this.mode = mode;
        this.scaleA = scaleA;
        this.scaleB = scaleB;
        const formatChanged = outputFormat !== this.outputFormat;
        this.outputFormat = outputFormat;
        // outputFormat feeds reflect(); the graph must recompile to reallocate "out" (mirrors the other passes' setProperties).
        if (formatChanged) this.requestRecompile();
    }

    override getProperties(): Properties {
        return new Properties({ mode: CompositeMode[this.mode]!, scaleA: this.scaleA, scaleB: this.scaleB, ...(this.outputFormat !== ResourceFormat.Unknown ? { outputFormat: ResourceFormat[this.outputFormat]! } : {}) });
    }

    /** Mirrors Composite::renderUI (mode is a shader define; the pass key rebuilds). */
    override renderUI(ui: UIWidgets): void {
        ui.text("This pass scales and composites inputs A and B together");
        ui.dropdown("Mode", ["Add", "Multiply"], CompositeMode[this.mode]!, (v) => (this.mode = CompositeMode[v as keyof typeof CompositeMode]));
        ui.slider("Scale A", this.scaleA, -100, 100, 0.01, (v) => (this.scaleA = v));
        ui.slider("Scale B", this.scaleB, -100, 100, 0.01, (v) => (this.scaleB = v));
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("A", "Input A").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("B", "Input B").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addOutput("out", "Output").bindFlags(ResourceBindFlags.UnorderedAccess).format(this.outputFormat);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        this.frameDim = compileData.defaultTexDims;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const output = renderData.getTexture("out")!;
        // The shader define follows the allocated texture; the outputFormat property is never overwritten from it.
        const formatDefine = outputFormatDefine(output.format);

        const key = `${this.mode}:${formatDefine}`;
        if (!this.pass || this.passKey !== key) {
            this.pass = ComputePass.create(this.device, {
                path: kShaderFile,
                defines: { COMPOSITE_MODE: this.mode, OUTPUT_FORMAT: formatDefine },
            });
            this.passKey = key;
        }

        // Unconnected optional inputs read as zero natively (null SRV); bind a
        // 1x1 black dummy for WebGPU's complete-bind-group requirement.
        this.dummy ??= new Texture(this.device, {
            type: ResourceType.Texture2D,
            width: 1,
            height: 1,
            format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.ShaderResource,
            name: "Composite::dummy",
        });

        const root = this.pass.getRootVar();
        root["CB"]["frameDim"] = this.frameDim;
        root["CB"]["scaleA"] = this.scaleA;
        root["CB"]["scaleB"] = this.scaleB;
        root["A"] = renderData.getTexture("A") ?? this.dummy;
        root["B"] = renderData.getTexture("B") ?? this.dummy;
        root["output"] = output;
        this.pass.execute(ctx, this.frameDim[0], this.frameDim[1]);
    }
}

registerRenderPass("Composite", (device, props) => new Composite(device, props));
