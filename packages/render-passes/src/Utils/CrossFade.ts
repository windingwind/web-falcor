/**
 * CrossFade pass mirroring Source/RenderPasses/Utils/CrossFade: fades between
 * inputs A and B, either auto (frame-counted after reset) or by a fixed
 * factor. Uses the WebFalcor override shader (write-only output texture).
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
import { parseFormat } from "./Composite.js";

const kShaderFile = "RenderPasses/Utils/CrossFade/CrossFade.cs.slang";

const kFrameCountLimit = 1e9;

export class CrossFade extends RenderPass {
    private outputFormat = ResourceFormat.RGBA32Float;
    private enableAutoFade = true;
    private waitFrameCount = 10;
    private fadeFrameCount = 100;
    private fadeFactor = 0.5;
    private mixFrame = 0;
    private frameDim: [number, number] = [0, 0];
    private pass: ComputePass | null = null;
    private dummy: Texture | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    /** Validates the whole update first; an invalid or unknown property leaves the pass unchanged. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("CrossFade", props);
        const outputFormat = reader.structured<ResourceFormat>("outputFormat", this.outputFormat, parseFormat);
        const enableAutoFade = reader.boolean("enableAutoFade", this.enableAutoFade);
        const waitFrameCount = reader.number("waitFrameCount", this.waitFrameCount, 0, kFrameCountLimit);
        const fadeFrameCount = reader.number("fadeFrameCount", this.fadeFrameCount, 1, kFrameCountLimit);
        const fadeFactor = reader.number("fadeFactor", this.fadeFactor, 0, 1);
        reader.rejectUnknown();
        const formatChanged = outputFormat !== this.outputFormat;
        this.outputFormat = outputFormat;
        // outputFormat feeds reflect(); the graph must recompile to reallocate "out".
        if (formatChanged) this.requestRecompile();
        this.enableAutoFade = enableAutoFade;
        this.waitFrameCount = waitFrameCount;
        this.fadeFrameCount = fadeFrameCount;
        this.fadeFactor = fadeFactor;
    }

    override getProperties(): Properties {
        return new Properties({
            ...(this.outputFormat !== ResourceFormat.Unknown ? { outputFormat: ResourceFormat[this.outputFormat]! } : {}),
            enableAutoFade: this.enableAutoFade,
            waitFrameCount: this.waitFrameCount,
            fadeFrameCount: this.fadeFrameCount,
            fadeFactor: this.fadeFactor,
        });
    }

    /** Mirrors CrossFade::renderUI. */
    override renderUI(ui: UIWidgets): void {
        ui.text("This pass fades between inputs A and B");
        ui.checkbox("Enable Auto Fade", this.enableAutoFade, (v) => (this.enableAutoFade = v));
        ui.slider("Wait Frame Count", this.waitFrameCount, 0, 1000, 1, (v) => (this.waitFrameCount = Math.round(v)));
        ui.slider("Fade Frame Count", this.fadeFrameCount, 1, 1000, 1, (v) => (this.fadeFrameCount = Math.round(v)));
        ui.slider("Fade Factor", this.fadeFactor, 0, 1, 0.001, (v) => (this.fadeFactor = v));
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

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.mixFrame = 0;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        // Native resets on refresh flags / scene updates; on the web only scene
        // (re)binds reset (no Mogwai UI mutation channels yet).
        this.mixFrame++;
        const mix = this.enableAutoFade
            ? Math.min(Math.max((this.mixFrame - this.waitFrameCount) / this.fadeFrameCount, 0), 1)
            : Math.min(Math.max(this.fadeFactor, 0), 1);
        const scaleA = 1 - mix;
        const scaleB = mix;

        const output = renderData.getTexture("out")!;
        // The outputFormat property is never overwritten from the texture; reflect() already derives the format from it.

        this.pass ??= ComputePass.create(this.device, { path: kShaderFile });
        this.dummy ??= new Texture(this.device, {
            type: ResourceType.Texture2D,
            width: 1,
            height: 1,
            format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.ShaderResource,
            name: "CrossFade::dummy",
        });

        const root = this.pass.getRootVar();
        root["CB"]["frameDim"] = this.frameDim;
        root["CB"]["scaleA"] = scaleA;
        root["CB"]["scaleB"] = scaleB;
        root["A"] = renderData.getTexture("A") ?? this.dummy;
        root["B"] = renderData.getTexture("B") ?? this.dummy;
        root["output"] = output;
        this.pass.execute(ctx, this.frameDim[0], this.frameDim[1]);
    }
}

registerRenderPass("CrossFade", (device, props) => new CrossFade(device, props));
