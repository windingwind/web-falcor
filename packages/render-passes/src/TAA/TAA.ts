/**
 * Temporal AA mirroring Source/RenderPasses/TAA: neighborhood-clamped
 * exponential history accumulation with Catmull-Rom history sampling.
 * Kernel unmodified except the bool->uint cbuffer override.
 */

import {
    Fbo,
    FullScreenPass,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceType,
    Texture,
    TextureFilteringMode,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type Sampler,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/TAA/TAA.ps.slang";

export class TAA extends RenderPass {
    private pass: FullScreenPass | null = null;
    private fbo = new Fbo();
    private prevColor: Texture | null = null;
    private linearSampler: Sampler;
    private alpha = 0.1;
    private colorBoxSigma = 1.0;
    private antiFlicker = true;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
        this.linearSampler = device.createSampler({
            minFilter: TextureFilteringMode.Linear,
            magFilter: TextureFilteringMode.Linear,
            mipFilter: TextureFilteringMode.Linear,
        });
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader("TAA", props);
        const alpha = reader.number("alpha", this.alpha, 0, 1);
        const colorBoxSigma = reader.number("colorBoxSigma", this.colorBoxSigma, 0, 100);
        const antiFlicker = reader.boolean("antiFlicker", this.antiFlicker);
        reader.rejectUnknown();

        this.alpha = alpha;
        this.colorBoxSigma = colorBoxSigma;
        this.antiFlicker = antiFlicker;
    }

    /** Python properties (TAA's pybind11 binding). */
    get sigma(): number {
        return this.colorBoxSigma;
    }
    set sigma(v: number) {
        this.colorBoxSigma = v;
    }

    override getProperties(): Properties {
        return new Properties({ alpha: this.alpha, colorBoxSigma: this.colorBoxSigma, antiFlicker: this.antiFlicker });
    }

    /** Mirrors TAA::renderUI. */
    override renderUI(ui: UIWidgets): void {
        ui.slider("Alpha", this.alpha, 0, 1, 0.001, (v) => (this.alpha = v));
        ui.slider("Color-Box Sigma", this.colorBoxSigma, 0, 15, 0.001, (v) => (this.colorBoxSigma = v));
        ui.checkbox("Anti Flicker", this.antiFlicker, (v) => (this.antiFlicker = v));
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("motionVecs", "Screen-space motion vectors");
        r.addInput("colorIn", "Color-buffer of the current frame");
        r.addOutput("colorOut", "Anti-aliased color buffer");
        return r;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const colorIn = renderData.getTexture("colorIn")!;
        const colorOut = renderData.getTexture("colorOut")!;
        const motionVec = renderData.getTexture("motionVecs")!;
        this.allocatePrevColor(colorOut);
        this.fbo.attachColorTarget(colorOut, 0);

        if (!this.pass) this.pass = FullScreenPass.create(this.device, { path: kShaderFile });
        const root = this.pass.getRootVar();
        const cb = root["PerFrameCB"]!;
        cb["gAlpha"] = this.alpha;
        cb["gColorBoxSigma"] = this.colorBoxSigma;
        cb["gAntiFlicker"] = this.antiFlicker ? 1 : 0;
        root["gTexColor"] = colorIn;
        root["gTexMotionVec"] = motionVec;
        root["gTexPrevColor"] = this.prevColor!;
        root["gSampler"] = this.linearSampler;

        this.pass.execute(ctx, this.fbo);
        ctx.blit(colorOut, this.prevColor!);
    }

    /** Mirrors TAA::allocatePrevColor (history matches colorOut shape/format). */
    private allocatePrevColor(colorOut: Texture): void {
        const stale =
            !this.prevColor ||
            this.prevColor.width !== colorOut.width ||
            this.prevColor.height !== colorOut.height ||
            this.prevColor.format !== colorOut.format;
        if (stale) {
            this.prevColor = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: colorOut.width,
                height: colorOut.height,
                format: colorOut.format,
                bindFlags: ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource,
                name: "TAA::prevColor",
            });
        }
    }
}

registerRenderPass("TAA", (device, props) => new TAA(device, props));
