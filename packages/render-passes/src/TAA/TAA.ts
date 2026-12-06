/**
 * Temporal AA. The legacy settings (`tonemapBlend` false, no depth / reactive inputs) run Falcor's kernel from Source/RenderPasses/TAA:
 * neighborhood-clamped exponential history accumulation with Catmull-Rom history sampling. The defaults add the modern resolve
 * (A336; Filament TAA, Karis SIGGRAPH 2014, Salvi GDC 2016):
 *  - `tonemapBlend` (default on): statistics, history clip and blend in Reinhard-compressed YCgCo, variance clipping along the ray to the
 *    neighbourhood mean, NaN/Inf/negative taps and history sanitised; `antiFlicker` keeps Falcor's blend reduction near the clip box;
 *  - optional `depth` input (smaller = nearer; a linear view depth): `velocityDilation` (default on) uses the motion vector of the closest
 *    3x3 depth, and a relative change against the previous frame's depth above `disocclusionThreshold` raises the current-frame weight;
 *  - optional `reactiveMask` input in [0, 1] (translucent/volumetric effects without valid motion): alpha = max(alpha, mask * reactiveStrength);
 *  - `catmullRomHistory` (default on): Catmull-Rom history fetch instead of bilinear.
 * History: a HistoryTracker (Utils/History.ts) resets it on the first execute, resetHistory() / resetGraphHistory(), a scene or camera
 * change, a resize or format change, Camera.resetHistory() and a primed cut; the first frame after a reset passes colorIn through and seeds
 * the history, so it does not depend on earlier shots. Sharpening is a separate node, not part of TAA.
 */

import {
    Fbo,
    FullScreenPass,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    FieldFlags,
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
import { HistoryTracker } from "../Utils/History.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/TAA/TAA.ps.slang";

export class TAA extends RenderPass {
    private passes = new Map<string, FullScreenPass>();
    private fbo = new Fbo();
    private prevColor: Texture | null = null;
    private prevDepth: Texture | null = null;
    private readonly history = new HistoryTracker();
    private linearSampler: Sampler;
    private alpha = 0.1;
    private colorBoxSigma = 1.0;
    private antiFlicker = true;
    private tonemapBlend = true;
    private velocityDilation = true;
    private disocclusionThreshold = 0.05;
    private reactiveStrength = 0.9;
    private catmullRomHistory = true;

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
        const tonemapBlend = reader.boolean("tonemapBlend", this.tonemapBlend);
        const velocityDilation = reader.boolean("velocityDilation", this.velocityDilation);
        const disocclusionThreshold = reader.number("disocclusionThreshold", this.disocclusionThreshold, 0, 1);
        const reactiveStrength = reader.number("reactiveStrength", this.reactiveStrength, 0, 1);
        const catmullRomHistory = reader.boolean("catmullRomHistory", this.catmullRomHistory);
        reader.rejectUnknown();

        this.alpha = alpha;
        this.colorBoxSigma = colorBoxSigma;
        this.antiFlicker = antiFlicker;
        this.tonemapBlend = tonemapBlend;
        this.velocityDilation = velocityDilation;
        this.disocclusionThreshold = disocclusionThreshold;
        this.reactiveStrength = reactiveStrength;
        this.catmullRomHistory = catmullRomHistory;
    }

    /** Drops the temporal history; the next execute passes colorIn through and seeds it (resetGraphHistory calls this). */
    resetHistory(): void {
        this.history.reset();
    }

    /** Python properties (TAA's pybind11 binding). */
    get sigma(): number {
        return this.colorBoxSigma;
    }
    set sigma(v: number) {
        this.colorBoxSigma = v;
    }

    override getProperties(): Properties {
        return new Properties({
            alpha: this.alpha,
            colorBoxSigma: this.colorBoxSigma,
            antiFlicker: this.antiFlicker,
            tonemapBlend: this.tonemapBlend,
            velocityDilation: this.velocityDilation,
            disocclusionThreshold: this.disocclusionThreshold,
            reactiveStrength: this.reactiveStrength,
            catmullRomHistory: this.catmullRomHistory,
        });
    }

    /** Mirrors TAA::renderUI. */
    override renderUI(ui: UIWidgets): void {
        ui.slider("Alpha", this.alpha, 0, 1, 0.001, (v) => (this.alpha = v));
        ui.slider("Color-Box Sigma", this.colorBoxSigma, 0, 15, 0.001, (v) => (this.colorBoxSigma = v));
        ui.checkbox("Anti Flicker", this.antiFlicker, (v) => (this.antiFlicker = v));
        ui.checkbox("Tonemapped blend", this.tonemapBlend, (v) => (this.tonemapBlend = v));
        ui.checkbox("Velocity dilation (needs depth)", this.velocityDilation, (v) => (this.velocityDilation = v));
        ui.slider("Disocclusion threshold", this.disocclusionThreshold, 0, 1, 0.001, (v) => (this.disocclusionThreshold = v));
        ui.slider("Reactive strength", this.reactiveStrength, 0, 1, 0.001, (v) => (this.reactiveStrength = v));
        ui.checkbox("Catmull-Rom history", this.catmullRomHistory, (v) => (this.catmullRomHistory = v));
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("motionVecs", "Screen-space motion vectors");
        r.addInput("colorIn", "Color-buffer of the current frame");
        r.addInput("depth", "Optional depth of the current frame (smaller = nearer): velocity dilation and disocclusion").flags(FieldFlags.Optional);
        r.addInput("reactiveMask", "Optional per-pixel reactivity in [0, 1] (.r): translucent and volumetric effects").flags(FieldFlags.Optional);
        r.addOutput("colorOut", "Anti-aliased color buffer");
        return r;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const colorIn = renderData.getTexture("colorIn")!;
        const colorOut = renderData.getTexture("colorOut")!;
        const motionVec = renderData.getTexture("motionVecs")!;
        const depth = renderData.getTexture("depth");
        const reactive = renderData.getTexture("reactiveMask");
        for (const [name, tex] of [["motionVecs", motionVec], ["depth", depth], ["reactiveMask", reactive]] as const) {
            if (tex && (tex.width !== colorIn.width || tex.height !== colorIn.height)) {
                throw new Error(`TAA: ${name} is ${tex.width}x${tex.height} but colorIn is ${colorIn.width}x${colorIn.height}`);
            }
        }
        const frame = this.history.begin(this.scene, `${colorOut.width}x${colorOut.height}:${colorOut.format}:${depth ? "d" : "-"}`);
        this.allocateHistory(colorOut, depth);
        if (frame.frameIndex === 0) {
            if (this.tonemapBlend) {
                // No valid history: the output is the input, and it seeds the history.
                ctx.blit(colorIn, colorOut);
                ctx.blit(colorOut, this.prevColor!);
                if (depth) ctx.copyTexture(this.prevDepth!, depth);
                return;
            }
            // Legacy resolve (Falcor): the history starts empty (zero), as in the native pass; the neighbourhood clamp then pulls it into
            // the current colour box. Still independent of earlier shots, because the history is cleared here.
            ctx.clearTexture(this.prevColor!, [0, 0, 0, 0]);
        }
        this.fbo.attachColorTarget(colorOut, 0);

        const defines: Record<string, number> = {
            TAA_TONEMAP_BLEND: this.tonemapBlend ? 1 : 0,
            TAA_HAS_DEPTH: depth ? 1 : 0,
            TAA_HAS_REACTIVE_MASK: reactive ? 1 : 0,
            TAA_VELOCITY_DILATION: this.velocityDilation ? 1 : 0,
            TAA_CATMULL_ROM: this.catmullRomHistory ? 1 : 0,
        };
        const key = JSON.stringify(defines);
        let pass = this.passes.get(key);
        if (!pass) {
            pass = FullScreenPass.create(this.device, { path: kShaderFile, defines });
            this.passes.set(key, pass);
        }
        const root = pass.getRootVar();
        const cb = root["PerFrameCB"]!;
        cb["gAlpha"] = this.alpha;
        cb["gColorBoxSigma"] = this.colorBoxSigma;
        cb["gAntiFlicker"] = this.antiFlicker ? 1 : 0;
        // Members that the compiled variant does not read are removed from the constant buffer.
        if (depth) cb["gDisocclusionThreshold"] = this.disocclusionThreshold;
        if (reactive) cb["gReactiveStrength"] = this.reactiveStrength;
        root["gTexColor"] = colorIn;
        root["gTexMotionVec"] = motionVec;
        root["gTexPrevColor"] = this.prevColor!;
        if (depth) {
            root["gTexDepth"] = depth;
            root["gTexPrevDepth"] = this.prevDepth!;
        }
        if (reactive) root["gTexReactiveMask"] = reactive;
        root["gSampler"] = this.linearSampler;

        pass.execute(ctx, this.fbo);
        ctx.blit(colorOut, this.prevColor!);
        if (depth) ctx.copyTexture(this.prevDepth!, depth);
    }

    /** Mirrors TAA::allocatePrevColor (history matches colorOut shape/format). */
    private allocateHistory(colorOut: Texture, depth: Texture | null | undefined): void {
        if (depth && (!this.prevDepth || this.prevDepth.width !== depth.width || this.prevDepth.height !== depth.height || this.prevDepth.format !== depth.format)) {
            this.prevDepth = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: depth.width,
                height: depth.height,
                format: depth.format,
                bindFlags: ResourceBindFlags.ShaderResource,
                name: "TAA::prevDepth",
            });
        }
        this.allocatePrevColor(colorOut);
    }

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
