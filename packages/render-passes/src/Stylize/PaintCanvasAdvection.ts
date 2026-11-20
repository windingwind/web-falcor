/**
 * PaintCanvasAdvection: paint on glass, after Aleksandr Petrov's films and Loving Vincent (2017). A persistent canvas of
 * wet paint is pushed along the image motion (G-buffer motion vectors) and an optional control flow field, and the
 * current frame is continuously painted back into it, so the image looks like oil paint being moved around rather than
 * a filter applied to each frame on its own.
 *
 * Each frame the canvas (a HistoryTextureRing driven by a HistoryTracker) is advected by one explicit semi-Lagrangian
 * step of stepScale times the per-frame motion, with a seeded bristle factor (H09 value noise across the motion) that
 * makes neighbouring lines travel different lengths so the smear reads as strokes. The current colour is re-injected
 * at injectionRate, more where the paint travelled far (motionInjection) or arrives from a surface that moved at
 * another speed (disocclusionInjection), and fully where the source lies off-canvas under the Reinject boundary.
 * PaintCanvasAdvectionModel.ts documents the formulas and holds PaintCanvasReference, the CPU reference of the kernel.
 * This is an advection pass: it has no diffusion, pigment bleeding or wet-paper (watercolour) terms.
 *
 * Inputs : src  (linear colour)
 *          mvec (optional; GBufferRaster/GBufferRT mvec, previous minus current position in UV units, frame size)
 *          flow (optional; control flow field, forward paint velocity in UV units per frame in rg, any size)
 * Output : dst (RGBA32Float; alpha = src alpha)
 * History: the canvas (RGBA32Float: paint rgb, speed it was laid down with) is the effect. The first frame after any
 *          reset (fresh pass, resetHistory(), resetGraphHistory(), dispose(), scene or camera change or cut, resize)
 *          paints the canvas from that frame as it is. A seed and a sequence of input frames always render the same
 *          images: the canvas advances by one fixed step per frame, never by wall-clock time.
 * Identity: strength 0 returns src bit for bit; the canvas keeps updating so raising strength shows a live canvas.
 * One dispatch per frame; 32 bytes of history per pixel (one RGBA32Float attachment, previous and current slot).
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    getFormatBytesPerBlock,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput } from "./StyleCommon.js";
import { HistoryTracker } from "../Utils/History.js";
import { HistoryTextureRing } from "../Utils/HistoryTextureRing.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    kDefaultPaintCanvasAdvection,
    paintCanvasAdvectionProperties,
    readPaintCanvasAdvectionSettings,
    type PaintCanvasAdvectionSettings,
} from "./PaintCanvasAdvectionModel.js";

const kPassName = "PaintCanvasAdvection";
const kShaderFile = "RenderPasses/Stylize/PaintCanvasAdvection.cs.slang";

// Only the previous canvas is read; older frames survive in it as advected paint.
const kHistoryCapacity = 1;
const kCanvasChannel = "canvas";
// Full float precision: the canvas is resampled from itself every frame, so half-float rounding would accumulate.
const kCanvasFormat = ResourceFormat.RGBA32Float;
// The budget covers frames up to 4096 x 4096 (DCI 4K and UHD); larger frames throw on their first execute.
const kMaximumHistoryDimension = 4096;
const kHistoryBudgetBytes =
    kMaximumHistoryDimension * kMaximumHistoryDimension * getFormatBytesPerBlock(kCanvasFormat) * (kHistoryCapacity + 1);

/** Persistent paint canvas advected along motion and control flow and repainted from the current frame; see the file comment. */
export class PaintCanvasAdvection extends RenderPass {
    private mSettings: PaintCanvasAdvectionSettings = kDefaultPaintCanvasAdvection;
    private mPass: ComputePass | null = null;
    /** Bound in place of the previous canvas after a reset and of unconnected optional inputs (WebGPU needs every binding). */
    private mPlaceholder: Texture | null = null;
    private readonly mTracker = new HistoryTracker();
    private readonly mRing: HistoryTextureRing;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRing = new HistoryTextureRing(device, {
            capacity: kHistoryCapacity,
            maxBytes: kHistoryBudgetBytes,
            channels: { [kCanvasChannel]: kCanvasFormat },
            name: `${kPassName}::canvas`,
        });
        this.setProperties(properties);
    }

    /**
     * Validates the whole update before applying any of it; an invalid value throws and keeps the previous state.
     * Changes apply from the next frame and do not clear the canvas: paint laid down earlier keeps being advected.
     */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readPaintCanvasAdvectionSettings(reader, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(paintCanvasAdvectionProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): PaintCanvasAdvectionSettings {
        return this.mSettings;
    }

    /** Clears the canvas: the next frame is painted from its source as it is. */
    resetHistory(): void {
        this.mTracker.reset();
    }

    /** Packed bytes of the owned canvas textures (previous canvas plus the current write slot). */
    get historyBytes(): number {
        return this.mRing.allocatedBytes;
    }

    /** Releases the canvas textures; the pass stays usable and starts from a fresh canvas on its next execute. */
    dispose(context: RenderContext): void {
        this.mRing.dispose(context);
        this.mTracker.reset();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear colour painted into the canvas");
        addTexInput(reflection, "mvec", "Motion vectors (UV, previous minus current), frame size", true);
        addTexInput(reflection, "flow", "Control flow: forward paint velocity in UV units per frame (rg), any size", true);
        addColorOutput(reflection, "dst", "Paint canvas blended over the source", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        const motion = renderData.getTexture("mvec");
        const flow = renderData.getTexture("flow");
        const width = destination.width;
        const height = destination.height;
        requireFrameSize("src", source, width, height);
        if (motion) requireFrameSize("mvec", motion, width, height);

        const frame = this.mTracker.begin(this.scene, `${width}x${height}`);
        const targets = this.mRing.beginFrame(context, width, height, frame);
        try {
            const previous = targets.history[0]?.textures[kCanvasChannel];
            this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
            this.mPlaceholder ??= this.device.createTexture2D(
                1,
                1,
                kCanvasFormat,
                1,
                1,
                new Float32Array(4),
                ResourceBindFlags.ShaderResource,
            );
            const settings = this.mSettings;
            const root = this.mPass.getRootVar();
            const constants = root["CB"];
            constants["gFrameDim"] = [width, height];
            constants["gFlowDim"] = flow ? [flow.width, flow.height] : [1, 1];
            constants["gHistoryValid"] = previous ? 1 : 0;
            constants["gHasMotion"] = motion ? 1 : 0;
            constants["gHasFlow"] = flow ? 1 : 0;
            constants["gBoundary"] = settings.boundary;
            constants["gStrength"] = settings.strength;
            constants["gStepScale"] = settings.stepScale;
            constants["gFlowWeight"] = settings.flowWeight;
            constants["gInjectionRate"] = settings.injectionRate;
            constants["gMotionInjection"] = settings.motionInjection;
            constants["gDisocclusionInjection"] = settings.disocclusionInjection;
            constants["gStrokeJitter"] = settings.strokeJitter;
            constants["gStrokeWidth"] = settings.strokeWidth;
            constants["gSeed"] = settings.seed;
            root["gSource"] = source;
            root["gMotion"] = motion ?? this.mPlaceholder;
            root["gFlow"] = flow ?? this.mPlaceholder;
            root["gPreviousCanvas"] = previous ?? this.mPlaceholder;
            root["gDestination"] = destination;
            root["gCanvasTarget"] = targets.textures[kCanvasChannel]!;
            this.mPass.execute(context, width, height);
        } catch (error) {
            // The tracker already counted this frame; resetting keeps the next frame consecutive for the ring.
            this.mRing.cancel();
            this.mTracker.reset();
            throw error;
        }
        this.mRing.commit(undefined);
    }
}

/** Per-pixel inputs must match the output; only the control flow is resampled. */
function requireFrameSize(name: string, input: Texture, width: number, height: number): void {
    if (input.width !== width || input.height !== height) {
        throw new Error(`${kPassName}: ${name} is ${input.width}x${input.height} but the output is ${width}x${height}`);
    }
}

registerRenderPass(kPassName, (device, properties) => new PaintCanvasAdvection(device, properties), {
    desc: "Paint on glass: a persistent paint canvas advected along motion vectors or a control flow field and repainted from the frame",
});
