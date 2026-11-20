/**
 * CharcoalErasure: animated charcoal drawing with erasure ghosts, after William Kentridge's Drawings for Projection
 * (1989-2003), where one drawing is photographed, partly erased and redrawn for every frame, so moving things leave a
 * grey "smoky wake" of erased marks that fades slowly while the new drawing is made on top.
 *
 * Each frame the source's tone becomes charcoal pressure through a named curve, the paper's own seeded tooth gates
 * how much charcoal is deposited, and a persistent canvas (a HistoryTextureRing driven by a HistoryTracker) remembers
 * the previous drawing and its ghosts. Marks that left the drawing are erased imperfectly (erasureEfficiency), ghosts
 * lose ghostDecay of their density per redraw and are smudged slightly, and the new drawing is laid over them.
 * CharcoalErasureModel.ts documents the formulas and holds CharcoalCanvasReference, the CPU reference of the kernel.
 * This is a tone and erasure pass: it draws no outlines and has no line-width or line-boiling controls.
 *
 * Inputs : src (linear colour; its luminance, clamped to [0, 1], sets the charcoal pressure)
 * Output : dst (RGBA32Float; alpha = src alpha)
 * History: the canvas (drawing and ghost densities, R32Float each) is the effect. The first frame after any reset
 *          (fresh pass, resetHistory(), resetGraphHistory(), scene or camera change or cut, resize) draws on a clean
 *          sheet. A seed and a frame sequence always render the same images: the canvas advances by frame count only.
 * Identity: strength 0 returns src bit for bit; the canvas keeps updating so raising strength shows a live drawing.
 * One dispatch per frame; 16 bytes of history per pixel (two R32Float attachments, previous and current slot).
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
    charcoalErasureProperties,
    isRedrawFrame,
    kDefaultCharcoalErasure,
    readCharcoalErasureSettings,
    type CharcoalErasureSettings,
} from "./CharcoalErasureModel.js";

const kPassName = "CharcoalErasure";
const kShaderFile = "RenderPasses/Stylize/CharcoalErasure.cs.slang";

// Only the previous canvas is read; older drawings survive in it as ghosts.
const kHistoryCapacity = 1;
const kDrawingChannel = "drawing";
const kGhostChannel = "ghost";
const kCanvasChannelCount = 2;
// Full float precision: the canvas re-reads itself every frame, so half-float rounding would accumulate in the ghosts.
const kCanvasFormat = ResourceFormat.R32Float;
// The budget covers frames up to 4096 x 4096 (DCI 4K and UHD); larger frames throw on their first execute.
const kMaximumHistoryDimension = 4096;
const kHistoryBudgetBytes =
    kMaximumHistoryDimension *
    kMaximumHistoryDimension *
    kCanvasChannelCount *
    getFormatBytesPerBlock(kCanvasFormat) *
    (kHistoryCapacity + 1);

/** Charcoal drawing whose erased marks linger as decaying, smudged ghosts; see the file comment. */
export class CharcoalErasure extends RenderPass {
    private mSettings: CharcoalErasureSettings = kDefaultCharcoalErasure;
    private mPass: ComputePass | null = null;
    /** Bound as the previous canvas on the first frame after a reset (WebGPU needs every binding filled). */
    private mPlaceholder: Texture | null = null;
    private readonly mTracker = new HistoryTracker();
    private readonly mRing: HistoryTextureRing;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRing = new HistoryTextureRing(device, {
            capacity: kHistoryCapacity,
            maxBytes: kHistoryBudgetBytes,
            channels: { [kDrawingChannel]: kCanvasFormat, [kGhostChannel]: kCanvasFormat },
            name: `${kPassName}::canvas`,
        });
        this.setProperties(properties);
    }

    /**
     * Validates the whole update before applying any of it; an invalid value throws and keeps the previous state.
     * Changes apply from the next redraw and do not clear the canvas: marks drawn under earlier settings fade as ghosts.
     */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readCharcoalErasureSettings(reader, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(charcoalErasureProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): CharcoalErasureSettings {
        return this.mSettings;
    }

    /** Starts a clean sheet: the next frame is drawn without ghosts, as frame 0 of the redraw cadence. */
    resetHistory(): void {
        this.mTracker.reset();
    }

    /** Packed bytes of the owned canvas textures (previous canvas plus the current write slot). */
    get historyBytes(): number {
        return this.mRing.allocatedBytes;
    }

    /** Releases the canvas textures; the pass stays usable and starts from a clean sheet on its next execute. */
    dispose(context: RenderContext): void {
        this.mRing.dispose(context);
        this.mTracker.reset();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear colour whose tone sets the charcoal pressure");
        addColorOutput(reflection, "dst", "Charcoal drawing with erasure ghosts", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        if (source.width !== destination.width || source.height !== destination.height) {
            throw new Error(
                `${kPassName}: src is ${source.width}x${source.height} but the output is ${destination.width}x${destination.height}`,
            );
        }

        const width = destination.width;
        const height = destination.height;
        const frame = this.mTracker.begin(this.scene, `${width}x${height}`);
        const targets = this.mRing.beginFrame(context, width, height, frame);
        try {
            const previous = targets.history[0]?.textures;
            this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
            this.mPlaceholder ??= this.device.createTexture2D(
                1,
                1,
                kCanvasFormat,
                1,
                1,
                new Float32Array(1),
                ResourceBindFlags.ShaderResource,
            );
            const settings = this.mSettings;
            const root = this.mPass.getRootVar();
            const constants = root["CB"];
            constants["gFrameDim"] = [width, height];
            constants["gHistoryValid"] = previous ? 1 : 0;
            constants["gRedraw"] = isRedrawFrame(frame.frameIndex, settings.redrawInterval) ? 1 : 0;
            constants["gStrength"] = settings.strength;
            constants["gPressure"] = settings.pressure;
            constants["gPressureCurve"] = settings.pressureCurve;
            constants["gContrast"] = settings.contrast;
            constants["gGrainScale"] = settings.grainScale;
            constants["gGrainStrength"] = settings.grainStrength;
            constants["gSeed"] = settings.seed;
            constants["gErasureEfficiency"] = settings.erasureEfficiency;
            constants["gGhostDecay"] = settings.ghostDecay;
            constants["gSmudge"] = settings.smudge;
            constants["gPaperColour"] = [...settings.paperColour];
            constants["gCharcoalColour"] = [...settings.charcoalColour];
            root["gSource"] = source;
            root["gPreviousDrawing"] = previous?.[kDrawingChannel] ?? this.mPlaceholder;
            root["gPreviousGhost"] = previous?.[kGhostChannel] ?? this.mPlaceholder;
            root["gDestination"] = destination;
            root["gDrawingTarget"] = targets.textures[kDrawingChannel]!;
            root["gGhostTarget"] = targets.textures[kGhostChannel]!;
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

registerRenderPass(kPassName, (device, properties) => new CharcoalErasure(device, properties), {
    desc: "Kentridge-style charcoal drawing: tone to pressure on seeded paper tooth, erased marks linger as fading smudged ghosts",
});
