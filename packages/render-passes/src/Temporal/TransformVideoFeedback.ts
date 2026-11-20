/**
 * TransformVideoFeedback: analog/digital video feedback (a camera filming its own monitor) as a controllable recursive
 * tunnel. Each frame the previous output is resampled through an authored affine transform about a pivot (zoom,
 * rotation and translation per frame), recolored (gain, hue rotation at constant luminance, saturation, bounded) and
 * composited with the live linear-HDR frame. An optional key keeps the live subject crisp on top of the feedback.
 *
 * Unlike TemporalBlend, which follows motion vectors, the transform here is explicit, so the recursion forms nested
 * copies (zoom), spirals (zoom with rotation) or smears (translation) independent of scene motion.
 *
 * Inputs : src  (linear HDR color)
 *          mask (optional key matte: coverage in red, or a SubsetRaster subsetMask; same size as src)
 * Output : dst  (RGBA32Float; alpha = src alpha)
 * History: the previous output in a HistoryTextureRing (capacity 1) driven by a HistoryTracker. The first frame after
 *          any reset (fresh pass, resetHistory(), scene/camera change or cut, resize) is src, bit for bit.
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
import { HistoryTracker } from "../Utils/History.js";
import { HistoryTextureRing } from "../Utils/HistoryTextureRing.js";
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";
import {
    FeedbackComposite,
    FeedbackEdge,
    bindFeedbackColor,
    bindFeedbackTransform,
    kDefaultFeedbackColor,
    kDefaultFeedbackTransform,
    readFeedbackColor,
    readFeedbackTransform,
    writeFeedbackSettings,
    type FeedbackColorSettings,
    type FeedbackPropertyNames,
    type FeedbackTransformSettings,
} from "./FeedbackTransform.js";
import { PropertyReader, type Vector2 } from "../Utils/PropertyReader.js";

const kPassName = "TransformVideoFeedback";
const kShaderFile = "RenderPasses/Temporal/TransformVideoFeedback.cs.slang";

// Only the previous output is fed back; older frames are already contained in it.
const kHistoryCapacity = 1;
const kHistoryChannel = "color";
// Full float precision: feedback re-reads its own output every frame, so half-float rounding would accumulate.
const kHistoryFormat = ResourceFormat.RGBA32Float;
// The budget covers frames up to 4096 x 4096 (DCI 4K and UHD); larger frames throw on their first execute.
const kMaximumHistoryDimension = 4096;
const kHistoryBudgetBytes =
    kMaximumHistoryDimension * kMaximumHistoryDimension * getFormatBytesPerBlock(kHistoryFormat) * (kHistoryCapacity + 1);

// Pivots may lie up to one frame outside the image, e.g. a spiral sweeping in from beyond a corner.
const kMinimumPivot = -1;
const kMaximumPivot = 2;
// Same HDR range as the feedback ceiling: a luma key above it could never trigger.
const kMaximumKeyThreshold = 4096;

/** Property names of the shared feedback settings in this pass. */
const kFeedbackPropertyNames: FeedbackPropertyNames = {
    zoom: "zoom",
    rotation: "rotation",
    translation: "translation",
    gain: "gain",
    hueRotation: "hueRotation",
    saturation: "saturation",
    ceiling: "feedbackCeiling",
};

/** Which pixels keep the live frame on top of the feedback; values mirror kKey* in the shader. */
export enum FeedbackKey {
    /** No key: the feedback composite covers the whole frame. */
    None = 0,
    /** `mask` red above 0.5 is foreground (a binary or anti-aliased coverage matte). */
    Mask = 1,
    /** `mask` is a SubsetRaster subsetMask: code 1 (subset visible) is foreground, 0 and 2 (hidden) are not. */
    SubsetMask = 2,
    /** Live luminance at or above `keyThreshold` is foreground (a luma key). */
    Luminance = 3,
}

/** Recursive affine video feedback with a keyed live foreground. */
export class TransformVideoFeedback extends RenderPass {
    // Defaults: a visible but fading centred tunnel with a black bezel; together with the 0.97 gain each nested copy
    // keeps about 82% of the previous one.
    private mAmount = 0.85;
    private mComposite = FeedbackComposite.Mix;
    private mTransform: FeedbackTransformSettings = kDefaultFeedbackTransform;
    private mPivot: Vector2 = [0.5, 0.5];
    private mEdge = FeedbackEdge.Black;
    private mColor: FeedbackColorSettings = kDefaultFeedbackColor;
    private mKey = FeedbackKey.None;
    /** Scene-referred white: with the Luminance key, highlights above diffuse white stay live. */
    private mKeyThreshold = 1;
    private mPass: ComputePass | null = null;
    /** Bound to inputs the shader does not read this frame (WebGPU needs every binding filled). */
    private mPlaceholder: Texture | null = null;
    private readonly mTracker = new HistoryTracker();
    private readonly mRing: HistoryTextureRing;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRing = new HistoryTextureRing(device, {
            capacity: kHistoryCapacity,
            maxBytes: kHistoryBudgetBytes,
            channels: { [kHistoryChannel]: kHistoryFormat },
            name: `${kPassName}::history`,
        });
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const amount = reader.number("amount", this.mAmount, 0, 1);
        const composite = reader.enumeration("compositeMode", this.mComposite, FeedbackComposite);
        const transform = readFeedbackTransform(reader, kFeedbackPropertyNames, this.mTransform);
        const pivot = reader.vector2("pivot", this.mPivot, kMinimumPivot, kMaximumPivot);
        const edge = reader.enumeration("edgeMode", this.mEdge, FeedbackEdge);
        const color = readFeedbackColor(reader, kFeedbackPropertyNames, this.mColor);
        const key = reader.enumeration("keyMode", this.mKey, FeedbackKey);
        const keyThreshold = reader.number("keyThreshold", this.mKeyThreshold, 0, kMaximumKeyThreshold);
        reader.rejectUnknown();
        this.mAmount = amount;
        this.mComposite = composite;
        this.mTransform = transform;
        this.mPivot = pivot;
        this.mEdge = edge;
        this.mColor = color;
        this.mKey = key;
        this.mKeyThreshold = keyThreshold;
    }

    /** Every property with owned values and enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            amount: this.mAmount,
            compositeMode: FeedbackComposite[this.mComposite]!,
            pivot: [...this.mPivot],
            edgeMode: FeedbackEdge[this.mEdge]!,
            ...writeFeedbackSettings(kFeedbackPropertyNames, this.mTransform, this.mColor),
            keyMode: FeedbackKey[this.mKey]!,
            keyThreshold: this.mKeyThreshold,
        });
    }

    /** Drops the history: the next frame outputs src unchanged. */
    resetHistory(): void {
        this.mTracker.reset();
    }

    /** Packed bytes of the owned history textures (previous output plus the current write slot). */
    get historyBytes(): number {
        return this.mRing.allocatedBytes;
    }

    /**
     * Releases the history textures. Call when tearing the pass down; the pass stays usable and starts from a reset
     * on its next execute.
     */
    dispose(context: RenderContext): void {
        this.mRing.dispose(context);
        this.mTracker.reset();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear HDR live color");
        addTexInput(reflection, "mask", "Key matte: coverage in red, or a SubsetRaster subsetMask", true);
        addColorOutput(reflection, "dst", "Live color composited over the transformed previous output", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        const mask = renderData.getTexture("mask");
        this.validateInputs(source, destination, mask);

        const width = destination.width;
        const height = destination.height;
        const frame = this.mTracker.begin(this.scene, `${width}x${height}`);
        const targets = this.mRing.beginFrame(context, width, height, frame);
        try {
            this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
            this.mPlaceholder ??= this.device.createTexture2D(
                1,
                1,
                ResourceFormat.RGBA32Float,
                1,
                1,
                new Float32Array(4),
                ResourceBindFlags.ShaderResource,
            );
            const previous = targets.history[0]?.textures[kHistoryChannel];
            const root = this.mPass.getRootVar();
            const constants = root["CB"];
            constants["gDimensions"] = [width, height];
            constants["gHistoryValid"] = previous ? 1 : 0;
            constants["gAmount"] = this.mAmount;
            constants["gComposite"] = this.mComposite;
            constants["gEdgeMode"] = this.mEdge;
            constants["gKeyMode"] = this.mKey;
            constants["gKeyThreshold"] = this.mKeyThreshold;
            bindFeedbackTransform(constants["gTransform"], this.mTransform, this.mPivot, width, height);
            bindFeedbackColor(constants["gColor"], this.mColor);
            root["gSource"] = source;
            root["gMask"] = mask ?? this.mPlaceholder;
            root["gHistory"] = previous ?? this.mPlaceholder;
            root["gDestination"] = destination;
            root["gHistoryTarget"] = targets.textures[kHistoryChannel]!;
            this.mPass.execute(context, width, height);
        } catch (error) {
            // The tracker already counted this frame; resetting keeps the next frame consecutive for the ring.
            this.mRing.cancel();
            this.mTracker.reset();
            throw error;
        }
        this.mRing.commit(undefined);
    }

    /** Rejects graph wiring the pass cannot honour, before any history state advances. */
    private validateInputs(source: Texture, destination: Texture, mask: Texture | undefined): void {
        if (source.width !== destination.width || source.height !== destination.height) {
            throw new Error(
                `${kPassName}: src is ${source.width}x${source.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
        const needsMask = this.mKey === FeedbackKey.Mask || this.mKey === FeedbackKey.SubsetMask;
        if (needsMask && !mask) throw new Error(`${kPassName}: keyMode '${FeedbackKey[this.mKey]}' needs the 'mask' input`);
        if (needsMask && mask && (mask.width !== source.width || mask.height !== source.height)) {
            throw new Error(`${kPassName}: mask is ${mask.width}x${mask.height} but src is ${source.width}x${source.height}`);
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new TransformVideoFeedback(device, properties), {
    desc: "Recursive video feedback: the previous output zoomed, rotated, shifted and recolored under the keyed live frame",
});
