/**
 * RecursiveKaleidoscope: N-fold mirror symmetry (a kaleidoscope fold) about a centre, optionally coupled with the
 * transformed feedback of the previous output so that the symmetric space evolves recursively.
 *
 * Each output pixel folds into one wedge (KaleidoscopeFold.slang) and samples the live frame there. With feedback on,
 * the previous output is fetched through the TransformVideoFeedback transform about the same centre, recolored and
 * composited (FeedbackTransform.slang). The fold is applied last, so every frame is exactly symmetric while the
 * feedback evolves.
 *
 * Inputs : src (linear HDR color)
 * Output : dst (RGBA32Float; color and alpha are folded together)
 * Time   : the fold turns to rotation + angularSpeed * time, both explicit. Without feedback the pass is stateless and
 *          frames can be rendered in any order. Feedback parameters are per frame.
 * History: with feedback on, the previous output in a HistoryTextureRing (capacity 1) driven by a HistoryTracker; the
 *          first frame after any reset is the plain fold of src. With feedback off or the pass disabled no history is
 *          held, and turning feedback back on starts from a reset.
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
    type ShaderVar,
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
    readFeedbackColor,
    readFeedbackTransform,
    writeFeedbackSettings,
    type FeedbackColorSettings,
    type FeedbackPropertyNames,
    type FeedbackTransformSettings,
} from "./FeedbackTransform.js";
import { PropertyReader, type Vector2 } from "../Utils/PropertyReader.js";

const kPassName = "RecursiveKaleidoscope";
const kShaderFile = "RenderPasses/Temporal/RecursiveKaleidoscope.cs.slang";

// Only the previous output is fed back; older frames are already contained in it.
const kHistoryCapacity = 1;
const kHistoryChannel = "color";
// Full float precision: feedback re-reads its own output every frame, so half-float rounding would accumulate.
const kHistoryFormat = ResourceFormat.RGBA32Float;
// The budget covers frames up to 4096 x 4096 (DCI 4K and UHD); larger frames throw on their first execute.
const kMaximumHistoryDimension = 4096;
const kHistoryBudgetBytes =
    kMaximumHistoryDimension * kMaximumHistoryDimension * getFormatBytesPerBlock(kHistoryFormat) * (kHistoryCapacity + 1);

// Art range of the catalogue entry; at 24 segments each mirrored wedge is only 7.5 degrees wide.
const kMaximumSegments = 24;
const kFullTurn = 2 * Math.PI;
// One full turn either way; every other angle is equivalent to one in this range.
const kMaximumRotation = kFullTurn;
// Two turns per second; faster spins strobe at video frame rates.
const kMaximumAngularSpeed = 2 * kFullTurn;
// Same explicit-time range as the other batch passes. The angle is reduced in float64 before upload, so float32
// precision does not limit it.
const kMaximumTimeSeconds = 4096;

/** Property names of the shared feedback settings in this pass (prefixed: `rotation` here turns the fold). */
const kFeedbackPropertyNames: FeedbackPropertyNames = {
    zoom: "feedbackZoom",
    rotation: "feedbackRotation",
    translation: "feedbackTranslation",
    gain: "feedbackGain",
    hueRotation: "feedbackHueRotation",
    saturation: "feedbackSaturation",
    ceiling: "feedbackCeiling",
};

/** A slow inward pull with a slight turn: echoes of the folded pattern stream into the centre and fade. */
const kDefaultKaleidoscopeFeedback: FeedbackTransformSettings = { zoom: 0.98, rotation: 0.01, translation: [0, 0] };

/** Kaleidoscope fold with optional recursive feedback; stateless when feedback is off. */
export class RecursiveKaleidoscope extends RenderPass {
    // Defaults: a six-segment kaleidoscope at rest (no spin) with gentle recursive feedback.
    private mEnabled = true;
    private mSegments = 6;
    private mRotation = 0;
    private mAngularSpeed = 0;
    private mTime = 0;
    private mCenter: Vector2 = [0.5, 0.5];
    // Mirror keeps the corners filled: they fold to radii beyond the frame edge in most directions.
    private mEdge = FeedbackEdge.Mirror;
    private mFeedback = true;
    private mFeedbackAmount = 0.6;
    private mFeedbackComposite = FeedbackComposite.Mix;
    private mFeedbackTransform: FeedbackTransformSettings = kDefaultKaleidoscopeFeedback;
    private mFeedbackColor: FeedbackColorSettings = kDefaultFeedbackColor;
    private mPass: ComputePass | null = null;
    /** Sampled stand-in for gHistory when there is no previous output. */
    private mHistoryPlaceholder: Texture | null = null;
    /** Storage stand-in for gHistoryTarget on stateless frames (never written: gWriteHistory is 0). */
    private mHistoryTargetPlaceholder: Texture | null = null;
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
        const enabled = reader.boolean("enabled", this.mEnabled);
        const segments = reader.integer("segments", this.mSegments, 1, kMaximumSegments);
        const rotation = reader.number("rotation", this.mRotation, -kMaximumRotation, kMaximumRotation);
        const angularSpeed = reader.number("angularSpeed", this.mAngularSpeed, -kMaximumAngularSpeed, kMaximumAngularSpeed);
        const time = reader.number("time", this.mTime, 0, kMaximumTimeSeconds);
        const center = reader.vector2("center", this.mCenter, 0, 1);
        const edge = reader.enumeration("edgeMode", this.mEdge, FeedbackEdge);
        const feedback = reader.boolean("feedback", this.mFeedback);
        const feedbackAmount = reader.number("feedbackAmount", this.mFeedbackAmount, 0, 1);
        const feedbackComposite = reader.enumeration("feedbackComposite", this.mFeedbackComposite, FeedbackComposite);
        const feedbackTransform = readFeedbackTransform(reader, kFeedbackPropertyNames, this.mFeedbackTransform);
        const feedbackColor = readFeedbackColor(reader, kFeedbackPropertyNames, this.mFeedbackColor);
        reader.rejectUnknown();
        this.mEnabled = enabled;
        this.mSegments = segments;
        this.mRotation = rotation;
        this.mAngularSpeed = angularSpeed;
        this.mTime = time;
        this.mCenter = center;
        this.mEdge = edge;
        this.mFeedback = feedback;
        this.mFeedbackAmount = feedbackAmount;
        this.mFeedbackComposite = feedbackComposite;
        this.mFeedbackTransform = feedbackTransform;
        this.mFeedbackColor = feedbackColor;
    }

    /** Every property with owned values and enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            enabled: this.mEnabled,
            segments: this.mSegments,
            rotation: this.mRotation,
            angularSpeed: this.mAngularSpeed,
            time: this.mTime,
            center: [...this.mCenter],
            edgeMode: FeedbackEdge[this.mEdge]!,
            feedback: this.mFeedback,
            feedbackAmount: this.mFeedbackAmount,
            feedbackComposite: FeedbackComposite[this.mFeedbackComposite]!,
            ...writeFeedbackSettings(kFeedbackPropertyNames, this.mFeedbackTransform, this.mFeedbackColor),
        });
    }

    /** Drops the history: the next frame is the plain fold of src. */
    resetHistory(): void {
        this.mTracker.reset();
    }

    /** Packed bytes of the owned history textures; 0 while feedback is off or the pass is disabled. */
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
        addColorOutput(
            reflection,
            "dst",
            "Live color folded into mirror symmetry, with optional recursive feedback",
            ...compileData.defaultTexDims,
        );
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

        if (!this.mEnabled || !this.mFeedback) {
            // A stateless frame has no history to validate, so the tracker is not consulted. Dropping the ring frees
            // its memory and guarantees that turning feedback back on starts from a reset.
            if (this.mRing.allocatedBytes > 0) this.mRing.dispose(context);
            this.mTracker.reset();
            this.dispatch(context, source, destination, null, null);
            return;
        }

        const frame = this.mTracker.begin(this.scene, `${width}x${height}`);
        const targets = this.mRing.beginFrame(context, width, height, frame);
        try {
            const previous = targets.history[0]?.textures[kHistoryChannel] ?? null;
            this.dispatch(context, source, destination, previous, targets.textures[kHistoryChannel]!);
        } catch (error) {
            // The tracker already counted this frame; resetting keeps the next frame consecutive for the ring.
            this.mRing.cancel();
            this.mTracker.reset();
            throw error;
        }
        this.mRing.commit(undefined);
    }

    /** One compute dispatch; `previous` is null without history, `historyTarget` null on stateless frames. */
    private dispatch(
        context: RenderContext,
        source: Texture,
        destination: Texture,
        previous: Texture | null,
        historyTarget: Texture | null,
    ): void {
        const width = destination.width;
        const height = destination.height;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        this.mHistoryPlaceholder ??= this.createPlaceholder(ResourceBindFlags.ShaderResource);
        this.mHistoryTargetPlaceholder ??= this.createPlaceholder(ResourceBindFlags.UnorderedAccess);
        const root = this.mPass.getRootVar();
        const constants = root["CB"];
        constants["gDimensions"] = [width, height];
        constants["gFoldEnabled"] = this.mEnabled ? 1 : 0;
        constants["gHistoryValid"] = previous ? 1 : 0;
        constants["gWriteHistory"] = historyTarget ? 1 : 0;
        constants["gFeedbackAmount"] = this.mFeedbackAmount;
        constants["gFeedbackComposite"] = this.mFeedbackComposite;
        constants["gEdgeMode"] = this.mEdge;
        this.bindFold(constants["gFold"], width, height);
        // The feedback zooms and turns about the fold centre, so the recursion stays centred in the pattern.
        bindFeedbackTransform(constants["gFeedbackTransform"], this.mFeedbackTransform, this.mCenter, width, height);
        bindFeedbackColor(constants["gFeedbackColor"], this.mFeedbackColor);
        root["gSource"] = source;
        root["gHistory"] = previous ?? this.mHistoryPlaceholder;
        root["gDestination"] = destination;
        root["gHistoryTarget"] = historyTarget ?? this.mHistoryTargetPlaceholder;
        this.mPass.execute(context, width, height);
    }

    /** Fills the KaleidoscopeFold struct in pixel units, with the explicit-time angle reduced to one turn. */
    private bindFold(variable: ShaderVar, width: number, height: number): void {
        variable["center"] = [this.mCenter[0] * width, this.mCenter[1] * height];
        variable["rotation"] = foldAngle(this.mRotation, this.mAngularSpeed, this.mTime);
        variable["segments"] = this.mSegments;
    }

    /** A 1x1 zero RGBA32Float texture with the given binding. */
    private createPlaceholder(binding: ResourceBindFlags): Texture {
        return this.device.createTexture2D(1, 1, ResourceFormat.RGBA32Float, 1, 1, new Float32Array(4), binding);
    }
}

/**
 * The fold direction at an explicit time, in [0, 2 pi). Computed in float64 so that large times keep full angular
 * precision once the shader works in float32.
 */
function foldAngle(rotation: number, angularSpeed: number, time: number): number {
    const angle = (rotation + angularSpeed * time) % kFullTurn;
    return angle < 0 ? angle + kFullTurn : angle;
}

registerRenderPass(kPassName, (device, properties) => new RecursiveKaleidoscope(device, properties), {
    desc: "Kaleidoscope fold with explicit-time rotation and optional recursive feedback of the previous output",
});
