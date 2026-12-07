/**
 * Block-motion datamosh: the look of a compressed video whose I-frames were deleted (Nabil's "data moshing").
 *
 * Each new frame's motion vectors are reduced to one quantised motion per codec-style block and applied to the
 * previous OUTPUT rather than the previous input. Prediction errors therefore persist and accumulate: the old picture
 * keeps flowing with the new frame's movement, across shot cuts if asked to, until a keyframe (I-frame) restores the
 * clean source. Optional seeded intra refresh copies random blocks from the source, and a motion hold re-applies one
 * block motion field for several frames (the "bloom" smear). It is codec-like persistent structure, not random RGB
 * block offsets.
 *
 * Original implementation of the public P-frame motion-compensation concept; it mirrors no Falcor pass.
 *
 * Inputs : src  (linear HDR colour)
 *          mvec (GBufferRaster/GBufferRT motion vectors: previous minus current position in UV units, origin top left,
 *                camera jitter removed; the content of pixel p was at p + mvec * frameDim in the previous frame)
 * Output : dst  (RGBA32Float; rgb = datamoshed colour, alpha = src alpha)
 *
 * Frame clock: the caller sets `frameIndex` (presentation frame) before every execute. Any frame that is not the
 * previous frameIndex + 1 is a seek: history is reset and the frame is an I-frame. Replay must restart from a keyframe.
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    getFormatBytesPerBlock,
    readFrameClockState,
    registerRenderPass,
    seededHash,
    seededUniform,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { HistoryTracker, type HistoryFrame } from "../Utils/History.js";
import { HistoryTextureRing } from "../Utils/HistoryTextureRing.js";

const kEstimateShaderFile = "RenderPasses/Temporal/BlockMotionEstimate.cs.slang";
const kDatamoshShaderFile = "RenderPasses/Temporal/BlockMotionDatamosh.cs.slang";

// H.264's smallest motion partition is 4x4 and HEVC's largest coding tree unit is 64x64. 16x16 is the classic
// MPEG-2 / H.264 macroblock.
const kMinimumBlockSize = 4;
const kMaximumBlockSize = 64;
const kDefaultBlockSize = 16;
// Integer controls (frame clock, keyframes, seed, hold length) are uint32 so they feed the seeded hash directly.
const kUint32Maximum = 0xffffffff;
// The history budget covers outputs up to 4096x4096 (DCI 4K and square 4K renders). Larger outputs are rejected up
// front instead of exceeding this documented ceiling.
const kMaximumOutputDimension = 4096;
// One previous frame is retained; HistoryTextureRing adds the current writer slot to every budget.
const kHistoryCapacity = 1;
const kHistorySlots = kHistoryCapacity + 1;
const kHistoryFormat = ResourceFormat.RGBA32Float;
const kHistoryTexelBytes = getFormatBytesPerBlock(kHistoryFormat);
const kOutputHistoryMaxBytes = kMaximumOutputDimension * kMaximumOutputDimension * kHistoryTexelBytes * kHistorySlots;
const kMaximumBlockGridDimension = Math.ceil(kMaximumOutputDimension / kMinimumBlockSize);
const kMotionHistoryMaxBytes = kMaximumBlockGridDimension * kMaximumBlockGridDimension * kHistoryTexelBytes * kHistorySlots;
const kOutputChannel = "color";
const kMotionChannel = "blockMotion";
// SeededNoise stream of the per-frame intra-refresh draw; streams keep independent seeded controls apart.
const kIntraRefreshStream = 1;
// HistoryFrame.reason values (History.ts) that mark a shot boundary rather than a loss of valid history.
const kShotBoundaryReasons: readonly string[] = ["scene", "camera", "camera-reset", "camera-cut"];
// Reason passed to HistoryTracker.reset() when the presentation clock jumps.
const kSeekResetReason = "seek";

/** Sub-pixel resolution of the quantised block motion; the value is the number of motion steps per pixel. */
export enum MotionPrecision {
    /** Whole pixels (H.261 style); the prediction is a bit-exact copy of reference texels. */
    FullPixel = 1,
    /** Half pixels (MPEG-1 / MPEG-2 style), bilinearly interpolated. */
    HalfPixel = 2,
    /** Quarter pixels (MPEG-4 ASP / H.264 style), bilinearly interpolated. */
    QuarterPixel = 4,
}

/** Response to a shot boundary detected by HistoryTracker (scene or camera change, camera history reset, primed cut). */
export enum DatamoshCutMode {
    /** The cut is an I-frame: the new shot starts clean (the project's history contract). */
    Keyframe,
    /** The cut's I-frame is deleted: the new shot's motion keeps pushing the previous shot's pixels. */
    Mosh,
}

/** Every property name the pass understands; anything else is rejected so that typos fail loudly. */
const kPropertyNames: readonly string[] = [
    "frameIndex",
    "keyframes",
    "keyframeInterval",
    "blockSize",
    "motionPrecision",
    "residual",
    "refreshProbability",
    "seed",
    "motionHoldFrames",
    "cutMode",
];

/**
 * Host reference of the seeded intra-refresh decision of one block, bit-identical to BlockMotionEstimate.cs.slang.
 * Blocks are indexed row-major (blockY * blocksPerRow + blockX) on the grid of the current block size.
 */
export function isIntraRefreshedBlock(seed: number, frameIndex: number, blockIndex: number, probability: number): boolean {
    // The shader compares against the float32 constant-buffer value, so the host must round the same way.
    return seededUniform(intraRefreshFrameSeed(seed, frameIndex), blockIndex) < Math.fround(probability);
}

/** Datamosh by advecting the previous output with quantised per-block motion; see the file header for the contract. */
export class BlockMotionDatamosh extends RenderPass {
    // Authored recipe; see docs/block-motion-datamosh.md for ranges and meaning.
    private mFrameIndex = 0;
    private mKeyframes: readonly number[] = [];
    private mKeyframeSet: ReadonlySet<number> = new Set<number>();
    private mKeyframeInterval = 0;
    private mBlockSize = kDefaultBlockSize;
    private mMotionPrecision = MotionPrecision.FullPixel;
    private mResidual = 0;
    private mRefreshProbability = 0;
    private mSeed = 0;
    private mMotionHoldFrames = 0;
    private mCutMode = DatamoshCutMode.Keyframe;

    // Frame clock, rebuilt exactly by any replay that starts from a keyframe.
    /** Presentation frame of the last committed frame; null forces the next frame to be a seek. */
    private mLastFrameIndex: number | null = null;
    /** Consecutive frames since the last history reset: the clock of both history rings. */
    private mFramesSinceReset = 0;
    /** Frames since the last I-frame (0 on the I-frame itself): the phase of the motion hold. */
    private mFramesSinceIntraFrame = 0;

    private readonly mHistory = new HistoryTracker();
    private readonly mOutputRing: HistoryTextureRing;
    private readonly mMotionRing: HistoryTextureRing;
    private mEstimatePass: ComputePass | null = null;
    private mDatamoshPass: ComputePass | null = null;
    /** 1x1 texture bound where a history texture is not read this frame (WebGPU needs every binding filled). */
    private mPlaceholder: Texture | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mOutputRing = new HistoryTextureRing(device, {
            capacity: kHistoryCapacity,
            maxBytes: kOutputHistoryMaxBytes,
            channels: { [kOutputChannel]: kHistoryFormat },
            name: "BlockMotionDatamosh::output",
        });
        this.mMotionRing = new HistoryTextureRing(device, {
            capacity: kHistoryCapacity,
            maxBytes: kMotionHistoryMaxBytes,
            channels: { [kMotionChannel]: kHistoryFormat },
            name: "BlockMotionDatamosh::blockMotion",
        });
        this.setProperties(properties);
    }

    /** Updates are atomic: every value is validated before any is applied, and an Error leaves the recipe unchanged. */
    override setProperties(properties: Properties): void {
        for (const [name] of properties.entries()) {
            if (!kPropertyNames.includes(name)) throw new Error(`BlockMotionDatamosh has no property '${name}'`);
        }
        const frameIndex = readInteger(properties, "frameIndex", this.mFrameIndex, 0, kUint32Maximum);
        const keyframes = readKeyframes(properties, this.mKeyframes);
        const keyframeInterval = readInteger(properties, "keyframeInterval", this.mKeyframeInterval, 0, kUint32Maximum);
        const blockSize = readInteger(properties, "blockSize", this.mBlockSize, kMinimumBlockSize, kMaximumBlockSize);
        const motionPrecision = readEnumName(properties, "motionPrecision", MotionPrecision, this.mMotionPrecision) as MotionPrecision;
        const residual = readNumber(properties, "residual", this.mResidual, 0, 1);
        const refreshProbability = readNumber(properties, "refreshProbability", this.mRefreshProbability, 0, 1);
        const seed = readInteger(properties, "seed", this.mSeed, 0, kUint32Maximum);
        const motionHoldFrames = readInteger(properties, "motionHoldFrames", this.mMotionHoldFrames, 0, kUint32Maximum);
        const cutMode = readEnumName(properties, "cutMode", DatamoshCutMode, this.mCutMode) as DatamoshCutMode;

        this.mFrameIndex = frameIndex;
        this.mKeyframes = keyframes;
        this.mKeyframeSet = new Set(keyframes);
        this.mKeyframeInterval = keyframeInterval;
        this.mBlockSize = blockSize;
        this.mMotionPrecision = motionPrecision;
        this.mResidual = residual;
        this.mRefreshProbability = refreshProbability;
        this.mSeed = seed;
        this.mMotionHoldFrames = motionHoldFrames;
        this.mCutMode = cutMode;
    }

    /** Every property, enums by name; feeding the result back to setProperties() reproduces the recipe. */
    override getProperties(): Properties {
        return new Properties({
            frameIndex: this.mFrameIndex,
            keyframes: [...this.mKeyframes],
            keyframeInterval: this.mKeyframeInterval,
            blockSize: this.mBlockSize,
            motionPrecision: MotionPrecision[this.mMotionPrecision]!,
            residual: this.mResidual,
            refreshProbability: this.mRefreshProbability,
            seed: this.mSeed,
            motionHoldFrames: this.mMotionHoldFrames,
            cutMode: DatamoshCutMode[this.mCutMode]!,
        });
    }

    /** Drops all history: the next frame is an I-frame (an exact copy of src). */
    resetHistory(): void {
        this.mHistory.reset();
    }

    /** Packed bytes currently held by the output and block-motion history rings. */
    get allocatedHistoryBytes(): number {
        return this.mOutputRing.allocatedBytes + this.mMotionRing.allocatedBytes;
    }

    /**
     * Releases the history rings and the placeholder. RenderGraph has no teardown hook on the web, so the owner calls
     * this when it discards the pass. The pass stays usable: the next frame reallocates and is an I-frame.
     */
    dispose(context: RenderContext): void {
        this.mOutputRing.dispose(context);
        this.mMotionRing.dispose(context);
        this.mPlaceholder?.destroy();
        this.mPlaceholder = null;
        this.mLastFrameIndex = null;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflection.addInput("src", "Linear HDR colour of the new frame").bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addInput("mvec", "Motion vectors (UV, previous minus current position)").bindFlags(ResourceBindFlags.ShaderResource);
        reflection
            .addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter clock (uses frameIndex)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        reflection
            .addOutput("dst", "Datamoshed colour with src alpha")
            .texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return reflection;
    }

    /** Renders presentation frame `frameIndex`: block motion estimation, then motion compensation of the last output. */
    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const motionVectors = renderData.getTexture("mvec");
        const destination = renderData.getTexture("dst");
        if (!source || !motionVectors || !destination) return;
        const width = destination.width;
        const height = destination.height;
        validateFrameSize(source, motionVectors, width, height);

        const clock = readFrameClockState(renderData, "clock", "BlockMotionDatamosh");
        const frameIndex = clock ? clock.frameIndex : this.mFrameIndex;
        const frame = this.beginHistoryFrame(width, height, frameIndex);
        const blocksX = Math.ceil(width / this.mBlockSize);
        const blocksY = Math.ceil(height / this.mBlockSize);
        try {
            const outputTargets = this.mOutputRing.beginFrame(context, width, height, frame);
            const motionTargets = this.mMotionRing.beginFrame(context, blocksX, blocksY, frame);
            // No retained reference picture (after any reset, resize or dispose) means an I-frame.
            const reference = outputTargets.history[0]?.textures[kOutputChannel];
            const isIntraFrame = reference === undefined || this.isKeyframe(frameIndex);
            const framesSinceIntraFrame = isIntraFrame ? 0 : this.mFramesSinceIntraFrame + 1;
            // A held field is re-applied for motionHoldFrames frames after each estimate. The first P-frame after an
            // I-frame always estimates, so a replay that starts from any keyframe reproduces the hold phase.
            const heldMotion = motionTargets.history[0]?.textures[kMotionChannel];
            const isHoldFrame = (framesSinceIntraFrame - 1) % (this.mMotionHoldFrames + 1) !== 0;
            const reuseHeldMotion = !isIntraFrame && isHoldFrame && heldMotion !== undefined;
            const blockMotion = motionTargets.textures[kMotionChannel]!;

            this.estimateBlockMotion(context, motionVectors, reuseHeldMotion ? heldMotion : null, blockMotion, blocksX, blocksY, frameIndex);
            this.compensateMotion(
                context,
                source,
                isIntraFrame ? null : reference,
                blockMotion,
                destination,
                outputTargets.textures[kOutputChannel]!,
            );

            this.mMotionRing.commit(undefined);
            this.mOutputRing.commit(undefined);
            this.mLastFrameIndex = frameIndex;
            this.mFramesSinceReset = frame.frameIndex;
            this.mFramesSinceIntraFrame = framesSinceIntraFrame;
        } catch (error) {
            // cancel() is a no-op on a ring without a pending writer, so both rings can be cancelled unconditionally.
            this.mMotionRing.cancel();
            this.mOutputRing.cancel();
            // HistoryTracker already advanced; forcing a seek makes the next frame a clean I-frame.
            this.mLastFrameIndex = null;
            throw error;
        }
    }

    /** True when the presentation frame is an explicit or periodic keyframe. */
    private isKeyframe(frameIndex: number): boolean {
        if (this.mKeyframeSet.has(frameIndex)) return true;
        return this.mKeyframeInterval > 0 && frameIndex % this.mKeyframeInterval === 0;
    }

    /**
     * Applies the presentation clock and the cut mode on top of HistoryTracker. A non-consecutive frameIndex is a
     * seek and resets. In Mosh cut mode a shot boundary keeps the history so the new shot moshes the old pixels; all
     * other reasons (fresh, explicit, seek, resolution) still reset. The returned frame drives both history rings.
     */
    private beginHistoryFrame(width: number, height: number, frameIndex: number): HistoryFrame {
        const isConsecutive = this.mLastFrameIndex !== null && frameIndex === this.mLastFrameIndex + 1;
        if (!isConsecutive) this.mHistory.reset(kSeekResetReason);
        const tracked = this.mHistory.begin(this.scene, `${width}x${height}`);
        const carriesAcrossCut = this.mCutMode === DatamoshCutMode.Mosh && kShotBoundaryReasons.includes(tracked.reason);
        const reset = tracked.reset && !carriesAcrossCut;
        return { frameIndex: reset ? 0 : this.mFramesSinceReset + 1, reset, reason: reset ? tracked.reason : "" };
    }

    /** First dispatch: one quantised motion and one refresh decision per block (BlockMotionEstimate.cs.slang). */
    private estimateBlockMotion(
        context: RenderContext,
        motionVectors: Texture,
        heldMotion: Texture | null,
        blockMotion: Texture,
        blocksX: number,
        blocksY: number,
        frameIndex: number,
    ): void {
        this.mEstimatePass ??= ComputePass.create(this.device, { path: kEstimateShaderFile });
        const root = this.mEstimatePass.getRootVar();
        root["CB"]["gFrameDim"] = [motionVectors.width, motionVectors.height];
        root["CB"]["gBlockGridDim"] = [blocksX, blocksY];
        root["CB"]["gBlockSize"] = this.mBlockSize;
        root["CB"]["gMotionStepsPerPixel"] = this.mMotionPrecision;
        root["CB"]["gReuseHeldMotion"] = heldMotion ? 1 : 0;
        root["CB"]["gRefreshProbability"] = this.mRefreshProbability;
        root["CB"]["gRefreshFrameSeed"] = intraRefreshFrameSeed(this.mSeed, frameIndex);
        root["gMotionVectors"] = motionVectors;
        root["gHeldBlockMotion"] = heldMotion ?? this.placeholder();
        root["gBlockMotion"] = blockMotion;
        this.mEstimatePass.execute(context, blocksX, blocksY);
    }

    /** Second dispatch: predicts every pixel from the reference picture, or copies src (BlockMotionDatamosh.cs.slang). */
    private compensateMotion(
        context: RenderContext,
        source: Texture,
        reference: Texture | null,
        blockMotion: Texture,
        destination: Texture,
        nextReference: Texture,
    ): void {
        this.mDatamoshPass ??= ComputePass.create(this.device, { path: kDatamoshShaderFile });
        const root = this.mDatamoshPass.getRootVar();
        root["CB"]["gFrameDim"] = [destination.width, destination.height];
        root["CB"]["gBlockSize"] = this.mBlockSize;
        root["CB"]["gIntraFrame"] = reference ? 0 : 1;
        root["CB"]["gResidual"] = this.mResidual;
        root["gSource"] = source;
        root["gReference"] = reference ?? this.placeholder();
        root["gBlockMotion"] = blockMotion;
        root["gDestination"] = destination;
        root["gNextReference"] = nextReference;
        this.mDatamoshPass.execute(context, destination.width, destination.height);
    }

    /** Lazily created 1x1 zero texture for bindings the shaders do not read this frame. */
    private placeholder(): Texture {
        this.mPlaceholder ??= this.device.createTexture2D(
            1,
            1,
            kHistoryFormat,
            1,
            1,
            new Float32Array(4),
            ResourceBindFlags.ShaderResource,
        );
        return this.mPlaceholder;
    }
}

/** Per-frame seed of the intra-refresh draw; the shader indexes it by block. */
function intraRefreshFrameSeed(seed: number, frameIndex: number): number {
    return seededHash(seed, frameIndex, kIntraRefreshStream);
}

/** Inputs must match the output exactly: blocks and motion vectors are addressed in output pixels. */
function validateFrameSize(source: Texture, motionVectors: Texture, width: number, height: number): void {
    if (source.width !== width || source.height !== height) {
        throw new Error("BlockMotionDatamosh src dimensions must match the graph output");
    }
    if (motionVectors.width !== width || motionVectors.height !== height) {
        throw new Error("BlockMotionDatamosh mvec dimensions must match the graph output");
    }
    if (width > kMaximumOutputDimension || height > kMaximumOutputDimension) {
        throw new Error(`BlockMotionDatamosh supports outputs up to ${kMaximumOutputDimension}x${kMaximumOutputDimension}`);
    }
}

/** A finite number in [minimum, maximum]; absent properties keep the fallback. */
function readNumber(properties: Properties, name: string, fallback: number, minimum: number, maximum: number): number {
    const value: PropertyValue = properties.get(name, fallback);
    if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`BlockMotionDatamosh ${name} must be a number in [${minimum}, ${maximum}]`);
    }
    return value;
}

/** An integer in [minimum, maximum]; a fractional value would silently alias a neighbouring integer. */
function readInteger(properties: Properties, name: string, fallback: number, minimum: number, maximum: number): number {
    const value: PropertyValue = properties.get(name, fallback);
    if (typeof value !== "number" || !Number.isInteger(value) || value < minimum || value > maximum) {
        throw new Error(`BlockMotionDatamosh ${name} must be an integer in [${minimum}, ${maximum}]`);
    }
    return value;
}

/** Keyframes as a sorted list of unique uint32 presentation frames. */
function readKeyframes(properties: Properties, fallback: readonly number[]): readonly number[] {
    const value = properties.getOpt<PropertyValue>("keyframes");
    if (value === undefined) return fallback;
    const isFrameList =
        Array.isArray(value) &&
        value.every((frame) => typeof frame === "number" && Number.isInteger(frame) && frame >= 0 && frame <= kUint32Maximum);
    if (!isFrameList) throw new Error(`BlockMotionDatamosh keyframes must be a list of integers in [0, ${kUint32Maximum}]`);
    return [...new Set(value as number[])].sort((first, second) => first - second);
}

/** An enum member given by name; numeric strings and unknown names are rejected. */
function readEnumName(properties: Properties, name: string, enumObject: Record<string, string | number>, fallback: number): number {
    const value = properties.getOpt<PropertyValue>(name);
    if (value === undefined) return fallback;
    const member = typeof value === "string" ? enumObject[value] : undefined;
    if (typeof member !== "number") {
        const names = Object.keys(enumObject).filter((key) => Number.isNaN(Number(key)));
        throw new Error(`BlockMotionDatamosh ${name} must be one of ${names.join(", ")}`);
    }
    return member;
}

registerRenderPass("BlockMotionDatamosh", (device, properties) => new BlockMotionDatamosh(device, properties), {
    desc: "Datamosh: quantised block motion advects the previous output until an explicit keyframe restores the source",
});
