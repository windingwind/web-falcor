/**
 * DepthAwareTimeEcho: past copies of a selected subject composited into the live frame with correct depth order,
 * as in music-video duplicate walks (Kylie Minogue, "Come Into My World", 2002) and stroboscopic afterimages.
 *
 * Each frame the visible subject (a SubsetRaster subsetMask selects it by geometry instance) is stored with its view
 * depth in a HistoryTextureRing. Up to eight echoes are read back, either as continuously delayed copies (Delayed:
 * echo k shows the subject k * echoSpacing frames ago, still moving) or as frozen samples (Strobe: the subject at
 * every echoSpacing-th frame). An echo shows only where it lies in front of the live surface, so live geometry and
 * the live subject occlude it; overlapping echoes are blended far to near. Opacity decays per echo.
 *
 * Screen reprojection keeps echoes at their captured pixels (a locked-off camera, or a deliberate screen-space
 * trail). World reprojection rebuilds each captured texel in world space with the camera it was captured with and
 * forward-splats it into the current camera, so echoes stay anchored in the scene while the camera moves. Surfaces
 * the subject never showed to the camera cannot be revealed: a past copy seen from a new side keeps its old face.
 *
 * Inputs : src         (linear HDR color)
 *          posW        (world position from GBufferRaster; w = 0 where there is no geometry)
 *          subjectMask (optional SubsetRaster subsetMask; unconnected = every surface is echoed)
 * Output : dst         (RGBA32Float; alpha = src alpha)
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { HistoryTracker, type HistoryFrame } from "../Utils/History.js";
import { HistoryTextureRing, type HistoryTextureSnapshot } from "../Utils/HistoryTextureRing.js";
import { addColorOutput, addTexInput, cameraData } from "../Stylize/StyleCommon.js";

const kPassName = "DepthAwareTimeEcho";
const kCaptureShader = "RenderPasses/Temporal/TimeEchoCapture.cs.slang";
const kSplatShader = "RenderPasses/Temporal/TimeEchoSplat.cs.slang";
const kCompositeShader = "RenderPasses/Temporal/TimeEchoComposite.cs.slang";

// Mirrors kMaxEchoes in TimeEchoComposite.cs.slang: eight history slots plus the frame inputs stay within
// WebGPU's guaranteed 16 sampled textures per shader stage.
const kMaxEchoes = 8;
// Four seconds at 30 fps; Delayed timing keeps echoCount * echoSpacing frames, so longer gaps exceed any
// reasonable memory budget at full resolution.
const kMaxEchoSpacing = 120;
const kHistoryChannel = "echo";
// Half floats keep HDR color up to 65504 and depth to 11 significant bits (about 1 cm at 20 m, below the default
// depth bias), at half the memory of RGBA32Float; Delayed timing stores many frames.
const kHistoryFormat = ResourceFormat.RGBA16Float;
const kBytesPerMiB = 1024 * 1024;
// 512 MiB holds 32 history frames (write slot included) at 1920 x 1080; it is a ceiling, not an allocation.
const kDefaultHistoryBudgetMiB = 512;
const kMaximumHistoryBudgetMiB = 16384;
// One 32-bit atomic per pixel and echo slot in each world-reprojection buffer (depth key, winning texel).
const kSplatElementBytes = 4;
// Generous scene-scale bounds: a bias above 10 m would hide every echo of a human-sized subject.
const kMaximumDepthBias = 10;
// Tints are HDR multipliers; 16 matches the color range of the other film and temporal passes.
const kMaximumTint = 16;

/** How echoes sample the past. */
export enum EchoTiming {
    /** Echo k shows the subject exactly k * echoSpacing frames ago; the copies keep moving (duplicate walk). */
    Delayed = 0,
    /** Echo k is the k-th most recent sample taken every echoSpacing frames; the copies are frozen (strobe). */
    Strobe = 1,
}

/** Where captured echoes appear when the camera moves. */
export enum EchoReprojection {
    /** At their captured pixels: camera-locked, like a video echo applied in editing. */
    Screen = 0,
    /** At their captured world positions, re-projected into the current camera. */
    World = 1,
}

/** Which pixels are captured; follows from the wiring. Values mirror kSubject* in TimeEchoCapture.cs.slang. */
enum EchoSubject {
    AllGeometry = 0,
    Mask = 1,
}

type Color = [number, number, number];

/** The capture camera of one history frame, as EchoProjection.slang's EchoCamera needs it. */
interface EchoCameraData {
    readonly viewRows: readonly (readonly number[])[];
    readonly tanHalfFov: readonly [number, number];
}

type EchoSnapshot = HistoryTextureSnapshot<EchoCameraData>;

/** History slots read this frame (newest first) and, on capture frames, the slot to write. */
interface EchoFramePlan {
    readonly echoes: readonly EchoSnapshot[];
    readonly writer: Readonly<Record<string, Texture>> | null;
    readonly previous: readonly EchoSnapshot[];
}

/** Depth-ordered time echoes of a selected subject, delayed or stroboscopic, screen- or world-anchored. */
export class DepthAwareTimeEcho extends RenderPass {
    private mEchoCount = 4;
    private mEchoSpacing = 6;
    private mTiming = EchoTiming.Delayed;
    // Defaults: the newest copy at 60% and each older one at 70% of the next, tinted cool so copies read as copies.
    private mOpacity = 0.6;
    private mDecay = 0.7;
    private mTint: Color = [0.55, 0.8, 1];
    private mTintStrength = 0.35;
    /** Two centimetres: coincident surfaces (an echo of a still subject) keep the live frame on top. */
    private mDepthBias = 0.02;
    private mReprojection = EchoReprojection.World;
    private mHistoryBudgetMiB = kDefaultHistoryBudgetMiB;

    private readonly mTracker = new HistoryTracker();
    private mRing: HistoryTextureRing<EchoCameraData> | null = null;
    private mRingCapacity = 0;
    private mRingBudgetMiB = 0;
    /** Strobe timing commits only sample frames; these are the committed samples, newest first. */
    private mStrobeSamples: EchoSnapshot[] = [];
    private mNextStrobeSample = 0;

    private mCapturePass: ComputePass | null = null;
    private mSplatDepthPass: ComputePass | null = null;
    private mSplatTexelPass: ComputePass | null = null;
    private mCompositePass: ComputePass | null = null;
    private mNearestDepth: Buffer | null = null;
    private mNearestTexel: Buffer | null = null;
    /** Bound to echo slots, the mask and the splat buffers when unused (WebGPU needs every binding filled). */
    private mPlaceholderTexture: Texture | null = null;
    private mPlaceholderBuffer: Buffer | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        rejectUnknownProperties(properties);
        const echoCount = readInteger(properties, "echoCount", this.mEchoCount, 1, kMaxEchoes);
        const echoSpacing = readInteger(properties, "echoSpacing", this.mEchoSpacing, 1, kMaxEchoSpacing);
        const timing = readEnum(properties, "timing", EchoTiming, this.mTiming);
        const opacity = readNumber(properties, "opacity", this.mOpacity, 0, 1);
        const decay = readNumber(properties, "decay", this.mDecay, 0, 1);
        const tint = readColor(properties, "tint", this.mTint);
        const tintStrength = readNumber(properties, "tintStrength", this.mTintStrength, 0, 1);
        const depthBias = readNumber(properties, "depthBias", this.mDepthBias, 0, kMaximumDepthBias);
        const reprojection = readEnum(properties, "reprojection", EchoReprojection, this.mReprojection);
        const budget = readInteger(properties, "historyBudgetMiB", this.mHistoryBudgetMiB, 1, kMaximumHistoryBudgetMiB);
        this.mEchoCount = echoCount;
        this.mEchoSpacing = echoSpacing;
        this.mTiming = timing;
        this.mOpacity = opacity;
        this.mDecay = decay;
        this.mTint = tint;
        this.mTintStrength = tintStrength;
        this.mDepthBias = depthBias;
        this.mReprojection = reprojection;
        this.mHistoryBudgetMiB = budget;
    }

    /** Every property with owned values and enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            echoCount: this.mEchoCount,
            echoSpacing: this.mEchoSpacing,
            timing: EchoTiming[this.mTiming]!,
            opacity: this.mOpacity,
            decay: this.mDecay,
            tint: [...this.mTint],
            tintStrength: this.mTintStrength,
            depthBias: this.mDepthBias,
            reprojection: EchoReprojection[this.mReprojection]!,
            historyBudgetMiB: this.mHistoryBudgetMiB,
        });
    }

    /** Drops every captured frame: the next frame shows no echoes. */
    resetHistory(): void {
        this.mTracker.reset();
    }

    /** Bytes of owned GPU memory: history slots (including the write slot) plus world-reprojection buffers. */
    get allocatedBytes(): number {
        const splatBytes = (this.mNearestDepth?.size ?? 0) + (this.mNearestTexel?.size ?? 0);
        return (this.mRing?.allocatedBytes ?? 0) + splatBytes;
    }

    /** Releases all owned GPU memory. The pass stays usable and starts from a reset on its next execute. */
    dispose(context: RenderContext): void {
        this.mRing?.dispose(context);
        this.mRing = null;
        this.releaseSplatBuffers(context);
        this.mStrobeSamples = [];
        this.mTracker.reset();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear HDR live color");
        addTexInput(reflection, "posW", "World position (GBufferRaster posW; w = 0 without geometry)");
        addTexInput(reflection, "subjectMask", "SubsetRaster subsetMask selecting the echoed subject", true);
        addColorOutput(reflection, "dst", "Live color with depth-ordered echoes of the subject", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const position = renderData.getTexture("posW");
        const destination = renderData.getTexture("dst");
        if (!source || !position || !destination) return;
        const subjectMask = renderData.getTexture("subjectMask") ?? null;
        const scene = this.scene;
        if (!scene) throw new Error(`${kPassName}: needs a scene (its camera defines echo depth and reprojection)`);
        validateInputSizes(destination, [source, position, subjectMask]);

        const width = destination.width;
        const height = destination.height;
        this.prepareRing(context);
        const frame = this.mTracker.begin(scene, this.historyKey(width, height));
        const camera = echoCamera(scene);
        const plan = this.beginEchoFrame(context, width, height, frame);
        try {
            if (this.mReprojection === EchoReprojection.World && plan.echoes.length > 0) {
                this.splatEchoes(context, plan.echoes, camera, width, height);
            }
            this.composite(context, source, position, destination, plan.echoes, camera);
            if (plan.writer) {
                this.capture(context, source, position, subjectMask, plan.writer[kHistoryChannel]!, camera);
                this.commitEchoFrame(plan, camera);
            }
        } catch (error) {
            // The tracker already counted this frame; a reset keeps the ring's frame sequence consistent.
            if (plan.writer) this.mRing!.cancel();
            this.mStrobeSamples = [];
            this.mTracker.reset();
            throw error;
        }
    }

    /** Changing timing, count or spacing changes which frames are kept, so it starts a new history. */
    private historyKey(width: number, height: number): string {
        return `${width}x${height}:${EchoTiming[this.mTiming]}:${this.mEchoCount}x${this.mEchoSpacing}`;
    }

    /** Frames kept by the ring: every frame back to the oldest delayed echo, or one per strobe sample. */
    private requiredCapacity(): number {
        return this.mTiming === EchoTiming.Delayed ? this.mEchoCount * this.mEchoSpacing : this.mEchoCount;
    }

    /** (Re)creates the ring when its capacity or budget changed; the old frames are released first. */
    private prepareRing(context: RenderContext): void {
        const capacity = this.requiredCapacity();
        if (this.mRing && capacity === this.mRingCapacity && this.mHistoryBudgetMiB === this.mRingBudgetMiB) return;
        this.mRing?.dispose(context);
        this.mRing = new HistoryTextureRing<EchoCameraData>(this.device, {
            capacity,
            maxBytes: this.mHistoryBudgetMiB * kBytesPerMiB,
            channels: { [kHistoryChannel]: kHistoryFormat },
            name: `${kPassName}::history`,
        });
        this.mRingCapacity = capacity;
        this.mRingBudgetMiB = this.mHistoryBudgetMiB;
        this.mStrobeSamples = [];
        this.mTracker.reset();
    }

    /** Selects this frame's echoes and, when this frame is captured, opens its history slot. */
    private beginEchoFrame(context: RenderContext, width: number, height: number, frame: HistoryFrame): EchoFramePlan {
        const ring = this.mRing!;
        if (this.mTiming === EchoTiming.Delayed) {
            const targets = ring.beginFrame(context, width, height, frame);
            const echoes: EchoSnapshot[] = [];
            for (let echo = 1; echo <= this.mEchoCount; echo++) {
                // history[0] is the previous frame, so the frame `age` frames ago is history[age - 1].
                const snapshot = targets.history[echo * this.mEchoSpacing - 1];
                if (!snapshot) break;
                echoes.push(snapshot);
            }
            return { echoes, writer: targets.textures, previous: targets.history };
        }

        if (frame.reset) {
            this.mStrobeSamples = [];
            this.mNextStrobeSample = 0;
        }
        // A reset always lands on frame 0, a sample frame, so the sample sequence restarts with the history.
        if (frame.frameIndex % this.mEchoSpacing !== 0) {
            return { echoes: this.mStrobeSamples, writer: null, previous: this.mStrobeSamples };
        }
        const sampleFrame: HistoryFrame = { frameIndex: this.mNextStrobeSample, reset: frame.reset, reason: frame.reason };
        const targets = ring.beginFrame(context, width, height, sampleFrame);
        return { echoes: targets.history.slice(0, this.mEchoCount), writer: targets.textures, previous: targets.history };
    }

    /** Publishes the captured slot; strobe timing also remembers it for the frames until the next sample. */
    private commitEchoFrame(plan: EchoFramePlan, camera: EchoCameraData): void {
        this.mRing!.commit(camera);
        if (this.mTiming !== EchoTiming.Strobe) return;
        // The ring recycles slots only in beginFrame, which strobe timing calls on the next sample frame; until
        // then the committed writer and the earlier samples remain valid snapshots.
        const committed: EchoSnapshot = { frameIndex: this.mNextStrobeSample, textures: plan.writer!, metadata: camera };
        this.mStrobeSamples = [committed, ...plan.previous].slice(0, this.mEchoCount);
        this.mNextStrobeSample++;
    }

    /** World reprojection: forward-splat every echo slot into the current camera (TimeEchoSplat.cs.slang). */
    private splatEchoes(
        context: RenderContext,
        echoes: readonly EchoSnapshot[],
        camera: EchoCameraData,
        width: number,
        height: number,
    ): void {
        const pixelCount = width * height;
        const [nearestDepth, nearestTexel] = this.prepareSplatBuffers(context, this.mEchoCount * pixelCount);
        context.clearBuffer(nearestDepth);
        context.clearBuffer(nearestTexel);
        this.mSplatDepthPass ??= ComputePass.create(this.device, { path: kSplatShader, csEntry: "splatDepth" });
        this.mSplatTexelPass ??= ComputePass.create(this.device, { path: kSplatShader, csEntry: "splatTexel" });
        echoes.forEach((echo, slot) => {
            // All depth splats of a slot must finish before its texel splats compare against the winning key.
            for (const pass of [this.mSplatDepthPass!, this.mSplatTexelPass!]) {
                const root = pass.getRootVar();
                const constants = root["CB"];
                constants["gDimensions"] = [width, height];
                constants["gSlotOffset"] = slot * pixelCount;
                bindEchoCamera(constants["gCaptureCamera"], echo.metadata);
                bindEchoCamera(constants["gCurrentCamera"], camera);
                root["gEcho"] = echo.textures[kHistoryChannel]!;
                root["gNearestDepth"] = nearestDepth;
                root["gNearestTexel"] = nearestTexel;
                pass.execute(context, width, height);
            }
        });
    }

    /** Blends the echoes in front of the live surface over the live frame (TimeEchoComposite.cs.slang). */
    private composite(
        context: RenderContext,
        source: Texture,
        position: Texture,
        destination: Texture,
        echoes: readonly EchoSnapshot[],
        camera: EchoCameraData,
    ): void {
        this.mCompositePass ??= ComputePass.create(this.device, { path: kCompositeShader });
        const placeholderTexture = this.placeholderTexture();
        const world = this.mReprojection === EchoReprojection.World && echoes.length > 0;
        const root = this.mCompositePass.getRootVar();
        const constants = root["CB"];
        constants["gDimensions"] = [destination.width, destination.height];
        constants["gEchoCount"] = echoes.length;
        constants["gReprojection"] = this.mReprojection;
        constants["gDepthBias"] = this.mDepthBias;
        constants["gTintStrength"] = this.mTintStrength;
        constants["gTint"] = [...this.mTint];
        constants["gEchoOpacity"] = this.echoOpacityVectors();
        bindEchoCamera(constants["gCamera"], camera);
        root["gSource"] = source;
        root["gPosition"] = position;
        for (let slot = 0; slot < kMaxEchoes; slot++) {
            root[`gEcho${slot}`] = echoes[slot]?.textures[kHistoryChannel] ?? placeholderTexture;
        }
        root["gNearestDepth"] = world ? this.mNearestDepth! : this.placeholderBuffer();
        root["gNearestTexel"] = world ? this.mNearestTexel! : this.placeholderBuffer();
        root["gDestination"] = destination;
        this.mCompositePass.execute(context, destination.width, destination.height);
    }

    /** Stores the visible subject of this frame with its view depth (TimeEchoCapture.cs.slang). */
    private capture(
        context: RenderContext,
        source: Texture,
        position: Texture,
        subjectMask: Texture | null,
        echoTarget: Texture,
        camera: EchoCameraData,
    ): void {
        this.mCapturePass ??= ComputePass.create(this.device, { path: kCaptureShader });
        const root = this.mCapturePass.getRootVar();
        const constants = root["CB"];
        constants["gDimensions"] = [echoTarget.width, echoTarget.height];
        constants["gSubjectSource"] = subjectMask ? EchoSubject.Mask : EchoSubject.AllGeometry;
        bindEchoCamera(constants["gCamera"], camera);
        root["gSource"] = source;
        root["gPosition"] = position;
        root["gSubjectMask"] = subjectMask ?? this.placeholderTexture();
        root["gEcho"] = echoTarget;
        this.mCapturePass.execute(context, echoTarget.width, echoTarget.height);
    }

    /** Opacity of slot k is opacity * decay^k, packed four slots per vector as the shader reads them. */
    private echoOpacityVectors(): number[][] {
        const vectors: number[][] = [];
        for (let first = 0; first < kMaxEchoes; first += 4) {
            vectors.push([0, 1, 2, 3].map((offset) => this.mOpacity * this.mDecay ** (first + offset)));
        }
        return vectors;
    }

    /** Splat buffers sized for every configured slot; reallocated only when the element count changes. */
    private prepareSplatBuffers(context: RenderContext, elementCount: number): [Buffer, Buffer] {
        if (!this.mNearestDepth || !this.mNearestTexel || this.mNearestDepth.elementCount !== elementCount) {
            this.releaseSplatBuffers(context);
            const flags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            this.mNearestDepth = this.device.createStructuredBuffer(kSplatElementBytes, elementCount, flags);
            this.mNearestTexel = this.device.createStructuredBuffer(kSplatElementBytes, elementCount, flags);
        }
        return [this.mNearestDepth, this.mNearestTexel];
    }

    private releaseSplatBuffers(context: RenderContext): void {
        if (!this.mNearestDepth && !this.mNearestTexel) return;
        // Recorded commands may still reference the buffers; submit before destroying them.
        context.submit();
        this.mNearestDepth?.destroy();
        this.mNearestTexel?.destroy();
        this.mNearestDepth = null;
        this.mNearestTexel = null;
    }

    private placeholderTexture(): Texture {
        this.mPlaceholderTexture ??= this.device.createTexture2D(
            1,
            1,
            ResourceFormat.RGBA32Float,
            1,
            1,
            new Float32Array(4),
            ResourceBindFlags.ShaderResource,
        );
        return this.mPlaceholderTexture;
    }

    private placeholderBuffer(): Buffer {
        this.mPlaceholderBuffer ??= this.device.createStructuredBuffer(kSplatElementBytes, 1, ResourceBindFlags.ShaderResource);
        return this.mPlaceholderBuffer;
    }
}

/** The scene camera as EchoProjection.slang expects it. */
function echoCamera(scene: Scene): EchoCameraData {
    const camera = cameraData(scene);
    const tanHalfFovY = Math.tan(0.5 * camera.fovY);
    return Object.freeze({
        viewRows: Object.freeze(camera.viewRows.map((row) => Object.freeze([...row]))),
        tanHalfFov: Object.freeze([tanHalfFovY * scene.camera.getAspectRatio(), tanHalfFovY]) as readonly [number, number],
    });
}

/** Fills an EchoCamera shader struct. */
function bindEchoCamera(variable: ShaderVar, camera: EchoCameraData): void {
    variable["viewRow0"] = [...camera.viewRows[0]!];
    variable["viewRow1"] = [...camera.viewRows[1]!];
    variable["viewRow2"] = [...camera.viewRows[2]!];
    variable["tanHalfFov"] = [...camera.tanHalfFov];
}

/** Every connected input must match the output size: the kernels address all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly (Texture | null)[]): void {
    for (const input of inputs) {
        if (input && (input.width !== destination.width || input.height !== destination.height)) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

const kPropertyNames: readonly string[] = [
    "echoCount",
    "echoSpacing",
    "timing",
    "opacity",
    "decay",
    "tint",
    "tintStrength",
    "depthBias",
    "reprojection",
    "historyBudgetMiB",
];

/** A misspelt property would otherwise be ignored silently. */
function rejectUnknownProperties(properties: Properties): void {
    for (const [name] of properties.entries()) {
        if (!kPropertyNames.includes(name)) {
            throw new Error(`${kPassName}: unknown property '${name}' (known: ${kPropertyNames.join(", ")})`);
        }
    }
}

function readNumber(properties: Properties, name: string, current: number, minimum: number, maximum: number): number {
    const value = properties.get(name, current);
    if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`${kPassName}: '${name}' must be a number in [${minimum}, ${maximum}], got ${JSON.stringify(value)}`);
    }
    return value;
}

function readInteger(properties: Properties, name: string, current: number, minimum: number, maximum: number): number {
    const value = readNumber(properties, name, current, minimum, maximum);
    if (!Number.isInteger(value)) throw new Error(`${kPassName}: '${name}' must be an integer, got ${value}`);
    return value;
}

/** Enums are set by member name, so scripts stay readable. */
function readEnum<Value extends number>(
    properties: Properties,
    name: string,
    names: Record<string, string | number>,
    current: Value,
): Value {
    const value = properties.getOpt(name);
    if (value === undefined) return current;
    const resolved = typeof value === "string" && Object.hasOwn(names, value) ? names[value] : undefined;
    if (typeof resolved !== "number") {
        const members = Object.keys(names).filter((key) => Number.isNaN(Number(key)));
        throw new Error(`${kPassName}: '${name}' must be one of ${members.join(", ")}, got ${JSON.stringify(value)}`);
    }
    return resolved as Value;
}

function readColor(properties: Properties, name: string, current: Color): Color {
    const value = properties.get(name, current);
    const valid =
        Array.isArray(value) &&
        value.length === 3 &&
        value.every(
            (component) => typeof component === "number" && Number.isFinite(component) && component >= 0 && component <= kMaximumTint,
        );
    if (!valid) throw new Error(`${kPassName}: '${name}' must be three numbers in [0, ${kMaximumTint}], got ${JSON.stringify(value)}`);
    return [value[0], value[1], value[2]];
}

registerRenderPass(kPassName, (device, properties) => new DepthAwareTimeEcho(device, properties), {
    desc: "Depth-ordered delayed or stroboscopic echoes of a selected subject, screen- or world-anchored",
});
