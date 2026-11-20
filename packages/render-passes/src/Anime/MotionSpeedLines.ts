/**
 * Seeded radial and directional speed lines with explicit presentation frames.
 * Optional motion vectors steer directional streaks; no retained image history.
 */
import {
    ComputePass,
    Properties,
    type RenderData,
    RenderPass,
    RenderPassReflection,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";

const kShaderFile = "RenderPasses/Anime/MotionSpeedLines.cs.slang";
// Keep authoring values bounded while allowing fine comic-style rays at 1080p.
const kMaximumLineCount = 512;
const kUint32Maximum = 0xffffffff;
// One streak-length of travel takes eight presentation frames.
const kFramesPerStreakLength = 8;

/** Radial rays surround a focal point; directional streaks follow motion. */
export enum SpeedLineMode {
    Radial,
    Directional,
}

/** Stateless speed lines intended to be driven by the same frame as impact events. */
export class MotionSpeedLines extends RenderPass {
    private mMode = SpeedLineMode.Radial;
    private mFrameIndex = 0;
    private mEventFrame = 0;
    private mDurationFrames = 12;
    private mSeed = 0;
    private mLineCount = 80;
    private mWidthPixels = 1.5;
    private mInnerRadius = 0.2;
    private mIntensity = 0.8;
    private mDirectionRadians = 0;
    private mCenter: [number, number] = [0.5, 0.5];
    private mColor: [number, number, number] = [1, 1, 1];
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validate a whole update before publishing any new authoring values. */
    override setProperties(properties: Properties): void {
        const mode = SpeedLineMode[properties.get("mode", SpeedLineMode[this.mMode]!) as keyof typeof SpeedLineMode];
        if (typeof mode !== "number") throw new Error("MotionSpeedLines mode must be Radial or Directional");
        const frameIndex = readInteger(properties, "frameIndex", this.mFrameIndex, 0, kUint32Maximum);
        const eventFrame = readInteger(properties, "eventFrame", this.mEventFrame, 0, kUint32Maximum);
        const duration = readInteger(properties, "durationFrames", this.mDurationFrames, 1, kUint32Maximum);
        if (eventFrame + duration > kUint32Maximum) throw new Error("MotionSpeedLines event range exceeds uint32");
        const seed = readInteger(properties, "seed", this.mSeed, 0, kUint32Maximum);
        const lineCount = readInteger(properties, "lineCount", this.mLineCount, 4, kMaximumLineCount);
        const width = readNumber(properties, "widthPixels", this.mWidthPixels, 0.25, 16);
        const innerRadius = readNumber(properties, "innerRadius", this.mInnerRadius, 0, 1);
        const intensity = readNumber(properties, "intensity", this.mIntensity, 0, 1);
        const direction = readNumber(properties, "directionRadians", this.mDirectionRadians, -Math.PI * 2, Math.PI * 2);
        const center = properties.get("center", this.mCenter);
        const color = properties.get("color", this.mColor);
        if (
            !Array.isArray(center) ||
            center.length !== 2 ||
            !center.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) ||
            !Array.isArray(color) ||
            color.length !== 3 ||
            !color.every((value) => Number.isFinite(value) && value >= 0 && value <= 16)
        ) {
            throw new Error("MotionSpeedLines center must be a UV pair and color a finite nonnegative RGB triple <=16");
        }
        this.mMode = mode;
        this.mFrameIndex = frameIndex;
        this.mEventFrame = eventFrame;
        this.mDurationFrames = duration;
        this.mSeed = seed;
        this.mLineCount = lineCount;
        this.mWidthPixels = width;
        this.mInnerRadius = innerRadius;
        this.mIntensity = intensity;
        this.mDirectionRadians = direction;
        this.mCenter = [center[0]!, center[1]!];
        this.mColor = [color[0]!, color[1]!, color[2]!];
    }

    /** Snapshot values are copied so callers cannot mutate live parameters. */
    override getProperties(): Properties {
        return new Properties({
            mode: SpeedLineMode[this.mMode]!,
            frameIndex: this.mFrameIndex,
            eventFrame: this.mEventFrame,
            durationFrames: this.mDurationFrames,
            seed: this.mSeed,
            lineCount: this.mLineCount,
            widthPixels: this.mWidthPixels,
            innerRadius: this.mInnerRadius,
            intensity: this.mIntensity,
            directionRadians: this.mDirectionRadians,
            center: [...this.mCenter],
            color: [...this.mColor],
        });
    }

    /** Motion input uses the engine's UV displacement convention, XY channels. */
    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Scene color");
        addTexInput(reflection, "motion", "Optional UV motion vectors for directional steering", true);
        addColorOutput(reflection, "dst", "Color with event speed lines", ...compileData.defaultTexDims);
        return reflection;
    }

    /** Event lifetime and animation phase depend only on the supplied frame. */
    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        if (source.width !== destination.width || source.height !== destination.height) {
            throw new Error("MotionSpeedLines source dimensions must match the graph output");
        }
        const motion = renderData.getTexture("motion");
        if (motion && (motion.width !== destination.width || motion.height !== destination.height)) {
            throw new Error("MotionSpeedLines motion dimensions must match the graph output");
        }
        const age = this.mFrameIndex - this.mEventFrame;
        const envelope = age >= 0 && age < this.mDurationFrames ? (1 - age / this.mDurationFrames) ** 2 : 0;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        const constants = root["CB"];
        constants["gDimensions"] = [destination.width, destination.height];
        constants["gMode"] = this.mMode;
        constants["gSeed"] = this.mSeed;
        constants["gLineCount"] = this.mLineCount;
        constants["gWidthPixels"] = this.mWidthPixels;
        constants["gInnerRadius"] = this.mInnerRadius;
        constants["gIntensity"] = this.mIntensity * envelope;
        constants["gDirection"] = [Math.cos(this.mDirectionRadians), Math.sin(this.mDirectionRadians)];
        constants["gCenter"] = this.mCenter;
        constants["gColor"] = this.mColor;
        constants["gPhase"] = age / kFramesPerStreakLength;
        constants["gHasMotion"] = motion ? 1 : 0;
        root["gSource"] = source;
        root["gMotion"] = motion ?? dummyTexture(this.device, "in:speed-motion");
        root["gDestination"] = destination;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

/** Numeric controls reject invalid values instead of silently changing a recipe. */
function readNumber(properties: Properties, name: string, fallback: number, minimum: number, maximum: number): number {
    const value = properties.get(name, fallback);
    if (!Number.isFinite(value) || value < minimum || value > maximum)
        throw new Error(`MotionSpeedLines ${name} must be in [${minimum},${maximum}]`);
    return value;
}

/** GPU integer constants are checked before conversion to uint32. */
function readInteger(properties: Properties, name: string, fallback: number, minimum: number, maximum: number): number {
    const value = readNumber(properties, name, fallback, minimum, maximum);
    if (!Number.isInteger(value)) throw new Error(`MotionSpeedLines ${name} must be an integer`);
    return value;
}

registerRenderPass("MotionSpeedLines", (device, properties) => new MotionSpeedLines(device, properties), {
    desc: "Seeded event-timed radial rays and motion-steered directional streaks",
});
