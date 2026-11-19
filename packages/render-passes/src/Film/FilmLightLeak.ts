/**
 * Seeded edge light leaks in linear HDR, with an explicit time envelope.
 * Spatial light is added without moving or resampling the source image.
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
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";

const kShaderFile = "RenderPasses/Film/FilmLightLeak.cs.slang";
// Float32 retains millisecond-scale time resolution throughout this authoring range.
const kMaximumTimeSeconds = 4096;
const kUint32Maximum = 0xffffffff;

/** Border through which light enters the virtual film gate. */
export enum LightLeakEdge {
    Left,
    Right,
    Top,
    Bottom,
}

/** Original procedural edge illumination with no retained random/time state. */
export class FilmLightLeak extends RenderPass {
    private mTime = 0;
    private mStartTime = 0;
    private mDuration = 2;
    private mIntensity = 1;
    private mRadius = 0.35;
    private mSeed = 0;
    private mEdge = LightLeakEdge.Left;
    private mColor: [number, number, number] = [1, 0.18, 0.025];
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Updates are atomic and can be applied to a reused graph at arbitrary times. */
    override setProperties(properties: Properties): void {
        const time = readRange(properties, "time", this.mTime, 0, kMaximumTimeSeconds);
        const start = readRange(properties, "startTime", this.mStartTime, 0, kMaximumTimeSeconds);
        const duration = readRange(properties, "duration", this.mDuration, 0.01, kMaximumTimeSeconds);
        const intensity = readRange(properties, "intensity", this.mIntensity, 0, 8);
        const radius = readRange(properties, "radius", this.mRadius, 0.01, 2);
        const seed = readRange(properties, "seed", this.mSeed, 0, kUint32Maximum);
        const edge = LightLeakEdge[properties.get("edge", LightLeakEdge[this.mEdge]!) as keyof typeof LightLeakEdge];
        const color = properties.get("color", this.mColor);
        if (
            !Number.isInteger(seed) ||
            typeof edge !== "number" ||
            !Array.isArray(color) ||
            color.length !== 3 ||
            !color.every((value) => Number.isFinite(value) && value >= 0 && value <= 16)
        ) {
            throw new Error("FilmLightLeak needs a uint32 seed, named edge and nonnegative RGB triple <=16");
        }
        this.mTime = time;
        this.mStartTime = start;
        this.mDuration = duration;
        this.mIntensity = intensity;
        this.mRadius = radius;
        this.mSeed = seed;
        this.mEdge = edge;
        this.mColor = [color[0]!, color[1]!, color[2]!];
    }

    /** Returns owned parameter values suitable for deterministic capture. */
    override getProperties(): Properties {
        return new Properties({
            time: this.mTime,
            startTime: this.mStartTime,
            duration: this.mDuration,
            intensity: this.mIntensity,
            radius: this.mRadius,
            seed: this.mSeed,
            edge: LightLeakEdge[this.mEdge]!,
            color: [...this.mColor],
        });
    }

    /** The result keeps source alpha and full-resolution HDR color. */
    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear HDR scene color");
        addColorOutput(reflection, "dst", "HDR scene with edge light leak", ...compileData.defaultTexDims);
        return reflection;
    }

    /** Envelope boundaries are exact source copies; there is no hidden phase. */
    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        if (source.width !== destination.width || source.height !== destination.height) {
            throw new Error("FilmLightLeak source dimensions must match the graph output");
        }
        const phase = (this.mTime - this.mStartTime) / this.mDuration;
        const envelope = phase > 0 && phase < 1 ? Math.sin(Math.PI * phase) ** 2 : 0;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        root["CB"]["gDimensions"] = [destination.width, destination.height];
        root["CB"]["gIntensity"] = this.mIntensity * envelope;
        root["CB"]["gRadius"] = this.mRadius;
        root["CB"]["gTime"] = this.mTime;
        root["CB"]["gSeed"] = this.mSeed;
        root["CB"]["gEdge"] = this.mEdge;
        root["CB"]["gColor"] = this.mColor;
        root["gSource"] = source;
        root["gDestination"] = destination;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

/** Range errors leave the existing live recipe unchanged. */
function readRange(properties: Properties, name: string, fallback: number, minimum: number, maximum: number): number {
    const value = properties.get(name, fallback);
    if (!Number.isFinite(value) || value < minimum || value > maximum)
        throw new Error(`FilmLightLeak ${name} must be in [${minimum},${maximum}]`);
    return value;
}

registerRenderPass("FilmLightLeak", (device, properties) => new FilmLightLeak(device, properties), {
    desc: "Seeded border light leak with explicit HDR intensity and time envelope",
});
