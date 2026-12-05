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

import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/Film/FilmLightLeak.cs.slang";
// Same cap as main (readRange 0..4096 before A221), so no value that was accepted is rejected now. Float32 retains millisecond-scale time resolution throughout this authoring range.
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
        const reader = new PropertyReader("FilmLightLeak", properties);
        const time = reader.number("time", this.mTime, 0, kMaximumTimeSeconds);
        const start = reader.number("startTime", this.mStartTime, 0, kMaximumTimeSeconds);
        const duration = reader.number("duration", this.mDuration, 0.01, kMaximumTimeSeconds);
        const intensity = reader.number("intensity", this.mIntensity, 0, 8);
        const radius = reader.number("radius", this.mRadius, 0.01, 2);
        const seed = reader.integer("seed", this.mSeed, 0, kUint32Maximum);
        const edge = reader.enumeration("edge", this.mEdge, LightLeakEdge);
        const color = reader.vector3("color", this.mColor, 0, 16);
        reader.rejectUnknown();
        this.mTime = time;
        this.mStartTime = start;
        this.mDuration = duration;
        this.mIntensity = intensity;
        this.mRadius = radius;
        this.mSeed = seed;
        this.mEdge = edge;
        this.mColor = color;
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

registerRenderPass("FilmLightLeak", (device, properties) => new FilmLightLeak(device, properties), {
    desc: "Seeded border light leak with explicit HDR intensity and time envelope",
});
