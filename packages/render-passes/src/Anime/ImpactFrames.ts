/**
 * Presentation-frame impact accents: white flash, inversion or a geometry
 * silhouette. Explicit frame indices make cold and reordered captures identical.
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

const kShaderFile = "RenderPasses/Anime/ImpactFrames.cs.slang";

/** Graphic state during the event; alpha is always retained from the source. */
export enum ImpactFrameMode {
    WhiteFlash,
    BlackOnWhite,
    WhiteOnBlack,
    Invert,
}

/** Stateless impact frames with live, validated parameters. */
export class ImpactFrames extends RenderPass {
    private mFrameIndex = 0;
    private mEventFrame = 0;
    private mDurationFrames = 1;
    private mIntensity = 1;
    private mMode = ImpactFrameMode.WhiteFlash;
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Updates are validated atomically; omitted fields keep their current value. */
    override setProperties(properties: Properties): void {
        const frameIndex = properties.get("frameIndex", this.mFrameIndex);
        const eventFrame = properties.get("eventFrame", this.mEventFrame);
        const durationFrames = properties.get("durationFrames", this.mDurationFrames);
        const intensity = properties.get("intensity", this.mIntensity);
        const modeName = properties.get("mode", ImpactFrameMode[this.mMode]!);
        const mode = ImpactFrameMode[modeName as keyof typeof ImpactFrameMode];
        if (
            ![frameIndex, eventFrame, durationFrames].every((value) => Number.isInteger(value) && value >= 0 && value <= 0xffffffff) ||
            durationFrames < 1 ||
            eventFrame + durationFrames > 0xffffffff
        ) {
            throw new Error("ImpactFrames frame parameters must fit uint32; duration must be positive");
        }
        if (!Number.isFinite(intensity) || intensity < 0 || intensity > 1 || typeof mode !== "number") {
            throw new Error("ImpactFrames intensity must be in [0,1] and mode must name ImpactFrameMode");
        }
        this.mFrameIndex = frameIndex;
        this.mEventFrame = eventFrame;
        this.mDurationFrames = durationFrames;
        this.mIntensity = intensity;
        this.mMode = mode;
    }

    /** Serialises live capture values, including the explicit presentation frame. */
    override getProperties(): Properties {
        return new Properties({
            frameIndex: this.mFrameIndex,
            eventFrame: this.mEventFrame,
            durationFrames: this.mDurationFrames,
            intensity: this.mIntensity,
            mode: ImpactFrameMode[this.mMode]!,
        });
    }

    /** Silhouette modes consume visible geometry coverage from posW alpha. */
    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Scene color");
        addTexInput(reflection, "mask", "Optional foreground matte in red [0,1]; takes precedence over posW", true);
        addTexInput(reflection, "posW", "Optional GBuffer position; nonzero alpha marks foreground", true);
        addColorOutput(reflection, "dst", "Event-accented scene color", ...compileData.defaultTexDims);
        return reflection;
    }

    /** No frame counter or retained state is advanced by rendering. */
    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        if (source.width !== destination.width || source.height !== destination.height) {
            throw new Error("ImpactFrames source dimensions must match the graph output");
        }
        const position = renderData.getTexture("posW");
        const mask = renderData.getTexture("mask");
        for (const input of [position, mask]) {
            if (input && (input.width !== destination.width || input.height !== destination.height)) {
                throw new Error("ImpactFrames foreground inputs must match the graph output dimensions");
            }
        }
        const active = this.mFrameIndex >= this.mEventFrame && this.mFrameIndex - this.mEventFrame < this.mDurationFrames;
        if (
            active &&
            this.mIntensity > 0 &&
            (this.mMode === ImpactFrameMode.BlackOnWhite || this.mMode === ImpactFrameMode.WhiteOnBlack) &&
            !position &&
            !mask
        ) {
            throw new Error("ImpactFrames silhouette modes require a mask or posW coverage");
        }
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        root["CB"]["gDimensions"] = [destination.width, destination.height];
        root["CB"]["gMode"] = this.mMode;
        root["CB"]["gHasMask"] = mask ? 1 : 0;
        root["CB"]["gIntensity"] = active ? this.mIntensity : 0;
        root["gSource"] = source;
        root["gMask"] = mask ?? dummyTexture(this.device, "in:impact-mask");
        root["gPosition"] = position ?? dummyTexture(this.device, "in:impact-position");
        root["gDestination"] = destination;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

registerRenderPass("ImpactFrames", (device, properties) => new ImpactFrames(device, properties), {
    desc: "Explicit-frame white flash, silhouette and inversion impact accents",
});
