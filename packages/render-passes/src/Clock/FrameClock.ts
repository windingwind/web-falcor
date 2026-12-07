/**
 * Explicit graph clock input node (`FrameClock`, A418 / D146).
 *
 * Publishes per-execution `FrameClockState` into `renderData.executionDictionary` keyed by its `clock`
 * output texture, so downstream time/frame/camera/deformation nodes read time and `frameIndex` through
 * explicit graph edges instead of having the driver overwrite node properties.
 */
import {
    Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat,
    registerRenderPass, writeFrameClockState,
    type Device, type FrameClockState, type PropertyValue, type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "FrameClock";
const kMaxTime = 1e7;
const kMaxFrameIndex = 0xffffffff;
const kMaxFrameRate = 1000;

interface FrameClockParams {
    presentationTime?: number;
    sourceTime?: number;
    previousSourceTime?: number;
    previousPresentationTime?: number;
    frameIndex: number;
    frameRate: number;
    resetMotion: boolean;
}

const kDefaults: FrameClockParams = {
    frameIndex: 0,
    frameRate: 24,
    resetMotion: false,
};

function readOptionalNumber(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: number | undefined,
    min: number,
    max: number,
): number | undefined {
    if (!props.has(key)) return current;
    return reader.number(key, current ?? 0, min, max);
}

export class FrameClock extends RenderPass {
    private mParams: FrameClockParams = { ...kDefaults };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const frameRate = reader.number("frameRate", cur.frameRate, 1e-4, kMaxFrameRate);
        const frameIndex = reader.integer("frameIndex", cur.frameIndex, 0, kMaxFrameIndex);
        const resetMotion = reader.boolean("resetMotion", cur.resetMotion);
        const presentationTime = readOptionalNumber(reader, properties, "presentationTime", cur.presentationTime, -kMaxTime, kMaxTime);
        const sourceTime = readOptionalNumber(reader, properties, "sourceTime", cur.sourceTime, -kMaxTime, kMaxTime);
        const previousSourceTime = readOptionalNumber(reader, properties, "previousSourceTime", cur.previousSourceTime, -kMaxTime, kMaxTime);
        const previousPresentationTime = readOptionalNumber(
            reader,
            properties,
            "previousPresentationTime",
            cur.previousPresentationTime,
            -kMaxTime,
            kMaxTime,
        );
        reader.rejectUnknown();
        this.mParams = {
            ...(presentationTime !== undefined && { presentationTime }),
            ...(sourceTime !== undefined && { sourceTime }),
            ...(previousSourceTime !== undefined && { previousSourceTime }),
            ...(previousPresentationTime !== undefined && { previousPresentationTime }),
            frameIndex,
            frameRate,
            resetMotion,
        };
    }

    override getProperties(): Properties {
        const out: Record<string, PropertyValue> = {
            frameIndex: this.mParams.frameIndex,
            frameRate: this.mParams.frameRate,
            resetMotion: this.mParams.resetMotion,
        };
        if (this.mParams.presentationTime !== undefined) out["presentationTime"] = this.mParams.presentationTime;
        if (this.mParams.sourceTime !== undefined) out["sourceTime"] = this.mParams.sourceTime;
        if (this.mParams.previousSourceTime !== undefined) out["previousSourceTime"] = this.mParams.previousSourceTime;
        if (this.mParams.previousPresentationTime !== undefined) out["previousPresentationTime"] = this.mParams.previousPresentationTime;
        return new Properties(out);
    }

    /** Evaluates the current clock state without mutating GPU state. */
    sampleState(): FrameClockState {
        const dt = 1 / this.mParams.frameRate;
        const presentationTime = this.mParams.presentationTime ?? this.mParams.frameIndex / this.mParams.frameRate;
        const sourceTime = this.mParams.sourceTime ?? presentationTime;
        const previousPresentationTime =
            this.mParams.previousPresentationTime ?? (this.mParams.resetMotion ? presentationTime : presentationTime - dt);
        const previousSourceTime =
            this.mParams.previousSourceTime ?? (this.mParams.resetMotion ? sourceTime : sourceTime - dt);
        return Object.freeze({
            presentationTime,
            sourceTime,
            previousSourceTime,
            previousPresentationTime,
            frameIndex: this.mParams.frameIndex,
            frameRate: this.mParams.frameRate,
            resetMotion: this.mParams.resetMotion,
            producerPass: this.name || kPassName,
        });
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addOutput("clock", "Per-execution frame clock state (presentationTime, sourceTime, frameIndex)")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .texture2D(1, 1);
        return r;
    }

    override execute(_ctx: RenderContext, renderData: RenderData): void {
        const outTex = renderData.getTexture("clock");
        if (!outTex) return;
        writeFrameClockState(renderData, outTex, this.sampleState());
    }
}

registerRenderPass(kPassName, {
    create: (d, p) => new FrameClock(d, p),
    desc: "Explicit graph clock input publishing presentationTime, sourceTime, and frameIndex to downstream nodes.",
});
