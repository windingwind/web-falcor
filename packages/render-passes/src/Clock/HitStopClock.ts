/**
 * Hit-stop clock remap node (`HitStopClock`, A418 / D146).
 *
 * Wraps `@web-falcor/falcor`'s `HitStopTimeline`: consumes an optional `FrameClock.clock` input
 * (or uses its own `frameIndex` / `frameRate` properties when unwired) and publishes a remapped
 * `clock` output whose `sourceTime` holds across hit-stop events while `presentationTime` and
 * `frameIndex` keep advancing.
 */
import {
    FieldFlags, HitStopTimeline, Properties, RenderData, RenderPass, RenderPassReflection,
    ResourceBindFlags, ResourceFormat, readFrameClockState, registerRenderPass, writeFrameClockState,
    type Device, type FrameClockState, type HitStopEvent, type PropertyValue, type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "HitStopClock";
const kMaxFrameIndex = 0xffffffff;
const kMaxFrameRate = 1000;
const kMaxFrameCount = 1_000_000;

interface HitStopClockParams {
    enabled: boolean;
    frameRate: number;
    frameCount: number;
    frameIndex: number;
    seed: number;
    events: HitStopEvent[];
    cutFrames: number[];
}

const kDefaults: HitStopClockParams = {
    enabled: true,
    frameRate: 24,
    frameCount: 240,
    frameIndex: 0,
    seed: 0,
    events: [],
    cutFrames: [],
};

function parseEvents(value: unknown): HitStopEvent[] {
    if (!Array.isArray(value)) throw new Error("expected an array of { frame, holdFrames } objects");
    return value.map((item, idx) => {
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`event[${idx}] must be an object`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (k !== "frame" && k !== "holdFrames") throw new Error(`event[${idx}] has unknown key '${k}'`);
        }
        const frame = obj["frame"];
        const holdFrames = obj["holdFrames"];
        if (typeof frame !== "number" || !Number.isSafeInteger(frame) || frame < 0) {
            throw new Error(`event[${idx}].frame must be a non-negative integer`);
        }
        if (typeof holdFrames !== "number" || !Number.isSafeInteger(holdFrames) || holdFrames <= 0) {
            throw new Error(`event[${idx}].holdFrames must be a positive integer`);
        }
        return Object.freeze({ frame, holdFrames });
    });
}

function parseCutFrames(value: unknown): number[] {
    if (!Array.isArray(value)) throw new Error("expected an array of non-negative integer frame indices");
    return value.map((v, idx) => {
        if (typeof v !== "number" || !Number.isSafeInteger(v) || v < 0) {
            throw new Error(`cutFrames[${idx}] must be a non-negative integer`);
        }
        return v;
    });
}

export class HitStopClock extends RenderPass {
    private mParams: HitStopClockParams = { ...kDefaults, events: [], cutFrames: [] };
    private mTimeline!: HitStopTimeline;
    private mTimelineRate = 0;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const frameRate = reader.number("frameRate", cur.frameRate, 1e-4, kMaxFrameRate);
        const frameCount = reader.integer("frameCount", cur.frameCount, 1, kMaxFrameCount);
        const frameIndex = reader.integer("frameIndex", cur.frameIndex, 0, kMaxFrameIndex);
        const seed = reader.integer("seed", cur.seed, 0, kMaxFrameIndex);
        const events = reader.structured("events", cur.events, parseEvents);
        const cutFrames = reader.structured("cutFrames", cur.cutFrames, parseCutFrames);
        reader.rejectUnknown();

        // Validate atomically by building HitStopTimeline before mutating this.mParams.
        const timeline = new HitStopTimeline({
            frameRate,
            frameCount,
            events,
            seed,
            ...(cutFrames.length > 0 ? { cutFrames } : {}),
        });
        this.mParams = { enabled, frameRate, frameCount, frameIndex, seed, events, cutFrames };
        this.mTimeline = timeline;
        this.mTimelineRate = frameRate;
    }

    override getProperties(): Properties {
        return new Properties({
            enabled: this.mParams.enabled,
            frameRate: this.mParams.frameRate,
            frameCount: this.mParams.frameCount,
            frameIndex: this.mParams.frameIndex,
            seed: this.mParams.seed,
            events: this.mParams.events.map((e) => ({ frame: e.frame, holdFrames: e.holdFrames })) as unknown as PropertyValue,
            cutFrames: [...this.mParams.cutFrames],
        });
    }

    private timelineForRate(frameRate: number): HitStopTimeline {
        if (frameRate === this.mTimelineRate) return this.mTimeline;
        return new HitStopTimeline({
            frameRate,
            frameCount: this.mParams.frameCount,
            events: this.mParams.events,
            seed: this.mParams.seed,
            ...(this.mParams.cutFrames.length > 0 ? { cutFrames: this.mParams.cutFrames } : {}),
        });
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inClock", "Optional upstream FrameClock.clock input")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("clock", "Hit-stop remapped per-execution FrameClockState")
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .texture2D(1, 1);
        return r;
    }

    override execute(_ctx: RenderContext, renderData: RenderData): void {
        const outTex = renderData.getTexture("clock");
        if (!outTex) return;
        const upstream = readFrameClockState(renderData, "inClock", kPassName);
        if (!this.mParams.enabled && upstream) {
            writeFrameClockState(renderData, outTex, { ...upstream, producerPass: this.name || kPassName });
            return;
        }
        const frameRate = upstream ? upstream.frameRate : this.mParams.frameRate;
        const frameIndex = upstream ? upstream.frameIndex : this.mParams.frameIndex;
        const timeline = this.timelineForRate(frameRate);
        const shot = timeline.sample(frameIndex);
        const resetMotion = (upstream?.resetMotion ?? false) || shot.isCut;
        const prevShot = resetMotion || frameIndex === 0 ? shot : timeline.sample(frameIndex - 1);
        const state: FrameClockState = {
            presentationTime: upstream ? upstream.presentationTime : shot.presentationTime,
            sourceTime: shot.sourceTime,
            previousSourceTime: resetMotion ? shot.sourceTime : prevShot.sourceTime,
            previousPresentationTime: upstream
                ? upstream.previousPresentationTime
                : (resetMotion ? shot.presentationTime : prevShot.presentationTime),
            frameIndex,
            frameRate,
            resetMotion,
            producerPass: this.name || kPassName,
        };
        writeFrameClockState(renderData, outTex, state);
    }
}

registerRenderPass(kPassName, (d, p) => new HitStopClock(d, p), {
    desc: "Hit-stop / time-remap clock node built on HitStopTimeline (holds sourceTime while presentationTime advances).",
});
