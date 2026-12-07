/**
 * Multi-clock shutter sampling node (`MultiClockShutter`, A418 / D146).
 *
 * Wraps `@web-falcor/falcor`'s `MultiClockShutter` as an explicit graph node. Consumes an optional
 * upstream `inClock` (e.g. `FrameClock.clock` or `HitStopClock.clock`) and emits a `clock` output
 * carrying the requested shutter sub-sample's presentation time, source time, previous times, and
 * box-filter weight — eliminating the hidden driver `stepSeq.shutter` side channel for v2 items.
 */
import {
    FieldFlags, MultiClockShutter, Properties, RenderData, RenderPass, RenderPassReflection,
    ResourceBindFlags, ResourceFormat, ScalarCurve, ShotTimeline, ShutterClockKind,
    ShutterDistribution, ShutterPosition, readFrameClockState, registerRenderPass, writeFrameClockState,
    type Device, type FrameClockState, type PropertyValue, type RenderContext, type ShutterFrame,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "MultiClockShutter";
const kMaxFrameIndex = 0xffffffff;
const kMaxFrameRate = 1000;
const kMaxSubSamples = 256;

export interface ShutterSourceTimeKey {
    readonly presentation: number;
    readonly source: number;
}

interface MultiClockShutterNodeParams {
    enabled: boolean;
    shutterAngleDegrees: number;
    subSampleCount: number;
    subSampleIndex: number;
    position: ShutterPosition;
    distribution: ShutterDistribution;
    jitterSeed: number;
    frameRate: number;
    frameIndex: number;
    sourceTimeKeys: ShutterSourceTimeKey[];
}

const kDefaults: MultiClockShutterNodeParams = {
    enabled: true,
    shutterAngleDegrees: 180,
    subSampleCount: 8,
    subSampleIndex: 0,
    position: ShutterPosition.Center,
    distribution: ShutterDistribution.Uniform,
    jitterSeed: 0,
    frameRate: 24,
    frameIndex: 0,
    sourceTimeKeys: [],
};

function parseSourceTimeKeys(value: unknown): ShutterSourceTimeKey[] {
    if (!Array.isArray(value)) throw new Error("expected an array of { presentation, source } keys");
    return value.map((item, idx) => {
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`sourceTimeKeys[${idx}] must be an object`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (k !== "presentation" && k !== "source") throw new Error(`sourceTimeKeys[${idx}] has unknown key '${k}'`);
        }
        const presentation = obj["presentation"];
        const source = obj["source"];
        if (typeof presentation !== "number" || !Number.isFinite(presentation)) {
            throw new Error(`sourceTimeKeys[${idx}].presentation must be finite`);
        }
        if (typeof source !== "number" || !Number.isFinite(source)) {
            throw new Error(`sourceTimeKeys[${idx}].source must be finite`);
        }
        return Object.freeze({ presentation, source });
    });
}

function buildShutter(params: MultiClockShutterNodeParams, frameRate: number): MultiClockShutter<"scene" | "camera"> {
    const sourceTime =
        params.sourceTimeKeys.length > 0
            ? new ScalarCurve(params.sourceTimeKeys.map((k) => ({ time: k.presentation, value: k.source })))
            : undefined;
    return new MultiClockShutter<"scene" | "camera">({
        timeline: new ShotTimeline({ frameRate, ...(sourceTime ? { sourceTime } : {}) }),
        shutterAngleDegrees: params.shutterAngleDegrees,
        position: params.position,
        subSampleCount: params.subSampleCount,
        distribution: params.distribution,
        ...(params.distribution === ShutterDistribution.Stratified ? { jitterSeed: params.jitterSeed } : {}),
        clocks: {
            scene: { kind: ShutterClockKind.Source },
            camera: { kind: ShutterClockKind.Presentation },
        },
    });
}

export class MultiClockShutterNode extends RenderPass {
    private mParams: MultiClockShutterNodeParams = { ...kDefaults, sourceTimeKeys: [] };
    private mShutter!: MultiClockShutter<"scene" | "camera">;
    private mShutterRate = 0;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const shutterAngleDegrees = reader.number("shutterAngleDegrees", cur.shutterAngleDegrees, 0, 360);
        const subSampleCount = reader.integer("subSampleCount", cur.subSampleCount, 1, kMaxSubSamples);
        const subSampleIndex = reader.integer("subSampleIndex", cur.subSampleIndex, 0, kMaxSubSamples - 1);
        const position = reader.enumeration("position", cur.position, ShutterPosition);
        const distribution = reader.enumeration("distribution", cur.distribution, ShutterDistribution);
        const jitterSeed = reader.integer("jitterSeed", cur.jitterSeed, 0, kMaxFrameIndex);
        const frameRate = reader.number("frameRate", cur.frameRate, 1e-4, kMaxFrameRate);
        const frameIndex = reader.integer("frameIndex", cur.frameIndex, 0, kMaxFrameIndex);
        const sourceTimeKeys = reader.structured("sourceTimeKeys", cur.sourceTimeKeys, parseSourceTimeKeys);
        reader.rejectUnknown();

        const next: MultiClockShutterNodeParams = {
            enabled,
            shutterAngleDegrees,
            subSampleCount,
            subSampleIndex,
            position,
            distribution,
            jitterSeed,
            frameRate,
            frameIndex,
            sourceTimeKeys,
        };
        const shutter = buildShutter(next, frameRate);
        if (subSampleIndex >= shutter.subSampleCount) {
            throw new Error(
                `${kPassName}: subSampleIndex (${subSampleIndex}) must be < effective subSampleCount (${shutter.subSampleCount})`,
            );
        }
        this.mParams = next;
        this.mShutter = shutter;
        this.mShutterRate = frameRate;
    }

    override getProperties(): Properties {
        return new Properties({
            enabled: this.mParams.enabled,
            shutterAngleDegrees: this.mParams.shutterAngleDegrees,
            subSampleCount: this.mParams.subSampleCount,
            subSampleIndex: this.mParams.subSampleIndex,
            position: ShutterPosition[this.mParams.position]!,
            distribution: ShutterDistribution[this.mParams.distribution]!,
            jitterSeed: this.mParams.jitterSeed,
            frameRate: this.mParams.frameRate,
            frameIndex: this.mParams.frameIndex,
            sourceTimeKeys: this.mParams.sourceTimeKeys.map((k) => ({ presentation: k.presentation, source: k.source })) as unknown as PropertyValue,
        });
    }

    /** Samples the full MultiClockShutter frame schedule for callers iterating sub-samples. */
    sampleFrame(frameIndex = this.mParams.frameIndex, frameRate = this.mParams.frameRate): ShutterFrame<"scene" | "camera"> {
        const shutter = frameRate === this.mShutterRate ? this.mShutter : buildShutter(this.mParams, frameRate);
        return shutter.sample(frameIndex);
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inClock", "Optional upstream FrameClock.clock or HitStopClock.clock input")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("clock", "Shutter sub-sample FrameClockState (with shutterOpenTime, shutterCloseTime, shutterWeight)")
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
        const frame = this.sampleFrame(frameIndex, frameRate);
        const sub = frame.subSamples[this.mParams.subSampleIndex]!;
        const hasSourceCurve = this.mParams.sourceTimeKeys.length > 0;
        const sourceCurve = hasSourceCurve
            ? new ScalarCurve(this.mParams.sourceTimeKeys.map((k) => ({ time: k.presentation, value: k.source })))
            : null;

        if (!upstream) {
            const resetMotion = frame.shot.isCut;
            const shutterOpenSourceTime = resetMotion
                ? sub.clocks.scene.time
                : sourceCurve
                    ? sourceCurve.sample(frame.shutterOpenTime)
                    : frame.shutterOpenTime;
            const shutterCloseSourceTime = resetMotion
                ? sub.clocks.scene.time
                : sourceCurve
                    ? sourceCurve.sample(frame.shutterCloseTime)
                    : frame.shutterCloseTime;
            const sampleShutterSourceTime = !resetMotion && sourceCurve
                ? (u: number) => sourceCurve.sample(frame.shutterOpenTime + u * (frame.shutterCloseTime - frame.shutterOpenTime))
                : undefined;
            const state: FrameClockState = {
                presentationTime: sub.clocks.camera.time,
                sourceTime: sub.clocks.scene.time,
                previousSourceTime: resetMotion ? sub.clocks.scene.time : sub.clocks.scene.previousTime,
                previousPresentationTime: resetMotion ? sub.clocks.camera.time : sub.clocks.camera.previousTime,
                frameIndex,
                frameRate,
                resetMotion,
                shutterAngleDegrees: this.mParams.shutterAngleDegrees,
                shutterOpenTime: frame.shutterOpenTime,
                shutterCloseTime: frame.shutterCloseTime,
                shutterOpenSourceTime,
                shutterCloseSourceTime,
                ...(sampleShutterSourceTime ? { sampleShutterSourceTime } : {}),
                shutterSubSampleIndex: sub.index,
                shutterSubSampleCount: frame.subSamples.length,
                shutterWeight: sub.weight,
                producerPass: this.name || kPassName,
            };
            writeFrameClockState(renderData, outTex, state);
            return;
        }

        // Wired upstream clock: anchor shutter bounds and sub-samples to upstream.presentationTime
        // (and upstream.previousPresentationTime) instead of raw frameIndex / frameRate.
        const resetMotion = upstream.resetMotion;
        const basePres = frame.shot.presentationTime;
        const presShift = upstream.presentationTime - basePres;
        const shutterOpenTime = frame.shutterOpenTime + presShift;
        const shutterCloseTime = frame.shutterCloseTime + presShift;
        const presentationTime = sub.clocks.camera.time + presShift;

        let previousPresentationTime: number;
        if (resetMotion) {
            previousPresentationTime = presentationTime;
        } else if (sub.index > 0) {
            previousPresentationTime = frame.subSamples[sub.index - 1]!.clocks.camera.time + presShift;
        } else if (this.mParams.shutterAngleDegrees === 0) {
            previousPresentationTime = upstream.previousPresentationTime;
        } else {
            const lastSubOffset = frame.subSamples[frame.subSamples.length - 1]!.clocks.camera.time - basePres;
            previousPresentationTime = upstream.previousPresentationTime + lastSubOffset;
        }

        // Source-time precedence:
        // 1. Non-empty `sourceTimeKeys` explicitly maps anchored presentationTime -> sourceTime.
        // 2. Empty `sourceTimeKeys` anchors directly to `upstream.sourceTime` / `upstream.previousSourceTime`,
        //    scaling sub-sample offsets by the upstream clock's local source/presentation rate (0 during HitStop holds).
        let sourceTime: number;
        let previousSourceTime: number;
        let shutterOpenSourceTime: number;
        let shutterCloseSourceTime: number;
        let sampleShutterSourceTime: ((u: number) => number) | undefined;
        if (sourceCurve) {
            sourceTime = sourceCurve.sample(presentationTime);
            previousSourceTime = resetMotion ? sourceTime : sourceCurve.sample(previousPresentationTime);
            shutterOpenSourceTime = resetMotion ? sourceTime : sourceCurve.sample(shutterOpenTime);
            shutterCloseSourceTime = resetMotion ? sourceTime : sourceCurve.sample(shutterCloseTime);
            if (!resetMotion) {
                sampleShutterSourceTime = (u: number) =>
                    sourceCurve.sample(shutterOpenTime + u * (shutterCloseTime - shutterOpenTime));
            }
        } else if (this.mParams.shutterAngleDegrees === 0) {
            sourceTime = upstream.sourceTime;
            previousSourceTime = resetMotion ? sourceTime : upstream.previousSourceTime;
            shutterOpenSourceTime = sourceTime;
            shutterCloseSourceTime = sourceTime;
        } else {
            const dPresFrame = upstream.presentationTime - upstream.previousPresentationTime;
            const dSrcFrame = upstream.sourceTime - upstream.previousSourceTime;
            const rate = Math.abs(dPresFrame) > 1e-12 ? dSrcFrame / dPresFrame : 1;
            sourceTime = upstream.sourceTime + (presentationTime - upstream.presentationTime) * rate;
            previousSourceTime = resetMotion
                ? sourceTime
                : sub.index > 0
                    ? upstream.sourceTime + (previousPresentationTime - upstream.presentationTime) * rate
                    : upstream.previousSourceTime + (previousPresentationTime - upstream.previousPresentationTime) * rate;
            shutterOpenSourceTime = resetMotion
                ? sourceTime
                : upstream.sourceTime + (shutterOpenTime - upstream.presentationTime) * rate;
            shutterCloseSourceTime = resetMotion
                ? sourceTime
                : upstream.sourceTime + (shutterCloseTime - upstream.presentationTime) * rate;
        }

        const state: FrameClockState = {
            presentationTime,
            sourceTime,
            previousSourceTime,
            previousPresentationTime,
            frameIndex,
            frameRate,
            resetMotion,
            shutterAngleDegrees: this.mParams.shutterAngleDegrees,
            shutterOpenTime,
            shutterCloseTime,
            shutterOpenSourceTime,
            shutterCloseSourceTime,
            ...(sampleShutterSourceTime ? { sampleShutterSourceTime } : {}),
            shutterSubSampleIndex: sub.index,
            shutterSubSampleCount: frame.subSamples.length,
            shutterWeight: sub.weight,
            producerPass: this.name || kPassName,
        };
        writeFrameClockState(renderData, outTex, state);
    }
}

registerRenderPass(kPassName, (d, p) => new MultiClockShutterNode(d, p), {
    desc: "Multi-clock shutter sampling node publishing per-sub-sample presentation/source clock times and box weights.",
});
