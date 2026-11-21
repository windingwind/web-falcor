/**
 * EventCamera: a dynamic vision sensor (DVS, "event camera") model on rendered frames. Each pixel compares its log
 * intensity with the level of its last event and emits ON or OFF events when the change crosses its contrast
 * threshold; thresholds carry a fixed, seeded per-pixel mismatch, and a refractory period silences a pixel for a while
 * after each event. EventCameraModel.ts documents the formulas and holds stepEventPixel, the CPU reference of the kernel.
 *
 * This is a sensor model producing data, not a glitch effect: it has no block corruption or glitch controls (the
 * reserved T06 EventGlitchBlocks is a different family).
 *
 * Inputs : src (linear colour; its Rec. 709 luminance is what the sensor sees)
 * Outputs: events        (RG32Float: R = ON events, G = OFF events of this frame, non-negative integers)
 *          polarity      (R32Float: +1 / -1 polarity of each pixel's most recent event, 0 = none since the last reset)
 *          lastEventTime (R32Float: frame time in seconds of that event, kNoEventTime = -1 = none)
 *          visual        (RGBA8Unorm: ON blue / OFF red on a black or grey background; a view, not data)
 * History: L_ref, polarity and event time per pixel live in a HistoryTextureRing driven by a HistoryTracker. The first
 *          frame after any reset (fresh pass, resetHistory(), resetGraphHistory(), scene or camera change or cut,
 *          resize, logEpsilon change, `time` going backwards) initialises L_ref and emits no events.
 * Time   : only the explicit `time` property (or setTime()); the pass never reads the wall clock. A seed, a frame
 *          sequence and its times always give the same events.
 * One dispatch per frame; 12 bytes of history per pixel per slot (three R32Float attachments, two slots).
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
    type Texture,
} from "@web-falcor/falcor";
import { addTexInput } from "../Stylize/StyleCommon.js";
import { HistoryTracker } from "../Utils/History.js";
import { HistoryTextureRing } from "../Utils/HistoryTextureRing.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { eventCameraProperties, kDefaultEventCamera, readEventCameraSettings, type EventCameraSettings } from "./EventCameraModel.js";

const kPassName = "EventCamera";
const kShaderFile = "RenderPasses/Sensors/EventCamera.cs.slang";

/** Output channel names and formats; every output is one of the item renderer's readable formats. */
const kEventsOutput = "events";
const kPolarityOutput = "polarity";
const kLastEventTimeOutput = "lastEventTime";
const kVisualOutput = "visual";
const kEventsFormat = ResourceFormat.RG32Float;
const kPolarityFormat = ResourceFormat.R32Float;
const kLastEventTimeFormat = ResourceFormat.R32Float;
// Storage-capable 8-bit format; the sRGB variant cannot be written from a compute shader in WebGPU.
const kVisualFormat = ResourceFormat.RGBA8Unorm;

// Only the previous frame's state is read.
const kHistoryCapacity = 1;
const kReferenceChannel = "reference";
const kPolarityChannel = "polarity";
const kEventTimeChannel = "eventTime";
const kStateChannelCount = 3;
// Full float precision: L_ref advances by threshold multiples every frame, half-float rounding would accumulate.
const kStateFormat = ResourceFormat.R32Float;
// The budget covers frames up to 4096 x 4096 (DCI 4K and UHD); larger frames throw on their first execute.
const kMaximumHistoryDimension = 4096;
const kHistoryBudgetBytes =
    kMaximumHistoryDimension *
    kMaximumHistoryDimension *
    kStateChannelCount *
    getFormatBytesPerBlock(kStateFormat) *
    (kHistoryCapacity + 1);

/** Dynamic-vision-sensor events from rendered frames; see the file comment. */
export class EventCamera extends RenderPass {
    private mSettings: EventCameraSettings = kDefaultEventCamera;
    private mPass: ComputePass | null = null;
    /** Bound as the previous state on the first frame after a reset (WebGPU needs every binding filled). */
    private mPlaceholder: Texture | null = null;
    private readonly mTracker = new HistoryTracker();
    private readonly mRing: HistoryTextureRing;
    /** Time of the last committed frame; null when there is none since the last reset. */
    private mLastFrameTime: number | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mRing = new HistoryTextureRing(device, {
            capacity: kHistoryCapacity,
            maxBytes: kHistoryBudgetBytes,
            channels: { [kReferenceChannel]: kStateFormat, [kPolarityChannel]: kStateFormat, [kEventTimeChannel]: kStateFormat },
            name: `${kPassName}::state`,
        });
        this.setProperties(properties);
    }

    /**
     * Validates the whole update before applying any of it; an invalid value throws and keeps the previous state.
     * Threshold, mismatch and refractory changes apply from the next frame without a reset; a logEpsilon change resets
     * the history, because L_ref would otherwise be compared in a different log domain.
     */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readEventCameraSettings(reader, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(eventCameraProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): EventCameraSettings {
        return this.mSettings;
    }

    /** Sets the frame time in seconds for the next execute; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The next frame initialises the sensor (L_ref = current level) and emits no events. */
    resetHistory(): void {
        this.mTracker.reset();
    }

    /** Packed bytes of the owned state textures (previous state plus the current write slot). */
    get historyBytes(): number {
        return this.mRing.allocatedBytes;
    }

    /** Releases the state textures; the pass stays usable and initialises the sensor again on its next execute. */
    dispose(context: RenderContext): void {
        this.mRing.dispose(context);
        this.mTracker.reset();
        this.mLastFrameTime = null;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "src", "Linear colour seen by the sensor");
        addStorageOutput(reflection, kEventsOutput, "ON (R) and OFF (G) event counts of this frame", kEventsFormat, width, height);
        addStorageOutput(
            reflection,
            kPolarityOutput,
            "Polarity of each pixel's last event (+1, -1, 0 = none)",
            kPolarityFormat,
            width,
            height,
        );
        addStorageOutput(
            reflection,
            kLastEventTimeOutput,
            "Time of each pixel's last event in seconds (-1 = none)",
            kLastEventTimeFormat,
            width,
            height,
        );
        addStorageOutput(reflection, kVisualOutput, "Event visualisation (ON blue, OFF red)", kVisualFormat, width, height);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const events = renderData.getTexture(kEventsOutput);
        const polarity = renderData.getTexture(kPolarityOutput);
        const lastEventTime = renderData.getTexture(kLastEventTimeOutput);
        const visual = renderData.getTexture(kVisualOutput);
        if (!source || !events || !polarity || !lastEventTime || !visual) return;
        if (source.width !== events.width || source.height !== events.height) {
            throw new Error(`${kPassName}: src is ${source.width}x${source.height} but the outputs are ${events.width}x${events.height}`);
        }

        const settings = this.mSettings;
        const width = events.width;
        const height = events.height;
        // A frame earlier than the last one is a seek: the stored levels belong to a later moment of the shot.
        if (this.mLastFrameTime !== null && settings.time < this.mLastFrameTime) this.mTracker.reset("time-seek");
        const frame = this.mTracker.begin(this.scene, `${width}x${height}:${settings.logEpsilon}`);
        const targets = this.mRing.beginFrame(context, width, height, frame);
        try {
            const previous = targets.history[0]?.textures;
            this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
            this.mPlaceholder ??= this.device.createTexture2D(
                1,
                1,
                kStateFormat,
                1,
                1,
                new Float32Array(1),
                ResourceBindFlags.ShaderResource,
            );
            const root = this.mPass.getRootVar();
            const constants = root["CB"];
            constants["gFrameDim"] = [width, height];
            constants["gHistoryValid"] = previous ? 1 : 0;
            constants["gTime"] = settings.time;
            constants["gContrastOn"] = settings.contrastOn;
            constants["gContrastOff"] = settings.contrastOff;
            constants["gThresholdMismatch"] = settings.thresholdMismatch;
            constants["gRefractoryPeriod"] = settings.refractoryPeriod;
            constants["gLogEpsilon"] = settings.logEpsilon;
            constants["gSeed"] = settings.seed;
            constants["gVisualBackground"] = settings.visualBackground;
            root["gSource"] = source;
            root["gPreviousReference"] = previous?.[kReferenceChannel] ?? this.mPlaceholder;
            root["gPreviousPolarity"] = previous?.[kPolarityChannel] ?? this.mPlaceholder;
            root["gPreviousEventTime"] = previous?.[kEventTimeChannel] ?? this.mPlaceholder;
            root["gReferenceTarget"] = targets.textures[kReferenceChannel]!;
            root["gPolarityTarget"] = targets.textures[kPolarityChannel]!;
            root["gEventTimeTarget"] = targets.textures[kEventTimeChannel]!;
            root["gEvents"] = events;
            root["gPolarity"] = polarity;
            root["gLastEventTime"] = lastEventTime;
            root["gVisual"] = visual;
            this.mPass.execute(context, width, height);
        } catch (error) {
            // The tracker already counted this frame; resetting keeps the next frame consecutive for the ring.
            this.mRing.cancel();
            this.mTracker.reset();
            this.mLastFrameTime = null;
            throw error;
        }
        this.mRing.commit(undefined);
        this.mLastFrameTime = settings.time;
    }
}

/** A full-resolution output of `format`, written by the kernel as a storage texture and readable afterwards. */
function addStorageOutput(
    reflection: RenderPassReflection,
    name: string,
    description: string,
    format: ResourceFormat,
    width: number,
    height: number,
): void {
    reflection
        .addOutput(name, description)
        .texture2D(width, height)
        .format(format)
        .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
}

registerRenderPass(kPassName, (device, properties) => new EventCamera(device, properties), {
    desc: "Dynamic vision sensor: per-pixel log-intensity ON/OFF events with seeded threshold mismatch and refractory period",
});
