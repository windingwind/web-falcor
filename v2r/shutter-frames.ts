/**
 * Shutter sub-samples for the V2R driver (stack/3.1): one item frame rendered as several sub-samples of an open
 * shutter and box-accumulated, with the scene and the camera on separate clocks.
 * The timing is MultiClockShutter's (packages/falcor Utils/Timing/ShutterSampling.ts, docs/shutter-sampling.md); this
 * module only turns a driver request into a shutter and accumulates the readbacks, which the engine leaves to its
 * caller. Item clips give their source (scene) time and camera per frame, so both arrive as keys over presentation
 * time: the source keys become the timeline's source-time curve, the camera keys are interpolated per sub-sample.
 */
import {
    MultiClockShutter,
    ScalarCurve,
    ShotTimeline,
    ShutterClockKind,
    ShutterPosition,
    float16ToFloat32,
    type CameraShake,
    type RenderContext,
    type RenderGraph,
    type Scene,
    type ShutterFrame,
} from "@web-falcor/falcor";
import { poseScene, sampleFrame } from "./frame-controls.js";
import { applyItemCamera, applyShakenItemCamera, interpolateItemCamera, type ItemCameraKey } from "./item-camera.js";

/** Names of the two clocks every item shutter has. */
export type ItemShutterClockName = "scene" | "camera";

/** Which time a clock follows; the single-clock control puts both on presentation time. */
export enum ItemShutterClock {
    /** Presentation time: the clip's frame time, unaffected by speed ramps and holds. */
    Presentation = "presentation",
    /** Source time: the scene time given per frame, including speed ramps and hit-stop holds. */
    Source = "source",
}

/** Driver names of ShutterPosition. */
export enum ItemShutterPosition {
    Start = "start",
    Center = "center",
    End = "end",
}

const kShutterPositions: Readonly<Record<ItemShutterPosition, ShutterPosition>> = {
    [ItemShutterPosition.Start]: ShutterPosition.Start,
    [ItemShutterPosition.Center]: ShutterPosition.Center,
    [ItemShutterPosition.End]: ShutterPosition.End,
};

const kClockKinds: Readonly<Record<ItemShutterClock, ShutterClockKind.Presentation | ShutterClockKind.Source>> = {
    [ItemShutterClock.Presentation]: ShutterClockKind.Presentation,
    [ItemShutterClock.Source]: ShutterClockKind.Source,
};

/** Source (scene) time at one presentation time. */
export interface SourceTimeKey {
    readonly presentation: number;
    readonly source: number;
}

/** The `shutter` field of a stepSeq frame. */
export interface ItemShutterRequest {
    /** Presentation frames per second of the clip; the step's frameIndex addresses these frames. */
    readonly frameRate: number;
    /** Open part of the frame in degrees, [0, 360]; 0 renders one instantaneous sample. */
    readonly shutterAngleDegrees: number;
    /** Renders per frame, [1, 256]. */
    readonly subSampleCount: number;
    /** Where the open interval sits around the frame time; default center. */
    readonly position?: ItemShutterPosition;
    /** Piecewise-linear source time over presentation time; must cover every open shutter interval. */
    readonly sourceTimes: readonly SourceTimeKey[];
    /** Item cameras over presentation time; must cover every open shutter interval. */
    readonly cameras: readonly ItemCameraKey[];
    /** Clock of scene animation and pass time; default source. */
    readonly sceneClock?: ItemShutterClock;
    /** Clock of the camera keys and the camera shake; default presentation. */
    readonly cameraClock?: ItemShutterClock;
}

/** A validated request: the shutter, the camera keys its sub-samples interpolate, and the source key times. */
export interface ItemShutter {
    readonly shutter: MultiClockShutter<ItemShutterClockName>;
    readonly cameras: readonly ItemCameraKey[];
    readonly sourceKeyTimes: readonly number[];
}

function parseEnumValue<T extends string>(value: unknown, values: Record<string, T>, name: string, fallback: T): T {
    if (value === undefined || value === null) return fallback;
    const allowed = Object.values(values) as string[];
    if (typeof value !== "string" || !allowed.includes(value)) {
        throw new Error(`shutter.${name} must be one of ${allowed.join(", ")}; got ${JSON.stringify(value)}.`);
    }
    return value as T;
}

/** Build the shutter of a request. MultiClockShutter and ShotTimeline validate angle, count and rate themselves. */
export function createItemShutter(request: ItemShutterRequest): ItemShutter {
    if (request.sourceTimes.length === 0) throw new Error("shutter.sourceTimes needs at least one key.");
    if (request.cameras.length === 0) throw new Error("shutter.cameras needs at least one key.");
    const position = parseEnumValue(request.position, ItemShutterPosition, "position", ItemShutterPosition.Center);
    const sceneClock = parseEnumValue(request.sceneClock, ItemShutterClock, "sceneClock", ItemShutterClock.Source);
    const cameraClock = parseEnumValue(request.cameraClock, ItemShutterClock, "cameraClock", ItemShutterClock.Presentation);
    const sourceTime = new ScalarCurve(request.sourceTimes.map((key) => ({ time: key.presentation, value: key.source })));
    const shutter = new MultiClockShutter<ItemShutterClockName>({
        timeline: new ShotTimeline({ frameRate: request.frameRate, sourceTime }),
        shutterAngleDegrees: request.shutterAngleDegrees,
        position: kShutterPositions[position],
        subSampleCount: request.subSampleCount,
        clocks: { scene: { kind: kClockKinds[sceneClock] }, camera: { kind: kClockKinds[cameraClock] } },
    });
    return { shutter, cameras: request.cameras, sourceKeyTimes: request.sourceTimes.map((key) => key.presentation) };
}

/** Throw unless keys at `keyTimes` cover [open, close]; a single key is a deliberately constant clock. */
function requireCoverage(keyTimes: readonly number[], open: number, close: number, name: string, frameIndex: number): void {
    if (keyTimes.length === 1) return;
    const first = keyTimes[0]!;
    const last = keyTimes[keyTimes.length - 1]!;
    if (open < first || close > last) {
        throw new Error(
            `shutter.${name} keys cover [${first}, ${last}] s but frame ${frameIndex} is open over [${open}, ${close}] s; ` +
                "add a key beyond each end of the clip.",
        );
    }
}

/**
 * Sample one frame and check that the keys cover its open shutter. ScalarCurve and the camera track clamp outside
 * their keys, which would silently freeze the motion a shutter is meant to integrate.
 */
export function sampleItemShutter(itemShutter: ItemShutter, frameIndex: number): ShutterFrame<ItemShutterClockName> {
    const frame = itemShutter.shutter.sample(frameIndex);
    const open = frame.shutterOpenTime;
    const close = frame.shutterCloseTime;
    requireCoverage(itemShutter.sourceKeyTimes, open, close, "sourceTimes", frameIndex);
    requireCoverage(
        itemShutter.cameras.map((key) => key.time),
        open,
        close,
        "cameras",
        frameIndex,
    );
    return frame;
}

/** Texture formats a shutter readback can accumulate, with their bytes per channel. */
enum AccumulatedFormat {
    Rgba32Float = "rgba32float",
    Rgba16Float = "rgba16float",
    Rgba8Unorm = "rgba8unorm",
}

// Every accumulated format has four channels.
const kChannels = 4;
// 8-bit unorm channels are integers scaled to [0, 1].
const kUnormScale = 255;

/** One readback as the driver reads it: rows may be padded (WebGPU copies rows in multiples of 256 bytes). */
export interface ReadbackImage {
    readonly width: number;
    readonly height: number;
    readonly format: string;
    readonly bytes: Uint8Array;
}

/** A tightly packed RGBA32F image. */
export interface AccumulatedImage {
    readonly width: number;
    readonly height: number;
    readonly format: AccumulatedFormat.Rgba32Float;
    readonly data: Float32Array;
}

function readChannel(view: DataView, format: AccumulatedFormat, byteOffset: number): number {
    switch (format) {
        case AccumulatedFormat.Rgba32Float:
            return view.getFloat32(byteOffset, true);
        case AccumulatedFormat.Rgba16Float:
            return float16ToFloat32(view.getUint16(byteOffset, true));
        case AccumulatedFormat.Rgba8Unorm:
            return view.getUint8(byteOffset) / kUnormScale;
    }
}

const kBytesPerChannel: Readonly<Record<AccumulatedFormat, number>> = {
    [AccumulatedFormat.Rgba32Float]: 4,
    [AccumulatedFormat.Rgba16Float]: 2,
    [AccumulatedFormat.Rgba8Unorm]: 1,
};

/**
 * Weighted sum of the readbacks of every sub-sample, per output. Sums are kept in double precision and returned as
 * RGBA32F, so 8-bit and half-float outputs are not re-quantised per sub-sample. sRGB-encoded formats are rejected:
 * averaging encoded values is not averaging light.
 */
export class ReadbackAccumulator {
    private readonly mSums = new Map<string, { width: number; height: number; sum: Float64Array }>();

    /** Add `weight` times one sub-sample's readback of `name`. */
    add(name: string, image: ReadbackImage, weight: number): void {
        const formats = Object.values(AccumulatedFormat) as string[];
        if (!formats.includes(image.format)) {
            throw new Error(`Shutter readback '${name}' has format ${image.format}; only ${formats.join(", ")} can be accumulated.`);
        }
        const format = image.format as AccumulatedFormat;
        let entry = this.mSums.get(name);
        if (!entry) {
            entry = { width: image.width, height: image.height, sum: new Float64Array(image.width * image.height * kChannels) };
            this.mSums.set(name, entry);
        }
        if (entry.width !== image.width || entry.height !== image.height) {
            throw new Error(`Shutter readback '${name}' changed size between sub-samples.`);
        }
        const bytesPerRow = image.bytes.length / image.height;
        const bytesPerChannel = kBytesPerChannel[format];
        const view = new DataView(image.bytes.buffer, image.bytes.byteOffset, image.bytes.byteLength);
        for (let row = 0; row < image.height; row++) {
            for (let channel = 0; channel < image.width * kChannels; channel++) {
                const value = readChannel(view, format, row * bytesPerRow + channel * bytesPerChannel);
                entry.sum[row * image.width * kChannels + channel]! += weight * value;
            }
        }
    }

    /** The accumulated image of `name`. */
    result(name: string): AccumulatedImage {
        const entry = this.mSums.get(name);
        if (!entry) throw new Error(`Shutter readback '${name}' was never accumulated.`);
        return { width: entry.width, height: entry.height, format: AccumulatedFormat.Rgba32Float, data: Float32Array.from(entry.sum) };
    }
}

/** Everything one shutter frame renders with. */
export interface ShutterRenderOptions {
    readonly renderContext: RenderContext;
    readonly graph: RenderGraph;
    readonly scene: Scene;
    /** False when the graph runs without the scene (scene animation is then not posed). */
    readonly withScene: boolean;
    readonly request: ItemShutterRequest;
    readonly frameIndex: number;
    readonly aspect: number;
    /** The frame starts a shot: the first sub-sample is posed twice, so it has no motion from earlier renders. */
    readonly cut: boolean;
    /** Graph outputs to read back and accumulate. */
    readonly readbacks: readonly string[];
    /** Optional camera shake, evaluated at each sub-sample's camera clock. */
    readonly shake?: CameraShake;
}

/** The accumulated readbacks of one shutter frame and how it was sampled. */
export interface ShutterRenderResult {
    readonly images: Map<string, AccumulatedImage>;
    /** Wall time of the sub-sample executions, without readbacks. */
    readonly frameMs: number;
    /** True when any sub-sample posed animated geometry. */
    readonly posed: boolean;
    readonly shutter: { readonly subSamples: number; readonly open: number; readonly close: number };
}

/**
 * Render one frame as shutter sub-samples. Each sub-sample sets the interpolated (and optionally shaken) item camera
 * at its camera clock, poses the scene and sets pass time at its scene clock, executes the graph once and adds its
 * readbacks with the sub-sample weight. Posing in sub-sample order makes each sub-sample's previous pose the one before
 * it, as MultiClockShutter reports. Temporal passes see every sub-sample as one more execution of the same frameIndex.
 */
export async function renderShutterSubSamples(options: ShutterRenderOptions): Promise<ShutterRenderResult> {
    const { renderContext, graph, scene, request, frameIndex, aspect, shake } = options;
    const itemShutter = createItemShutter(request);
    const frame = sampleItemShutter(itemShutter, frameIndex);
    const accumulator = new ReadbackAccumulator();
    let frameMs = 0;
    let posed = false;
    for (const subSample of frame.subSamples) {
        const cameraTime = subSample.clocks.camera.time;
        const sceneTime = subSample.clocks.scene.time;
        const itemCamera = interpolateItemCamera(itemShutter.cameras, cameraTime);
        if (shake) applyShakenItemCamera(scene.camera, itemCamera, aspect, shake, cameraTime);
        else applyItemCamera(scene.camera, itemCamera, aspect);
        if (options.withScene) {
            const settle = options.cut && subSample.index === 0;
            posed = poseScene(scene, sceneTime, settle) || posed;
        }
        sampleFrame(graph, sceneTime, frameIndex);
        const executeStart = performance.now();
        graph.execute(renderContext);
        await renderContext.submitAndWait();
        frameMs += performance.now() - executeStart;
        for (const name of options.readbacks) {
            const texture = graph.getOutput(name);
            if (!texture) continue;
            const bytes = await renderContext.readTextureSubresource(texture);
            accumulator.add(name, { width: texture.width, height: texture.height, format: texture.gpuFormat, bytes }, subSample.weight);
        }
    }
    const images = new Map<string, AccumulatedImage>();
    for (const name of options.readbacks) if (graph.getOutput(name)) images.set(name, accumulator.result(name));
    const shutter = { subSamples: frame.subSamples.length, open: frame.shutterOpenTime, close: frame.shutterCloseTime };
    return { images, frameMs, posed, shutter };
}
