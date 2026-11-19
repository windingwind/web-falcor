/**
 * Fixtures and CPU references for the Temporal feedback pass tests (transform-video-feedback, recursive-kaleidoscope):
 * synthetic RGBA frames, a one-pass graph driven frame by frame, and TypeScript restatements of FrameSampling.slang and
 * FeedbackTransform.slang so that expected frames can be computed on the CPU.
 */

import { RenderGraph, ResourceBindFlags, ResourceFormat, type Device, type RenderPass, type Texture } from "@web-falcor/falcor";
import { FeedbackComposite, FeedbackEdge, type FeedbackColorSettings, type FeedbackTransformSettings } from "@web-falcor/render-passes";
import { rgbaTexture } from "./fx-helpers.js";
import { read } from "./stylize-helpers.js";

export type Vec2 = [number, number];
export type Rgb = [number, number, number];
export type Rgba = [number, number, number, number];

/** An RGBA32Float frame stored row by row, top row first. */
export interface Frame {
    readonly width: number;
    readonly height: number;
    readonly data: Float32Array;
}

/** A frame whose texel (x, y) is `colorAt(x, y)`. */
export function makeFrame(width: number, height: number, colorAt: (x: number, y: number) => Rgba): Frame {
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) data.set(colorAt(x, y), (y * width + x) * 4);
    }
    return { width, height, data };
}

/** Texel (x, y) of a frame. */
export function texelAt(frame: Frame, x: number, y: number): Rgba {
    const offset = (y * frame.width + x) * 4;
    const data = frame.data;
    return [data[offset]!, data[offset + 1]!, data[offset + 2]!, data[offset + 3]!];
}

/** Largest absolute difference over the first `channels` channels of every texel. */
export function maxAbsDifference(a: Frame, b: Frame, channels = 4): number {
    let largest = 0;
    for (let texel = 0; texel < a.width * a.height; texel++) {
        for (let channel = 0; channel < channels; channel++) {
            const offset = texel * 4 + channel;
            largest = Math.max(largest, Math.abs(a.data[offset]! - b.data[offset]!));
        }
    }
    return largest;
}

/** True when `action` throws. */
export function throwsError(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

/** True when the promise returned by `action` rejects (or `action` throws). */
export async function rejects(action: () => Promise<unknown>): Promise<boolean> {
    try {
        await action();
        return false;
    } catch {
        return true;
    }
}

/** Display bytes (Reinhard tone curve, gamma 2.2) of a linear HDR frame, for saveArtifact(..., bgra = false). */
export function displayBytes(frame: Frame): Uint8ClampedArray {
    const kDisplayGamma = 2.2;
    const bytes = new Uint8ClampedArray(frame.data.length);
    for (let index = 0; index < frame.data.length; index++) {
        const linear = Math.max(frame.data[index]!, 0);
        bytes[index] = 255 * Math.pow(linear / (1 + linear), 1 / kDisplayGamma);
    }
    return bytes;
}

/**
 * One pass in a graph with external `src` (and optional `mask`) inputs and a marked `dst` output, rendered one frame
 * at a time like a presentation loop. Inputs are rebound only when they change, so frames reuse the compiled graph.
 */
export class SinglePassHarness {
    readonly graph: RenderGraph;
    private readonly mTextures = new Map<Frame, Texture>();
    private readonly mBound = new Map<string, Texture>();

    constructor(
        private readonly mDevice: Device,
        readonly pass: RenderPass,
        private readonly mPassId: string,
        width: number,
        height: number,
    ) {
        this.graph = new RenderGraph(mDevice, `${mPassId}Test`);
        this.graph.onResize(width, height);
        this.graph.addPass(pass, mPassId);
        this.graph.markOutput(`${mPassId}.dst`);
    }

    /** Changes the graph size; the next render must supply frames of the new size. */
    resize(width: number, height: number): void {
        this.graph.onResize(width, height);
    }

    /** Executes one frame and reads `dst` back. A mask frame is uploaded as R32Float when `maskIsScalar`. */
    async render(source: Frame, mask?: Frame, maskIsScalar = false): Promise<Frame> {
        this.bind("src", this.texture(source, false));
        if (mask) this.bind("mask", this.texture(mask, maskIsScalar));
        this.graph.execute(this.mDevice.renderContext);
        const output = this.graph.getOutput(`${this.mPassId}.dst`)!;
        return { width: output.width, height: output.height, data: await read(this.mDevice, output) };
    }

    private bind(input: string, texture: Texture): void {
        if (this.mBound.get(input) === texture) return;
        this.graph.setInput(`${this.mPassId}.${input}`, texture);
        this.mBound.set(input, texture);
    }

    private texture(frame: Frame, scalar: boolean): Texture {
        let texture = this.mTextures.get(frame);
        if (!texture) {
            texture = scalar ? scalarTexture(this.mDevice, frame) : rgbaTexture(this.mDevice, frame.width, frame.height, frame.data);
            this.mTextures.set(frame, texture);
        }
        return texture;
    }
}

/** The red channel of a frame as an R32Float texture, the format of SubsetRaster's subsetMask. */
function scalarTexture(device: Device, frame: Frame): Texture {
    const red = new Float32Array(frame.width * frame.height);
    for (let texel = 0; texel < red.length; texel++) red[texel] = frame.data[texel * 4]!;
    return device.createTexture2D(frame.width, frame.height, ResourceFormat.R32Float, 1, 1, red, ResourceBindFlags.ShaderResource);
}

// ---- CPU restatement of FrameSampling.slang ----

/** Maps one texel coordinate into the frame by the edge rule; null for an outside tap under Black. */
export function resolveFrameCoordinate(coordinate: number, size: number, edge: FeedbackEdge): number | null {
    if (coordinate >= 0 && coordinate < size) return coordinate;
    const positiveModulo = (value: number, divisor: number) => ((value % divisor) + divisor) % divisor;
    switch (edge) {
        case FeedbackEdge.Clamp:
            return Math.min(Math.max(coordinate, 0), size - 1);
        case FeedbackEdge.Wrap:
            return positiveModulo(coordinate, size);
        case FeedbackEdge.Mirror: {
            const phase = positiveModulo(coordinate, 2 * size);
            return phase < size ? phase : 2 * size - 1 - phase;
        }
        default:
            return null;
    }
}

/** Bilinear sample at a continuous pixel position (texel centres at half-integers) under the edge rule. */
export function sampleFrameBilinear(frame: Frame, position: Vec2, edge: FeedbackEdge): Rgba {
    const texelX = position[0] - 0.5;
    const texelY = position[1] - 0.5;
    const left = Math.floor(texelX);
    const top = Math.floor(texelY);
    const weightX = texelX - left;
    const weightY = texelY - top;
    const tap = (x: number, y: number): Rgba => {
        const resolvedX = resolveFrameCoordinate(x, frame.width, edge);
        const resolvedY = resolveFrameCoordinate(y, frame.height, edge);
        return resolvedX === null || resolvedY === null ? [0, 0, 0, 0] : texelAt(frame, resolvedX, resolvedY);
    };
    const mix = (a: Rgba, b: Rgba, weight: number): Rgba =>
        [0, 1, 2, 3].map((channel) => a[channel]! * (1 - weight) + b[channel]! * weight) as Rgba;
    const upper = mix(tap(left, top), tap(left + 1, top), weightX);
    const lower = mix(tap(left, top + 1), tap(left + 1, top + 1), weightX);
    return mix(upper, lower, weightY);
}

// ---- CPU restatement of FeedbackTransform.slang ----

/** The shader's FeedbackTransform: pixel units, as bindFeedbackTransform uploads it. */
export interface PixelTransform {
    readonly pivot: Vec2;
    readonly translation: Vec2;
    readonly zoom: number;
    readonly rotation: number;
}

/** Converts UV-space settings to the pixel-space transform the shader sees. */
export function pixelTransform(settings: FeedbackTransformSettings, pivot: Vec2, width: number, height: number): PixelTransform {
    return {
        pivot: [pivot[0] * width, pivot[1] * height],
        translation: [settings.translation[0] * width, settings.translation[1] * height],
        zoom: settings.zoom,
        rotation: settings.rotation,
    };
}

/** Counter-clockwise turn on screen (pixel y points down). */
export function rotateCounterClockwiseOnScreen(offset: Vec2, angle: number): Vec2 {
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    return [cosine * offset[0] + sine * offset[1], -sine * offset[0] + cosine * offset[1]];
}

/** Where content at `position` moves to in one feedback step. */
export function forwardFeedbackPosition(transform: PixelTransform, position: Vec2): Vec2 {
    const turned = rotateCounterClockwiseOnScreen([position[0] - transform.pivot[0], position[1] - transform.pivot[1]], transform.rotation);
    return [
        transform.pivot[0] + transform.zoom * turned[0] + transform.translation[0],
        transform.pivot[1] + transform.zoom * turned[1] + transform.translation[1],
    ];
}

/** Where the previous output is fetched for the pixel at `position` (the inverse of forwardFeedbackPosition). */
export function feedbackSourcePosition(transform: PixelTransform, position: Vec2): Vec2 {
    const offset: Vec2 = [
        position[0] - transform.translation[0] - transform.pivot[0],
        position[1] - transform.translation[1] - transform.pivot[1],
    ];
    const turned = rotateCounterClockwiseOnScreen(offset, -transform.rotation);
    return [transform.pivot[0] + turned[0] / transform.zoom, transform.pivot[1] + turned[1] / transform.zoom];
}

/** ITU-R BT.709 luminance of a linear color. */
export function rec709Luminance(color: ArrayLike<number>): number {
    return 0.2126 * color[0]! + 0.7152 * color[1]! + 0.0722 * color[2]!;
}

/** Hue turn and chroma scale in the plane perpendicular to grey, at constant luminance. */
export function rotateHueAndSaturate(color: Rgb, angle: number, saturation: number): Rgb {
    const axisRed: Rgb = [2 / Math.sqrt(6), -1 / Math.sqrt(6), -1 / Math.sqrt(6)];
    const axisGreenBlue: Rgb = [0, 1 / Math.sqrt(2), -1 / Math.sqrt(2)];
    const dot = (a: Rgb, b: Rgb) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const chroma: Vec2 = [dot(axisRed, color), dot(axisGreenBlue, color)];
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    const turned: Vec2 = [saturation * (cosine * chroma[0] - sine * chroma[1]), saturation * (sine * chroma[0] + cosine * chroma[1])];
    const offset = [0, 1, 2].map((channel) => turned[0] * axisRed[channel]! + turned[1] * axisGreenBlue[channel]!) as Rgb;
    const grey = rec709Luminance(color) - rec709Luminance(offset);
    return [offset[0] + grey, offset[1] + grey, offset[2] + grey];
}

/** One feedback color iteration, clamped to [0, ceiling]. */
export function applyFeedbackColor(settings: FeedbackColorSettings, color: Rgb): Rgb {
    const graded = rotateHueAndSaturate(color, settings.hueRotation, settings.saturation);
    return graded.map((channel) => Math.min(Math.max(settings.gain * channel, 0), settings.ceiling)) as Rgb;
}

/** Live color combined with the recolored feedback. */
export function compositeFeedback(mode: FeedbackComposite, live: Rgb, feedback: Rgb, amount: number): Rgb {
    return [0, 1, 2].map((channel) => {
        const liveChannel = live[channel]!;
        const feedbackChannel = feedback[channel]! * amount;
        if (mode === FeedbackComposite.Add) return liveChannel + feedbackChannel;
        if (mode === FeedbackComposite.Max) return Math.max(liveChannel, feedbackChannel);
        return liveChannel * (1 - amount) + feedbackChannel;
    }) as Rgb;
}

// ---- CPU restatement of KaleidoscopeFold.slang ----

/** The shader's KaleidoscopeFold: centre in pixels, first mirror line direction in radians, rotational copies. */
export interface PixelFold {
    readonly center: Vec2;
    readonly rotation: number;
    readonly segments: number;
}

/** Maps a position into the fundamental wedge (pi / segments wide, counter-clockwise from the first mirror line). */
export function foldIntoWedge(fold: PixelFold, position: Vec2): Vec2 {
    const offset: Vec2 = [position[0] - fold.center[0], position[1] - fold.center[1]];
    const radius = Math.hypot(offset[0], offset[1]);
    if (radius === 0) return [fold.center[0], fold.center[1]];
    const segmentAngle = (2 * Math.PI) / fold.segments;
    const angle = Math.atan2(-offset[1], offset[0]) - fold.rotation;
    const withinSegment = angle - segmentAngle * Math.floor(angle / segmentAngle);
    const folded = Math.min(withinSegment, segmentAngle - withinSegment) + fold.rotation;
    return [fold.center[0] + radius * Math.cos(folded), fold.center[1] - radius * Math.sin(folded)];
}
