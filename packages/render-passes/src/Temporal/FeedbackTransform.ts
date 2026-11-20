/**
 * Host-side mirror of Temporal/FeedbackTransform.slang and Temporal/FrameSampling.slang: the settings of one
 * feedback iteration (affine transform of the previous output, its color change, the out-of-frame rule and the
 * composite with the live frame), how they are validated and how they are uploaded.
 *
 * Shared by TransformVideoFeedback and RecursiveKaleidoscope so both passes accept the same ranges, report the
 * same names and feed the shader the same values. All per-iteration quantities are "per frame": feedback is
 * iterative, so their effect accumulates over the frames since the last history reset.
 */

import type { ShaderVar } from "@web-falcor/falcor";
import type { PropertyReader, Vector2 } from "../Utils/PropertyReader.js";

/** Rule for samples outside the frame; values mirror kFrameEdge* in FrameSampling.slang. */
export enum FeedbackEdge {
    /** Outside reads black: the recursion fades out at the borders (the classic monitor bezel). */
    Black = 0,
    /** Outside repeats the nearest edge texel: borders smear outwards. */
    Clamp = 1,
    /** Outside reflects back into the frame: seamless, no black wedges. */
    Mirror = 2,
    /** Outside wraps to the opposite side: the frame tiles. */
    Wrap = 3,
}

/** How the recolored feedback combines with the live frame; values mirror kFeedbackComposite* in FeedbackTransform.slang. */
export enum FeedbackComposite {
    /** live * (1 - amount) + feedback * amount: amount 1 shows feedback alone. */
    Mix = 0,
    /** live + feedback * amount: light accumulates like a re-filmed bright monitor. */
    Add = 1,
    /** max(live, feedback * amount) per channel: brightest wins, no accumulation. */
    Max = 2,
}

/** Affine motion of the previous output per frame, about a pivot that the pass supplies. */
export interface FeedbackTransformSettings {
    /** Scale per frame: > 1 grows the previous image outwards, < 1 shrinks it into a receding tunnel. */
    readonly zoom: number;
    /** Radians per frame; positive turns counter-clockwise on screen. */
    readonly rotation: number;
    /** Shift per frame in UV units (fractions of width and height); +y moves down. */
    readonly translation: Vector2;
}

/** Color change of the feedback per frame. */
export interface FeedbackColorSettings {
    /** Linear multiplier per frame. */
    readonly gain: number;
    /** Hue turn in radians per frame at constant Rec.709 luminance; positive moves red towards green. */
    readonly hueRotation: number;
    /** Chroma scale per frame at constant luminance: 0 = grey, 1 = unchanged. */
    readonly saturation: number;
    /** Upper bound of every feedback channel after the color change (the lower bound is 0). */
    readonly ceiling: number;
}

/** Property names under which a pass exposes the feedback settings. */
export interface FeedbackPropertyNames {
    readonly zoom: string;
    readonly rotation: string;
    readonly translation: string;
    readonly gain: string;
    readonly hueRotation: string;
    readonly saturation: string;
    readonly ceiling: string;
}

// Bilinear history fetches have no mip chain: below 0.5 one output texel would skip history texels (aliasing),
// and the reciprocal bound keeps growth symmetric.
const kMinimumZoom = 0.5;
const kMaximumZoom = 2;
// Half a turn either way per frame; larger angles alias with the opposite direction.
const kMaximumRotation = Math.PI;
// One full frame per frame; beyond that the frame content has left the image after one iteration.
const kMaximumTranslation = 1;
// Gain above 1 is allowed because the ceiling bounds the recursion; 2 is already a blow-out within a few frames.
const kMaximumGain = 2;
// Saturation 2 doubles chroma per frame, which saturates to the ceiling within a few frames.
const kMaximumSaturation = 2;
// Far above scene-referred white and practical HDR highlights; a higher bound adds no headroom worth the risk.
const kMaximumCeiling = 4096;

/** A gentle receding, slowly turning tunnel: 3% shrink and about one degree of turn per frame. */
export const kDefaultFeedbackTransform: FeedbackTransformSettings = { zoom: 0.97, rotation: 0.02, translation: [0, 0] };
/** Near-unity gain with unchanged hue and saturation; the ceiling keeps highlights in a 16x HDR range. */
export const kDefaultFeedbackColor: FeedbackColorSettings = { gain: 0.97, hueRotation: 0, saturation: 1, ceiling: 16 };

/** Reads the transform settings of one update; absent names keep `current`. */
export function readFeedbackTransform(
    reader: PropertyReader,
    names: FeedbackPropertyNames,
    current: FeedbackTransformSettings,
): FeedbackTransformSettings {
    return {
        zoom: reader.number(names.zoom, current.zoom, kMinimumZoom, kMaximumZoom),
        rotation: reader.number(names.rotation, current.rotation, -kMaximumRotation, kMaximumRotation),
        translation: reader.vector2(names.translation, current.translation, -kMaximumTranslation, kMaximumTranslation),
    };
}

/** Reads the color settings of one update; absent names keep `current`. */
export function readFeedbackColor(
    reader: PropertyReader,
    names: FeedbackPropertyNames,
    current: FeedbackColorSettings,
): FeedbackColorSettings {
    return {
        gain: reader.number(names.gain, current.gain, 0, kMaximumGain),
        hueRotation: reader.number(names.hueRotation, current.hueRotation, -kMaximumRotation, kMaximumRotation),
        saturation: reader.number(names.saturation, current.saturation, 0, kMaximumSaturation),
        ceiling: reader.number(names.ceiling, current.ceiling, 0, kMaximumCeiling),
    };
}

/** Owned copies of both settings under the pass's property names, for getProperties(). */
export function writeFeedbackSettings(
    names: FeedbackPropertyNames,
    transform: FeedbackTransformSettings,
    color: FeedbackColorSettings,
): Record<string, number | number[]> {
    return {
        [names.zoom]: transform.zoom,
        [names.rotation]: transform.rotation,
        [names.translation]: [...transform.translation],
        [names.gain]: color.gain,
        [names.hueRotation]: color.hueRotation,
        [names.saturation]: color.saturation,
        [names.ceiling]: color.ceiling,
    };
}

/**
 * Fills a `FeedbackTransform` shader struct. The shader works in pixel units so that rotation stays circular on
 * non-square frames; UV-space pivot and translation are converted here.
 */
export function bindFeedbackTransform(
    variable: ShaderVar,
    transform: FeedbackTransformSettings,
    pivot: Vector2,
    width: number,
    height: number,
): void {
    variable["pivot"] = [pivot[0] * width, pivot[1] * height];
    variable["translation"] = [transform.translation[0] * width, transform.translation[1] * height];
    variable["zoom"] = transform.zoom;
    variable["rotation"] = transform.rotation;
}

/** Fills a `FeedbackColor` shader struct. */
export function bindFeedbackColor(variable: ShaderVar, color: FeedbackColorSettings): void {
    variable["gain"] = color.gain;
    variable["hueRotation"] = color.hueRotation;
    variable["saturation"] = color.saturation;
    variable["ceiling"] = color.ceiling;
}
