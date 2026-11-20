/**
 * Animated punctual-light properties: color, intensity and spot cone angles driven by keyframe tracks
 * (glTF KHR_animation_pointer targeting KHR_lights_punctual). Node-transform animation already moves and aims a
 * light through its node (Scene.updateAnimatedCameraAndLights); these tracks add the photometric side, so a moving
 * head can also change color, dim, or open its beam.
 *
 * The result is expressed in the scene's light model: intensity = color × intensity (as the glTF importer converts
 * static lights), spot opening angle = outer cone angle, penumbra = outer − inner cone angle.
 */

import { float3 } from "../../Utils/Math/Vector.js";
import { sampleKeyframes, type KeyframeInterpolation } from "./SceneAnimation.js";

/** KHR_lights_punctual members a track can drive; values are the JSON-pointer suffixes under `/lights/{i}/`. */
export enum AnimatedLightProperty {
    Color = "color",
    Intensity = "intensity",
    InnerConeAngle = "spot/innerConeAngle",
    OuterConeAngle = "spot/outerConeAngle",
}

/** Components per keyframe value: color is RGB, the others are scalars. */
const kPropertyComponents: Readonly<Record<AnimatedLightProperty, number>> = {
    [AnimatedLightProperty.Color]: 3,
    [AnimatedLightProperty.Intensity]: 1,
    [AnimatedLightProperty.InnerConeAngle]: 1,
    [AnimatedLightProperty.OuterConeAngle]: 1,
};

/** glTF's default spot cone (KHR_lights_punctual): inner 0, outer pi/4. */
const kDefaultInnerConeAngle = 0;
const kDefaultOuterConeAngle = Math.PI / 4;

/** One keyframe track of one light property (times in seconds, ascending). */
export interface LightPropertyTrack {
    readonly property: AnimatedLightProperty;
    readonly times: Float32Array;
    /** Flattened values; CUBICSPLINE stores [inTangent, value, outTangent] per key. */
    readonly values: Float32Array;
    readonly interp: KeyframeInterpolation;
}

/** The authored static values of a light plus the tracks that override some of them over time. */
export interface LightPropertyAnimation {
    readonly color: readonly [number, number, number];
    readonly intensity: number;
    /** Present for spot lights (radians). */
    readonly spot?: { readonly innerConeAngle: number; readonly outerConeAngle: number };
    readonly tracks: readonly LightPropertyTrack[];
}

/** Light parameters in the scene's model at one time. Cone angles are present only for spot lights. */
export interface SampledLightProperties {
    readonly intensity: float3;
    readonly openingAngle?: number;
    readonly penumbraAngle?: number;
}

/** Number of components a property's keyframe values carry. */
export function lightPropertyComponents(property: AnimatedLightProperty): number {
    return kPropertyComponents[property];
}

/** Throws when a track's value count does not match its key count and interpolation. */
export function validateLightPropertyTrack(track: LightPropertyTrack): void {
    const blocksPerKey = track.interp === "CUBICSPLINE" ? 3 : 1;
    const expected = track.times.length * blocksPerKey * lightPropertyComponents(track.property);
    if (track.times.length === 0 || track.values.length !== expected) {
        throw new Error(
            `Light '${track.property}' track has ${track.values.length} values for ${track.times.length} keys (expected ${expected})`,
        );
    }
}

/** Samples every track at `time` (seconds, already looped by the caller) on top of the authored values. */
export function sampleLightProperties(animation: LightPropertyAnimation, time: number): SampledLightProperties {
    let color: readonly number[] = animation.color;
    let intensity = animation.intensity;
    let innerConeAngle = animation.spot?.innerConeAngle ?? kDefaultInnerConeAngle;
    let outerConeAngle = animation.spot?.outerConeAngle ?? kDefaultOuterConeAngle;
    for (const track of animation.tracks) {
        const value = sampleKeyframes(track.times, track.values, lightPropertyComponents(track.property), track.interp, time);
        switch (track.property) {
            case AnimatedLightProperty.Color:
                color = value;
                break;
            case AnimatedLightProperty.Intensity:
                intensity = value[0]!;
                break;
            case AnimatedLightProperty.InnerConeAngle:
                innerConeAngle = value[0]!;
                break;
            case AnimatedLightProperty.OuterConeAngle:
                outerConeAngle = value[0]!;
                break;
        }
    }
    // Negative keys (cubic overshoot or authoring errors) would emit negative light.
    const scale = Math.max(0, intensity);
    const radiance = new float3(Math.max(0, color[0]!) * scale, Math.max(0, color[1]!) * scale, Math.max(0, color[2]!) * scale);
    if (!animation.spot) return { intensity: radiance };
    return { intensity: radiance, openingAngle: outerConeAngle, penumbraAngle: Math.max(0, outerConeAngle - innerConeAngle) };
}

/** First and last key time over all tracks; folded into the scene's animation start and duration. */
export function lightPropertyTimeRange(animation: LightPropertyAnimation): { start: number; end: number } {
    let start = Infinity;
    let end = 0;
    for (const track of animation.tracks) {
        start = Math.min(start, track.times[0]!);
        end = Math.max(end, track.times[track.times.length - 1]!);
    }
    return { start: Number.isFinite(start) ? start : 0, end };
}
