/**
 * SparkRibbonTrails model: the trail settings of the SparkRibbonTrails pass, their validation, and the CPU reference
 * (float64) of the per-particle part of SparkRibbonTrails.cs.slang. Particles come from the emitter-binding hook
 * (ParticleEmitter.ts); this file covers what the pass adds on top of them.
 *
 * Trail. A spark of age a is drawn over the exposure interval [a - shutter, a], clipped to its birth (age 0) and to its
 * collision (age a_c, below): the analytic trajectory x(s) of ParticleEmitter.ts is sampled at trailSamples ages
 * s_0 < ... < s_{n-1} evenly spread over the clipped interval, and the projected samples form a polyline ribbon of
 * world width `width`. Exposure integration: a still spark deposits the coverage E = peak x (profile disc area) x R^2
 * over the exposure; a moving spark deposits the share tau_i = (s_{i+1} - s_i) / shutter of it along segment i, spread
 * over the segment's length, so slow parts of the path are bright and fast parts faint, and the total matches the still
 * spark for every shutter and speed. Segment i owns the pixels whose closest point on it lies in [0, 1) of its length
 * (the first and last segments also own the round caps), so joints are not counted twice. Per pixel:
 *     weight = peak x k(d / R) x (tau_i / L_i) x L x A_disc / (A_disc + A_strip)   with L = sum L_i (pixels),
 * i.e. the coverage per unit length tau_i / L_i of segment i, normalised so a uniform trail spreads exactly E over its
 * disc + strip footprint (A_disc = pi R^2 / 3, A_strip = 16 / 15 R L for the profile k(s) = (1 - s^2)^2). R is the
 * ribbon radius at the head's depth. A trail shorter than kStillTrailPixels is drawn as one still disc with
 * peak x tau_total.
 *
 * Colour: sparks cool along their life, lerp(hotColour, coolColour, age / lifetime) x intensity, per segment at its
 * mid-age, so the tail of a trail is hotter than its head when the spark has cooled during the exposure.
 *
 * Collision with the scene depth (screen space, `collide`): the trajectory is marched from birth to the current age at
 * collisionSteps even steps; the first sample that is behind the visible surface at its pixel by less than
 * collisionThickness (deeper means passing behind the surface, not hitting it) is refined by kRefineIterations
 * bisections of the "behind the surface" test. The refined age a_c ends the
 * trail, and an ember stays at x(a_c), lifted by emberLift towards the camera so it is not lost in the surface's depth:
 * a disc of world diameter emberSize with colour emberColour x emberIntensity x (1 - e / emberLifetime)^2 at ember age
 * e = a - a_c, gone after emberLifetime. Everything is recomputed per frame from the depth buffer, so it is a pure
 * function of the time, the seeds, the camera and posW.
 *
 * Licence: original implementation under the project's licence; no Shadertoy or NC source adapted.
 */

import { type PropertyValue } from "@web-falcor/falcor";
import { type PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

/** Trail, ember and collision settings of the SparkRibbonTrails pass. */
export interface SparkTrailSettings {
    /** Exposure interval in seconds: the trail shows the path over [age - shutter, age]. */
    readonly shutter: number;
    /** Trajectory samples per trail (trailSamples - 1 ribbon segments). */
    readonly trailSamples: number;
    /** World width of the ribbon (a spark's diameter). */
    readonly width: number;
    /** Largest ribbon radius in pixels (cost bound for near sparks). */
    readonly maxRadius: number;
    /** Linear RGB colour of a fresh spark and of a spark at the end of its life. */
    readonly hotColour: Vector3;
    readonly coolColour: Vector3;
    /** Radiance multiplier of the sparks. */
    readonly intensity: number;
    /** Peak coverage of a still spark in [0, 1]. */
    readonly opacity: number;
    /** Depth range (world units) in front of a surface over which trails fade out; 0 = hard depth test. */
    readonly softDepthFade: number;
    /** Collide with the scene depth and leave embers. */
    readonly collide: boolean;
    /** Even steps of the collision march from birth to the current age. */
    readonly collisionSteps: number;
    /** A sample deeper behind the surface than this (world units) passes behind it instead of colliding. */
    readonly collisionThickness: number;
    /** Seconds an ember glows after the collision. */
    readonly emberLifetime: number;
    /** World diameter of an ember. */
    readonly emberSize: number;
    readonly emberColour: Vector3;
    readonly emberIntensity: number;
    /** World distance an ember is moved towards the camera, off the surface it sits on. */
    readonly emberLift: number;
    /** Sparks nearer to the camera than this view depth are not drawn (world units). */
    readonly near: number;
}

/**
 * Defaults: a 1/30 s exposure (a 180-degree shutter at 15 fps reads well for sparks; film uses 1/48 s), 16 samples, a
 * 6 mm spark core, white-hot to orange colours, embers that glow for 0.6 s.
 */
export const kDefaultSparkTrail: SparkTrailSettings = Object.freeze({
    shutter: 1 / 30,
    trailSamples: 16,
    width: 0.006,
    maxRadius: 4,
    hotColour: [1, 0.9, 0.6] as Vector3,
    coolColour: [1, 0.35, 0.05] as Vector3,
    intensity: 4,
    opacity: 1,
    softDepthFade: 0.02,
    collide: true,
    collisionSteps: 32,
    collisionThickness: 0.15,
    emberLifetime: 0.6,
    emberSize: 0.015,
    emberColour: [1, 0.3, 0.05] as Vector3,
    emberIntensity: 2,
    emberLift: 0.01,
    near: 0.05,
});

// ---- property ranges ----

const kMaximumShutter = 1;
/** Mirrors kMaximumTrailSamples in SparkRibbonTrails.cs.slang (sample positions live in a local array). */
export const kMaximumTrailSamples = 64;
const kMinimumTrailSamples = 2;
const kMaximumWidth = 1;
const kMinimumRadiusBound = 1;
const kMaximumRadiusBound = 16;
// Radiance is accumulated in 16.16 fixed point; 64 leaves room for about 1000 full sparks per pixel.
const kMaximumIntensity = 64;
const kMaximumSoftDepthFade = 10;
const kMinimumCollisionSteps = 2;
const kMaximumCollisionSteps = 256;
const kMaximumThickness = 100;
const kMaximumEmberLifetime = 100;
const kMaximumEmberSize = 1;
const kMaximumEmberLift = 1;
const kMinimumNear = 1e-3;
const kMaximumNear = 10;

// ---- shared model constants (mirrored in SparkRibbonTrails.cs.slang) ----

/** Smallest ribbon / ember radius in pixels; narrower sparks keep their coverage at this radius. */
export const kMinimumTrailRadius = 0.75;
/** A trail shorter than this (pixels) is drawn as one still disc. */
export const kStillTrailPixels = 0.5;
/** Bisection steps that refine a collision between two march samples (2^-10 of a step). */
export const kRefineIterations = 10;
/** Area of the profile (1 - s^2)^2 over a unit disc, pi / 3, and over a unit-width strip, 16 / 15. */
export const kTrailProfileDiscArea = Math.PI / 3;
export const kTrailProfileStripWidth = 16 / 15;

/** Reads every trail property present in `reader`. */
export function readSparkTrailSettings(reader: PropertyReader, current: SparkTrailSettings): SparkTrailSettings {
    return {
        shutter: reader.number("shutter", current.shutter, 0, kMaximumShutter),
        trailSamples: reader.integer("trailSamples", current.trailSamples, kMinimumTrailSamples, kMaximumTrailSamples),
        width: reader.number("width", current.width, 0, kMaximumWidth),
        maxRadius: reader.number("maxRadius", current.maxRadius, kMinimumRadiusBound, kMaximumRadiusBound),
        hotColour: reader.vector3("hotColour", current.hotColour, 0, 1),
        coolColour: reader.vector3("coolColour", current.coolColour, 0, 1),
        intensity: reader.number("intensity", current.intensity, 0, kMaximumIntensity),
        opacity: reader.number("opacity", current.opacity, 0, 1),
        softDepthFade: reader.number("softDepthFade", current.softDepthFade, 0, kMaximumSoftDepthFade),
        collide: reader.boolean("collide", current.collide),
        collisionSteps: reader.integer("collisionSteps", current.collisionSteps, kMinimumCollisionSteps, kMaximumCollisionSteps),
        collisionThickness: reader.number("collisionThickness", current.collisionThickness, 0, kMaximumThickness),
        emberLifetime: reader.number("emberLifetime", current.emberLifetime, 0, kMaximumEmberLifetime),
        emberSize: reader.number("emberSize", current.emberSize, 0, kMaximumEmberSize),
        emberColour: reader.vector3("emberColour", current.emberColour, 0, 1),
        emberIntensity: reader.number("emberIntensity", current.emberIntensity, 0, kMaximumIntensity),
        emberLift: reader.number("emberLift", current.emberLift, 0, kMaximumEmberLift),
        near: reader.number("near", current.near, kMinimumNear, kMaximumNear),
    };
}

/** The trail settings as pass properties. */
export function sparkTrailProperties(settings: SparkTrailSettings): Record<string, PropertyValue> {
    return {
        ...settings,
        hotColour: [...settings.hotColour],
        coolColour: [...settings.coolColour],
        emberColour: [...settings.emberColour],
    };
}

/** The exposed part [start, end] of a spark's path in ages, or null when nothing of it is exposed. */
export function trailInterval(age: number, shutter: number, collisionAge: number | null): [number, number] | null {
    const start = Math.max(age - shutter, 0);
    const end = collisionAge === null ? age : Math.min(age, collisionAge);
    return end > start || (shutter === 0 && collisionAge === null) ? [start, end] : null;
}

/** trailSamples ages evenly spread over [start, end]. */
export function trailSampleAges(start: number, end: number, samples: number): number[] {
    return Array.from({ length: samples }, (_, index) => start + ((end - start) * index) / (samples - 1));
}

/**
 * The march-and-bisect collision search: the first of `steps` even ages in (0, age] whose position is behind the
 * surface by less than `thickness`, refined by kRefineIterations bisections of "behind the surface". `behind(a)` returns
 * the depth of the trajectory point behind the visible surface at its pixel (negative in front; -kNoParticleDepth off
 * screen, behind the near plane or on the sky). Returns null when there is no collision.
 */
export function findCollisionAge(age: number, steps: number, thickness: number, behind: (sampleAge: number) => number): number | null {
    let previous = 0;
    for (let step = 1; step <= steps; step++) {
        const sampleAge = (age * step) / steps;
        const depthBehind = behind(sampleAge);
        if (depthBehind > 0 && depthBehind < thickness) {
            let low = previous;
            let high = sampleAge;
            for (let iteration = 0; iteration < kRefineIterations; iteration++) {
                const middle = 0.5 * (low + high);
                if (behind(middle) > 0) high = middle;
                else low = middle;
            }
            return high;
        }
        previous = sampleAge;
    }
    return null;
}

/** Ember brightness factor (1 - e / emberLifetime)^2 at ember age e; 0 outside [0, emberLifetime). */
export function emberFade(emberAge: number, emberLifetime: number): number {
    if (emberAge < 0 || emberAge >= emberLifetime) return 0;
    const remaining = 1 - emberAge / emberLifetime;
    return remaining * remaining;
}

/** Coverage per unit length scale of a trail of total length L (pixels) with radius R: A_disc / (A_disc + A_strip). */
export function trailNormalisation(radius: number, totalLength: number): number {
    const disc = kTrailProfileDiscArea * radius * radius;
    return disc / (disc + kTrailProfileStripWidth * radius * totalLength);
}
