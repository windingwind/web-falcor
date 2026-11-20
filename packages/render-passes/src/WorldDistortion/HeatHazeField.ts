/**
 * Host mirror of HeatHazeField.slang and of WorldHeatHaze's ray integral: the hot region's interval along a ray, its
 * envelope, the advected seeded noise with its analytic gradient, and the midpoint-rule deflection. The GPU tests check
 * the kernel against it; tools can use it to place particles or probes in the same field. Computed in double precision,
 * so it matches the kernel to float32 rounding, not bit for bit.
 */

import { seededHash, seededUniform } from "@web-falcor/falcor";
import type { WorldVector3 } from "./WorldDistortion.js";
import {
    HeatHazeShape,
    kHeatHazeGain,
    kHeatHazeLacunarity,
    kHeatHazeOctaveSpeedup,
    type WorldHeatHazeSettings,
} from "./WorldHeatHazeSettings.js";

/** A ray interval [enter, exit]; empty when exit <= enter. */
export interface RayInterval {
    readonly enter: number;
    readonly exit: number;
}

/** Noise value and its gradient (per world unit) at one position. */
export interface NoiseSample {
    readonly value: number;
    readonly gradient: WorldVector3;
}

/** The deflection WorldHeatHaze integrates along one ray. */
export interface HeatHazeRaySample {
    /** World-space change of the ray direction, radians (the `deflection` output's xyz). */
    readonly deflection: WorldVector3;
    /** Length of the visible ray inside the region (the `deflection` output's w). */
    readonly length: number;
    /** The visible interval inside the region; empty when the ray misses it or it lies behind the visible surface. */
    readonly interval: RayInterval;
}

const kEmptyInterval: RayInterval = { enter: 0, exit: 0 };

/** The part of a ray (unit direction) inside the region, clipped to start at the origin. */
export function heatHazeRegionInterval(settings: WorldHeatHazeSettings, origin: WorldVector3, direction: WorldVector3): RayInterval {
    const { center, halfExtent } = settings;
    if (settings.shape === HeatHazeShape.Ellipsoid) {
        const localOrigin = componentwise(origin, (value, axis) => (value - center[axis]!) / halfExtent[axis]!);
        const localDirection = componentwise(direction, (value, axis) => value / halfExtent[axis]!);
        const a = dot(localDirection, localDirection);
        const halfB = dot(localOrigin, localDirection);
        const c = dot(localOrigin, localOrigin) - 1;
        const discriminant = halfB * halfB - a * c;
        if (!(discriminant > 0)) return kEmptyInterval;
        const root = Math.sqrt(discriminant);
        return { enter: Math.max((-halfB - root) / a, 0), exit: (-halfB + root) / a };
    }
    let enter = 0;
    let exit = Infinity;
    for (let axis = 0; axis < 3; axis++) {
        const minimum = center[axis]! - halfExtent[axis]!;
        const maximum = center[axis]! + halfExtent[axis]!;
        if (direction[axis] === 0) {
            if (origin[axis]! < minimum || origin[axis]! > maximum) return kEmptyInterval;
            continue;
        }
        const first = (minimum - origin[axis]!) / direction[axis]!;
        const second = (maximum - origin[axis]!) / direction[axis]!;
        enter = Math.max(enter, Math.min(first, second));
        exit = Math.min(exit, Math.max(first, second));
    }
    return exit > enter ? { enter, exit } : kEmptyInterval;
}

/** Envelope in [0, 1]: smooth edge falloff times the vertical fade; 0 outside the region. */
export function heatHazeEnvelope(settings: WorldHeatHazeSettings, position: WorldVector3): number {
    const local = componentwise(position, (value, axis) => (value - settings.center[axis]!) / settings.halfExtent[axis]!);
    const radius = settings.shape === HeatHazeShape.Box ? Math.max(...local.map((value) => Math.abs(value))) : Math.hypot(...local);
    const edge = saturate((1 - radius) / settings.edgeSoftness);
    const height = saturate(0.5 * (local[1] + 1));
    return edge * edge * (3 - 2 * edge) * (1 - settings.verticalFade * height);
}

/** Advected fractal value noise N(x, t) at the settings' time, with its world-space gradient. */
export function heatHazeNoise(settings: WorldHeatHazeSettings, position: WorldVector3): NoiseSample {
    let value = 0;
    let gradient: WorldVector3 = [0, 0, 0];
    let frequency = settings.frequency;
    let amplitude = 1;
    for (let octave = 0; octave < settings.octaves; octave++) {
        const driftScale = (1 + kHeatHazeOctaveSpeedup * octave) * settings.time;
        const noisePosition = componentwise(
            position,
            (coordinate, axis) => (coordinate - settings.flowVelocity[axis]! * driftScale) * frequency,
        );
        const sample = valueNoise(noisePosition, settings.seed, octave);
        value += amplitude * sample.value;
        gradient = addScaled(gradient, sample.gradient, amplitude * frequency);
        frequency *= kHeatHazeLacunarity;
        amplitude *= kHeatHazeGain;
    }
    return { value, gradient };
}

/**
 * WorldHeatHaze's deflection along one ray (unit direction) that reaches the visible surface at `visibleDistance`
 * (Infinity without geometry): the midpoint rule with `composite.stepCount` samples over the visible interval.
 */
export function integrateHeatHaze(
    settings: WorldHeatHazeSettings,
    origin: WorldVector3,
    direction: WorldVector3,
    visibleDistance: number,
): HeatHazeRaySample {
    const region = heatHazeRegionInterval(settings, origin, direction);
    const interval = { enter: region.enter, exit: Math.min(region.exit, visibleDistance) };
    let deflection: WorldVector3 = [0, 0, 0];
    if (settings.strength === 0 || !(interval.exit > interval.enter)) return { deflection, length: 0, interval: kEmptyInterval };
    const steps = settings.composite.stepCount;
    const stepLength = (interval.exit - interval.enter) / steps;
    for (let step = 0; step < steps; step++) {
        const distance = interval.enter + (step + 0.5) * stepLength;
        const position = componentwise(origin, (value, axis) => value + distance * direction[axis]!);
        const envelope = heatHazeEnvelope(settings, position);
        if (envelope === 0) continue;
        const gradient = addScaled([0, 0, 0], heatHazeNoise(settings, position).gradient, settings.strength * envelope);
        const across = addScaled(gradient, direction, -dot(gradient, direction));
        deflection = addScaled(deflection, across, stepLength);
    }
    return { deflection, length: interval.exit - interval.enter, interval };
}

/** Cubic value noise on the octave's H09 seeded lattice, gradient per noise cell (mirrors valueNoiseGradient). */
function valueNoise(position: WorldVector3, seed: number, octave: number): NoiseSample {
    const cell = position.map(Math.floor) as WorldVector3;
    const fraction = componentwise(position, (value, axis) => value - cell[axis]!);
    const weight = fraction.map((value) => value * value * (3 - 2 * value));
    const weightSlope = fraction.map((value) => 6 * value * (1 - value));
    const corner = (x: number, y: number, z: number): number => latticeValue(cell[0] + x, cell[1] + y, cell[2] + z, seed, octave);
    const [c000, c100, c010, c110] = [corner(0, 0, 0), corner(1, 0, 0), corner(0, 1, 0), corner(1, 1, 0)];
    const [c001, c101, c011, c111] = [corner(0, 0, 1), corner(1, 0, 1), corner(0, 1, 1), corner(1, 1, 1)];
    const [wx, wy, wz] = weight as WorldVector3;
    const a00 = lerp(c000, c100, wx);
    const a10 = lerp(c010, c110, wx);
    const a01 = lerp(c001, c101, wx);
    const a11 = lerp(c011, c111, wx);
    const slopeX = lerp(lerp(c100 - c000, c110 - c010, wy), lerp(c101 - c001, c111 - c011, wy), wz);
    const slopeY = lerp(a10 - a00, a11 - a01, wz);
    const slopeZ = lerp(a01, a11, wy) - lerp(a00, a10, wy);
    return {
        value: lerp(lerp(a00, a10, wy), lerp(a01, a11, wy), wz),
        gradient: [weightSlope[0]! * slopeX, weightSlope[1]! * slopeY, weightSlope[2]! * slopeZ],
    };
}

/** Mirrors latticeValue in HeatHazeField.slang; negative cells wrap to uint32 as the shader's uint() does. */
function latticeValue(x: number, y: number, z: number, seed: number, octave: number): number {
    return seededUniform(seed, x >>> 0, seededHash(y >>> 0, z >>> 0, octave));
}

/** a + scale * b. */
function addScaled(a: WorldVector3, b: WorldVector3, scale: number): WorldVector3 {
    return [a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2]];
}

function componentwise(vector: WorldVector3, map: (value: number, axis: number) => number): WorldVector3 {
    return [map(vector[0], 0), map(vector[1], 1), map(vector[2], 2)];
}

function dot(a: readonly number[], b: readonly number[]): number {
    return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function lerp(start: number, end: number, weight: number): number {
    return start + (end - start) * weight;
}

function saturate(value: number): number {
    return Math.min(Math.max(value, 0), 1);
}
