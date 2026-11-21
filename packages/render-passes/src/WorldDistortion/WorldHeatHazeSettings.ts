/**
 * Properties of WorldHeatHaze: the settings record, its defaults, validation of a whole update (read everything, then
 * assign) and the property form getProperties() returns. Kept apart from the pass so it is testable without a device.
 * Scalars and enums go through the shared PropertyReader; 3-vectors through WorldDistortion.readVector3.
 */

import { Properties } from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    distortionCompositeProperties,
    kDefaultDistortionComposite,
    readDistortionComposite,
    readVector3,
    splitVectorProperties,
    type DistortionCompositeSettings,
    type WorldVector3,
} from "./WorldDistortion.js";

const kPassName = "WorldHeatHaze";

/** Shape of the hot region. Values mirror kHeatHazeShape* in HeatHazeField.slang. */
export enum HeatHazeShape {
    /** An axis-aligned box, e.g. the air above a road, a runway or a hot plate. */
    Box = 0,
    /** An axis-aligned ellipsoid, e.g. the plume above an exhaust, a fire or an engine. */
    Ellipsoid = 1,
}

/** Every WorldHeatHaze property; see docs/world-heat-haze.md for meanings. */
export interface WorldHeatHazeSettings {
    readonly shape: HeatHazeShape;
    readonly center: WorldVector3;
    readonly halfExtent: WorldVector3;
    readonly edgeSoftness: number;
    readonly verticalFade: number;
    readonly strength: number;
    readonly frequency: number;
    readonly octaves: number;
    readonly flowVelocity: WorldVector3;
    readonly time: number;
    readonly seed: number;
    readonly composite: DistortionCompositeSettings;
}

/** Octave k has frequency `frequency` * 2^k; mirrors kHeatHazeLacunarity in HeatHazeField.slang. */
export const kHeatHazeLacunarity = 2;
/** Octave k has amplitude 0.5^k; mirrors kHeatHazeGain. */
export const kHeatHazeGain = 0.5;
/** Octave k drifts at (1 + k / 2) x flowVelocity; mirrors kHeatHazeOctaveSpeedup. */
export const kHeatHazeOctaveSpeedup = 0.5;
/** Most octaves the kernel sums; each one costs eight lattice hashes per march step. */
export const kMaximumHeatHazeOctaves = 4;

// Positions in world units; 1e4 keeps float32 world coordinates at millimetre precision.
const kMaximumCoordinate = 1e4;
// Smallest half extent: a millimetre in metre-scaled scenes.
const kMinimumHalfExtent = 1e-3;
// Edge softness divides the envelope ramp, so it must stay positive.
const kMinimumEdgeSoftness = 1e-3;
// Refractive-index contrast. Air 50 K above a 288 K ambient changes n by about 4e-5 (n - 1 = 2.9e-4 scales with
// density, i.e. with 1 / T); visible haze in a shot comes from paths of tens to hundreds of metres, so a pass that
// compresses it into a few metres needs a contrast up to about a thousand times larger.
const kMaximumStrength = 0.05;
// Noise cells per world unit; 64 is a cell of 1.6 cm in metre-scaled scenes.
const kMaximumFrequency = 64;
// Hot plumes rise at a few metres per second; 100 leaves room for wind-driven and stylised drift.
const kMaximumFlowSpeed = 100;
// Explicit time in seconds; the whole-record check below bounds it together with the flow.
const kMaximumTime = 1e6;
const kMaximumSeed = 0xffffffff;
/**
 * Largest noise-space coordinate (in cells of the finest octave) the region and the drift may reach: float32 keeps
 * 2^-7 of a cell of resolution up to 2^16, enough for smooth gradients, and the lattice index stays far inside int32.
 */
export const kMaximumHeatHazeNoiseCoordinate = 65536;

/** Defaults: a 2 x 1 x 2 box of hot air on the ground at the origin, rising at 0.8 units/s. */
export const kDefaultWorldHeatHazeSettings: WorldHeatHazeSettings = Object.freeze<WorldHeatHazeSettings>({
    shape: HeatHazeShape.Box,
    center: [0, 0.5, 0],
    halfExtent: [1, 0.5, 1],
    // The outer fifth of the region fades in, so the haze has no visible boundary.
    edgeSoftness: 0.2,
    // Hot air is densest at the hot surface and mixes away above it.
    verticalFade: 0.75,
    // Shifts of a pixel or two through the default box at a 45 degree, 720 px high view: a visible, stylised shimmer.
    strength: 2e-3,
    // Cells of a quarter unit, the size of the eddies over a sunlit road.
    frequency: 4,
    octaves: 2,
    flowVelocity: [0, 0.8, 0],
    time: 0,
    seed: 0,
    composite: kDefaultDistortionComposite,
});

const kVectorNames = ["center", "halfExtent", "flowVelocity"];

/**
 * Reads a whole update on top of `current`. Throws (naming the property and the accepted range) on any invalid or
 * unknown value before anything is returned, so callers assign the result only when the whole update is valid.
 */
export function readWorldHeatHazeSettings(properties: Properties, current: WorldHeatHazeSettings): WorldHeatHazeSettings {
    const { vectors, scalars } = splitVectorProperties(properties, kVectorNames);
    const reader = new PropertyReader(kPassName, scalars);
    const vector = (name: string, value: WorldVector3, minimum: number, maximum: number): WorldVector3 =>
        readVector3(kPassName, vectors, name, value, minimum, maximum);
    const settings: WorldHeatHazeSettings = {
        shape: reader.enumeration("shape", current.shape, HeatHazeShape),
        center: vector("center", current.center, -kMaximumCoordinate, kMaximumCoordinate),
        halfExtent: vector("halfExtent", current.halfExtent, kMinimumHalfExtent, kMaximumCoordinate),
        edgeSoftness: reader.number("edgeSoftness", current.edgeSoftness, kMinimumEdgeSoftness, 1),
        verticalFade: reader.number("verticalFade", current.verticalFade, 0, 1),
        strength: reader.number("strength", current.strength, 0, kMaximumStrength),
        frequency: reader.number("frequency", current.frequency, 0, kMaximumFrequency),
        octaves: reader.integer("octaves", current.octaves, 1, kMaximumHeatHazeOctaves),
        flowVelocity: vector("flowVelocity", current.flowVelocity, -kMaximumFlowSpeed, kMaximumFlowSpeed),
        time: reader.number("time", current.time, -kMaximumTime, kMaximumTime),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        composite: readDistortionComposite(reader, current.composite),
    };
    reader.rejectUnknown();
    const coordinate = heatHazeNoiseCoordinateBound(settings);
    if (!(coordinate <= kMaximumHeatHazeNoiseCoordinate)) {
        throw new Error(
            `${kPassName}: the noise reaches coordinate ${coordinate.toExponential(3)} (finest octave cells), beyond ` +
                `${kMaximumHeatHazeNoiseCoordinate}; lower frequency, octaves, flowVelocity or |time|, or move the region nearer the origin`,
        );
    }
    return settings;
}

/**
 * Largest absolute noise-space coordinate any octave can reach inside the region at the settings' time: the finest
 * octave's frequency times (the region's farthest coordinate plus its drift).
 */
export function heatHazeNoiseCoordinateBound(settings: WorldHeatHazeSettings): number {
    const finestOctave = settings.octaves - 1;
    const finestFrequency = settings.frequency * kHeatHazeLacunarity ** finestOctave;
    const fastestDrift = 1 + kHeatHazeOctaveSpeedup * finestOctave;
    let bound = 0;
    for (let axis = 0; axis < 3; axis++) {
        const reach = Math.abs(settings.center[axis]!) + settings.halfExtent[axis]!;
        const drift = Math.abs(settings.flowVelocity[axis]! * fastestDrift * settings.time);
        bound = Math.max(bound, finestFrequency * (reach + drift));
    }
    return bound;
}

/** Every property, enums by name; feeding it back through readWorldHeatHazeSettings is a no-op. */
export function worldHeatHazeProperties(settings: WorldHeatHazeSettings): Properties {
    return new Properties({
        shape: HeatHazeShape[settings.shape]!,
        center: [...settings.center],
        halfExtent: [...settings.halfExtent],
        edgeSoftness: settings.edgeSoftness,
        verticalFade: settings.verticalFade,
        strength: settings.strength,
        frequency: settings.frequency,
        octaves: settings.octaves,
        flowVelocity: [...settings.flowVelocity],
        time: settings.time,
        seed: settings.seed,
        ...distortionCompositeProperties(settings.composite),
    });
}
