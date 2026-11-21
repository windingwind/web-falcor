/**
 * Properties of WorldShockwave: the settings record, its defaults, validation of a whole update (read everything, then
 * assign) and the property form getProperties() returns. Kept apart from the pass so it is testable without a device.
 * Scalars go through the shared PropertyReader; 3-vectors through WorldDistortion.readVector3.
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

const kPassName = "WorldShockwave";

/** Every WorldShockwave property; see docs/world-shockwave.md for meanings. */
export interface WorldShockwaveSettings {
    readonly center: WorldVector3;
    readonly startTime: number;
    readonly speed: number;
    readonly thickness: number;
    readonly maxRadius: number;
    readonly strength: number;
    readonly falloff: number;
    readonly ringColour: WorldVector3;
    readonly attenuation: number;
    readonly time: number;
    readonly composite: DistortionCompositeSettings;
}

// Positions in world units; 1e4 keeps float32 world coordinates at millimetre precision.
const kMaximumCoordinate = 1e4;
// Explicit times in seconds.
const kMaximumTime = 1e6;
// Shell speeds from a slow stylised ripple (1 mm/s) to beyond the speed of sound in rock (about 6 km/s).
const kMinimumSpeed = 1e-3;
const kMaximumSpeed = 1e4;
// Shell thickness and largest radius: a millimetre to ten kilometres.
const kMinimumLength = 1e-3;
const kMaximumLength = 1e4;
// Refractive-index contrast at the shell's peak. Air compressed to twice its density changes n by about 2.9e-4; a
// shock that reads at a few metres in a shot needs far more, and the sign selects compression or rarefaction.
const kMaximumStrength = 0.05;
// Exponent of the fade over the radius; 8 already confines the wave to the first quarter of maxRadius.
const kMaximumFalloff = 8;
// Largest half-float value, the HDR ceiling of colours elsewhere in the passes.
const kMaximumRadiance = 65504;
// Optical depth of a radial crossing; 16 leaves e^-16 of the light, i.e. opaque.
const kMaximumAttenuation = 16;

/** Defaults: a 2-unit/s shell starting at time 0 at the origin, fading out linearly by radius 6; no glow, no dimming. */
export const kDefaultWorldShockwaveSettings: WorldShockwaveSettings = Object.freeze<WorldShockwaveSettings>({
    center: [0, 0, 0],
    startTime: 0,
    speed: 2,
    thickness: 0.4,
    maxRadius: 6,
    // A few pixels of bending where a ray grazes the default shell at a 45 degree, 720 px high view.
    strength: 5e-3,
    falloff: 1,
    ringColour: [0, 0, 0],
    attenuation: 0,
    time: 0,
    composite: kDefaultDistortionComposite,
});

const kVectorNames = ["center", "ringColour"];

/**
 * Reads a whole update on top of `current`. Throws (naming the property and the accepted range) on any invalid or
 * unknown value before anything is returned, so callers assign the result only when the whole update is valid.
 */
export function readWorldShockwaveSettings(properties: Properties, current: WorldShockwaveSettings): WorldShockwaveSettings {
    const { vectors, scalars } = splitVectorProperties(properties, kVectorNames);
    const reader = new PropertyReader(kPassName, scalars);
    const settings: WorldShockwaveSettings = {
        center: readVector3(kPassName, vectors, "center", current.center, -kMaximumCoordinate, kMaximumCoordinate),
        startTime: reader.number("startTime", current.startTime, -kMaximumTime, kMaximumTime),
        speed: reader.number("speed", current.speed, kMinimumSpeed, kMaximumSpeed),
        thickness: reader.number("thickness", current.thickness, kMinimumLength, kMaximumLength),
        maxRadius: reader.number("maxRadius", current.maxRadius, kMinimumLength, kMaximumLength),
        strength: reader.number("strength", current.strength, -kMaximumStrength, kMaximumStrength),
        falloff: reader.number("falloff", current.falloff, 0, kMaximumFalloff),
        ringColour: readVector3(kPassName, vectors, "ringColour", current.ringColour, 0, kMaximumRadiance),
        attenuation: reader.number("attenuation", current.attenuation, 0, kMaximumAttenuation),
        time: reader.number("time", current.time, -kMaximumTime, kMaximumTime),
        composite: readDistortionComposite(reader, current.composite),
    };
    reader.rejectUnknown();
    return settings;
}

/** Every property; feeding it back through readWorldShockwaveSettings is a no-op. */
export function worldShockwaveProperties(settings: WorldShockwaveSettings): Properties {
    return new Properties({
        center: [...settings.center],
        startTime: settings.startTime,
        speed: settings.speed,
        thickness: settings.thickness,
        maxRadius: settings.maxRadius,
        strength: settings.strength,
        falloff: settings.falloff,
        ringColour: [...settings.ringColour],
        attenuation: settings.attenuation,
        time: settings.time,
        ...distortionCompositeProperties(settings.composite),
    });
}
