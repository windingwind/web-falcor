/**
 * Properties of Caustics: the settings record, its defaults, validation of a whole update (read everything, then
 * assign) and the property form getProperties() returns. Kept apart from the pass so it is testable without a device.
 *
 * Scalars go through the shared PropertyReader. The 3-vectors and the `water` record are read here with the same
 * wording (the shared reader on this base has no 3-vector or record reads, as in WaterSurfaceSettings.ts); they are
 * split off before the PropertyReader sees the update, so its unknown-name check still covers the rest. The `water`
 * record is the WaterSurface property set and is read by WaterSurface's own reader, so a script can hand the
 * caustics the very record its WaterSurface pass uses (WaterSurface.getProperties()).
 */

import { Properties, type PropertyValue } from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    kDefaultWaterSurfaceSettings,
    readWaterSurfaceSettings,
    waterSurfaceProperties,
    type WaterSurfaceSettings,
} from "../Water/WaterSurfaceSettings.js";

const kPassName = "Caustics";

/** Three-component world vector (direction or position). */
export type CausticsVector3 = [number, number, number];

/** Every Caustics property; see docs/caustics.md for meanings. */
export interface CausticsSettings {
    /** Multiplies the caustic radiance added to `color`; 0 = bypass (bit-identical copy). */
    readonly strength: number;
    /** Normal of the receiver plane; the planar axes are WaterSurface's (Ripples') basis for it. */
    readonly upAxis: CausticsVector3;
    /** A point of the receiver plane and the centre of the receiver rectangle. */
    readonly center: CausticsVector3;
    /** Edge lengths of the receiver rectangle along the planar tangent and bitangent. */
    readonly extent: [number, number];
    /** Distances below and above the receiver plane within which a surface receives caustics. */
    readonly receiverRange: [number, number];
    /** Photons are aimed at the receiver rectangle grown by this fraction of its extent on every side. */
    readonly emissionMargin: number;
    /** Index into the scene's active lights; -1 = the first directional or distant light. */
    readonly lightIndex: number;
    /** Photons per side of the emission grid (photonGrid^2 photons per frame). */
    readonly photonGrid: number;
    /** Cells per side of the caustic map. */
    readonly resolution: number;
    /** Most refractions (or total internal reflections) one photon follows before it is dropped. */
    readonly maxSpecularEvents: number;
    /** Share of an emission cell over which the H09 seeded jitter moves a photon; 0 = cell centres. */
    readonly jitter: number;
    /** H09 seed (uint32) of the emission jitter. */
    readonly seed: number;
    /** Explicit time in seconds; drives the water waves. */
    readonly time: number;
    /** True = photons also refract through the analytic water surface described by `water`. */
    readonly waterEnabled: boolean;
    /** The WaterSurface settings of that surface; its `time` always equals `time`. */
    readonly water: WaterSurfaceSettings;
}

// Positions in world units; 1e6 keeps float32 world coordinates well above millimetre precision (as WaterSurface).
const kMaximumCoordinate = 1e6;
// Smallest receiver edge: a millimetre in metre-scaled scenes.
const kMinimumExtent = 1e-3;
// Time in seconds; the WaterSurface range, within which the float32 wave phase still resolves fractions of a period.
const kMaximumTime = 1e6;
// Strength is a plain multiplier of the added radiance; 1e3 already saturates any tone-mapped receiver.
const kMaximumStrength = 1e3;
// Four extents of margin per side cover photons refracted sideways by up to ~76 degrees over a receiver-sized drop.
const kMaximumEmissionMargin = 4;
const kMaximumLightIndex = 1023;
/**
 * Largest emission grid: 2047^2 photons stay below 2^22, so with at most kFluxFixedPointScale = 2^10 counts per photon
 * (CausticsOptics.ts) a map cell's 32-bit counter cannot overflow even if every photon lands in it.
 */
export const kMaxPhotonGrid = 2047;
// Beyond 2048^2 cells the counter buffer (12 bytes per cell) passes 50 MB, for cells far finer than receiver detail.
const kMaxResolution = 2048;
// Sixteen interfaces: a photon through four nested glass shells and a water surface, with total internal reflections.
const kMaxSpecularEvents = 16;
const kMaximumSeed = 0xffffffff;

/** Defaults: a 10 m x 10 m receiver at y = 0 lit by the first directional light, about a million photons. */
export const kDefaultCausticsSettings: CausticsSettings = {
    strength: 1,
    upAxis: [0, 1, 0],
    center: [0, 0, 0],
    extent: [10, 10],
    // A thin receiver slab around a floor-like plane: surfaces stacked above each other share map cells (one planar
    // map), so the default keeps raised objects such as the refractor itself out of it.
    receiverRange: [0.1, 0.1],
    // A quarter extent per side catches photons bent towards the receiver by glass or waves beside it.
    emissionMargin: 0.25,
    lightIndex: -1,
    // 1024^2 photons onto a 512^2 map with the default margin: about 2.6 photons per cell on an unfocused receiver.
    photonGrid: 1024,
    resolution: 512,
    maxSpecularEvents: 8,
    jitter: 1,
    seed: 0,
    time: 0,
    waterEnabled: false,
    water: kDefaultWaterSurfaceSettings,
};

/** Names of the structured properties read in this module rather than by PropertyReader. */
const kStructuredNames = ["upAxis", "center", "water"];

/**
 * Reads a whole update on top of `current`. Throws (naming the property and the accepted range) on any invalid or
 * unknown value, before anything is returned, so callers assign the result only when the whole update is valid.
 */
export function readCausticsSettings(properties: Properties, current: CausticsSettings): CausticsSettings {
    const structured = new Map<string, PropertyValue>();
    const scalars = new Properties();
    for (const [name, value] of properties.entries()) {
        if (kStructuredNames.includes(name)) structured.set(name, value);
        else scalars.set(name, value);
    }
    const reader = new PropertyReader(kPassName, scalars);
    const time = reader.number("time", current.time, -kMaximumTime, kMaximumTime);
    const settings: CausticsSettings = {
        strength: reader.number("strength", current.strength, 0, kMaximumStrength),
        upAxis: readVector3(structured, "upAxis", current.upAxis, -1, 1),
        center: readVector3(structured, "center", current.center, -kMaximumCoordinate, kMaximumCoordinate),
        extent: reader.vector2("extent", current.extent, kMinimumExtent, kMaximumCoordinate),
        receiverRange: reader.vector2("receiverRange", current.receiverRange, 0, kMaximumCoordinate),
        emissionMargin: reader.number("emissionMargin", current.emissionMargin, 0, kMaximumEmissionMargin),
        lightIndex: reader.integer("lightIndex", current.lightIndex, -1, kMaximumLightIndex),
        photonGrid: reader.integer("photonGrid", current.photonGrid, 1, kMaxPhotonGrid),
        resolution: reader.integer("resolution", current.resolution, 1, kMaxResolution),
        maxSpecularEvents: reader.integer("maxSpecularEvents", current.maxSpecularEvents, 1, kMaxSpecularEvents),
        jitter: reader.number("jitter", current.jitter, 0, 1),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        time,
        waterEnabled: reader.boolean("waterEnabled", current.waterEnabled),
        water: readWater(structured, current.water, time),
    };
    reader.rejectUnknown();
    if (Math.hypot(...settings.upAxis) === 0) throw invalid("upAxis", "a non-zero direction", settings.upAxis);
    return settings;
}

/** Every property; feeding it back through readCausticsSettings is a no-op. */
export function causticsProperties(settings: CausticsSettings): Properties {
    return new Properties({
        strength: settings.strength,
        upAxis: [...settings.upAxis],
        center: [...settings.center],
        extent: [...settings.extent],
        receiverRange: [...settings.receiverRange],
        emissionMargin: settings.emissionMargin,
        lightIndex: settings.lightIndex,
        photonGrid: settings.photonGrid,
        resolution: settings.resolution,
        maxSpecularEvents: settings.maxSpecularEvents,
        jitter: settings.jitter,
        seed: settings.seed,
        time: settings.time,
        waterEnabled: settings.waterEnabled,
        water: waterSurfaceProperties(settings.water).toJSON(),
    });
}

/**
 * The water record on top of the current water settings. Its `time` is replaced by the caustics' own `time` (one clock
 * for the whole pass), so WaterSurface.getProperties() can be passed in unchanged.
 */
function readWater(structured: ReadonlyMap<string, PropertyValue>, current: WaterSurfaceSettings, time: number): WaterSurfaceSettings {
    const value = structured.get("water");
    if (value === undefined) return { ...current, time };
    if (typeof value !== "object" || value === null || Array.isArray(value)) {
        throw invalid("water", "a record of WaterSurface properties", value);
    }
    const record = new Properties();
    for (const [name, field] of Object.entries(value)) if (name !== "time") record.set(name, field);
    try {
        return { ...readWaterSurfaceSettings(record, current), time };
    } catch (error) {
        throw new Error(`${kPassName}: property 'water' is invalid: ${(error as Error).message}`);
    }
}

function readVector3(
    structured: ReadonlyMap<string, PropertyValue>,
    name: string,
    current: CausticsVector3,
    minimum: number,
    maximum: number,
): CausticsVector3 {
    const value = structured.get(name);
    if (value === undefined) return [current[0], current[1], current[2]];
    const valid =
        Array.isArray(value) &&
        value.length === 3 &&
        value.every(
            (component) => typeof component === "number" && Number.isFinite(component) && component >= minimum && component <= maximum,
        );
    if (!valid) throw invalid(name, `three finite numbers, each in [${minimum}, ${maximum}]`, value);
    return [value[0] as number, value[1] as number, value[2] as number];
}

function invalid(name: string, expected: string, value: unknown): Error {
    return new Error(`${kPassName}: property '${name}' must be ${expected}, got ${JSON.stringify(value)}`);
}
