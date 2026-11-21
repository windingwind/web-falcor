/**
 * Properties of WaterSurface: the settings record, its defaults, validation of a whole update (read everything, then
 * assign) and the property form getProperties() returns. Kept apart from the pass so it is testable without a device.
 *
 * Scalars and enums go through the shared PropertyReader. The structured values (3-vectors, colours and the `waves`
 * list) are read here with the same wording, because the shared reader on this base has no 3-vector or record-list
 * reads; they are split off before the PropertyReader sees the update, so its unknown-name check still covers the rest.
 */

import { Properties, type PropertyValue } from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    deepWaterSpeed,
    generateWindWaves,
    kMaxWaterWaves,
    planarDirection,
    resolveWaterWaves,
    waterPlaneBasis,
    waveFoldOver,
    type WaterPlaneBasis,
    type WaterVector3,
    type WaterWave,
    type WaterWaveSpec,
} from "./WaterWaves.js";

const kPassName = "WaterSurface";

/** Where the reflected radiance comes from. */
export enum WaterReflectionSource {
    /** The constant `skyColour`. */
    SkyColour = 0,
    /** The scene's environment map in the reflected direction (`skyColour` when the scene has none). */
    EnvMap = 1,
}

/** Where the wave set comes from. */
export enum WaterWaveSource {
    /** Generated from windSpeed, windDirection, waveCount, seed and choppiness (generateWindWaves). */
    Wind = 0,
    /** The `waves` list as authored. */
    Explicit = 1,
}

/** Every WaterSurface property; see docs/water-surface.md for meanings. */
export interface WaterSurfaceSettings {
    readonly height: number;
    readonly upAxis: WaterVector3;
    readonly center: WaterVector3;
    readonly extent: [number, number];
    readonly time: number;
    readonly waveSource: WaterWaveSource;
    readonly windSpeed: number;
    readonly windDirection: WaterVector3;
    readonly waveCount: number;
    readonly seed: number;
    readonly choppiness: number;
    readonly waves: readonly WaterWaveSpec[];
    readonly amplitudeScale: number;
    readonly ior: number;
    readonly reflectionSource: WaterReflectionSource;
    readonly skyColour: WaterVector3;
    readonly absorption: WaterVector3;
    readonly shallowTint: WaterVector3;
    readonly deepColour: WaterVector3;
    readonly refractionOffset: number;
    readonly rippleStrength: number;
    readonly shoreFadeDepth: number;
    readonly foamDepth: number;
    readonly foamIntensity: number;
    readonly foamColour: WaterVector3;
    readonly opacity: number;
}

// Positions and heights are world units; 1e6 keeps float32 world coordinates well above millimetre precision.
const kMaximumCoordinate = 1e6;
// Smallest plane edge: a millimetre in metre-scaled scenes.
const kMinimumExtent = 1e-3;
// Time in seconds; within 1e6 s the float32 phase k (D.q - c t) still resolves fractions of a wave period.
const kMaximumTime = 1e6;
// Hurricane-force wind; beyond it the Pierson-Moskowitz sea is no longer a meaningful model. 0.1 m/s keeps the peak
// wavelength (proportional to U^2) above about 6 mm.
const kMinimumWindSpeed = 0.1;
const kMaximumWindSpeed = 40;
const kMaximumSeed = 0xffffffff;
// Wavelength range of authored waves: capillary ripples (1 cm) to ocean swell (10 km).
const kMinimumWavelength = 0.01;
const kMaximumWavelength = 1e4;
const kMaximumAmplitude = 100;
const kMaximumWaveSpeed = 1e3;
const kMaximumPhase = 1e3;
const kMaximumAmplitudeScale = 100;
// Indices of refraction of real liquids and glasses lie within [1, 3].
const kMinimumIor = 1;
const kMaximumIor = 3;
// Largest half-float value, the HDR ceiling of colours elsewhere in the passes.
const kMaximumRadiance = 65504;
// Absorption coefficients per world unit; 1e4 is opaque after 0.1 mm in metre-scaled scenes.
const kMaximumAbsorption = 1e4;
// Pixels per unit of normal tilt; 256 already shifts the refraction by a large share of a frame.
const kMaximumRefractionOffset = 256;
const kMaximumRippleStrength = 16;
const kMaximumDepthScale = 1e3;

/** Defaults: a calm water plane at height 0, y up, a light breeze, clear water (Pope & Fry 1997 absorption). */
export const kDefaultWaterSurfaceSettings: WaterSurfaceSettings = {
    height: 0,
    upAxis: [0, 1, 0],
    center: [0, 0, 0],
    extent: [1000, 1000],
    time: 0,
    waveSource: WaterWaveSource.Wind,
    // A 2 m/s breeze: peak wavelength about 3.3 m, which suits room- to street-sized scenes.
    windSpeed: 2,
    windDirection: [1, 0, 0],
    waveCount: 4,
    seed: 0,
    choppiness: 0.5,
    waves: [],
    amplitudeScale: 1,
    // Water at 20 deg C for visible light.
    ior: 1.33,
    reflectionSource: WaterReflectionSource.SkyColour,
    skyColour: [0.45, 0.6, 0.8],
    // Pure water, Pope & Fry (1997): about 0.45 / m at 680 nm, 0.0565 / m at 550 nm, 0.0092 / m at 450 nm.
    absorption: [0.45, 0.0565, 0.0092],
    shallowTint: [1, 1, 1],
    deepColour: [0.004, 0.025, 0.04],
    refractionOffset: 24,
    rippleStrength: 1,
    shoreFadeDepth: 0.05,
    foamDepth: 0.1,
    foamIntensity: 0.6,
    foamColour: [0.9, 0.93, 0.95],
    opacity: 1,
};

/** Names of the structured properties read in this module rather than by PropertyReader. */
const kStructuredNames = [
    "upAxis",
    "center",
    "windDirection",
    "waves",
    "skyColour",
    "absorption",
    "shallowTint",
    "deepColour",
    "foamColour",
];

/** Names accepted inside one `waves` entry. */
const kWaveFieldNames = ["wavelength", "amplitude", "direction", "speed", "steepness", "phase"];

/**
 * Reads a whole update on top of `current`. Throws (naming the property and the accepted range) on any invalid or
 * unknown value, before anything is returned, so callers assign the result only when the whole update is valid.
 */
export function readWaterSurfaceSettings(properties: Properties, current: WaterSurfaceSettings): WaterSurfaceSettings {
    const structured = new Map<string, PropertyValue>();
    const scalars = new Properties();
    for (const [name, value] of properties.entries()) {
        if (kStructuredNames.includes(name)) structured.set(name, value);
        else scalars.set(name, value);
    }
    const reader = new PropertyReader(kPassName, scalars);
    const settings: WaterSurfaceSettings = {
        height: reader.number("height", current.height, -kMaximumCoordinate, kMaximumCoordinate),
        upAxis: readVector3(structured, "upAxis", current.upAxis, -1, 1),
        center: readVector3(structured, "center", current.center, -kMaximumCoordinate, kMaximumCoordinate),
        extent: reader.vector2("extent", current.extent, kMinimumExtent, kMaximumCoordinate),
        time: reader.number("time", current.time, -kMaximumTime, kMaximumTime),
        waveSource: reader.enumeration("waveSource", current.waveSource, WaterWaveSource),
        windSpeed: reader.number("windSpeed", current.windSpeed, kMinimumWindSpeed, kMaximumWindSpeed),
        windDirection: readVector3(structured, "windDirection", current.windDirection, -1, 1),
        waveCount: reader.integer("waveCount", current.waveCount, 1, kMaxWaterWaves),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        choppiness: reader.number("choppiness", current.choppiness, 0, 1),
        waves: readWaves(structured, current.waves),
        amplitudeScale: reader.number("amplitudeScale", current.amplitudeScale, 0, kMaximumAmplitudeScale),
        ior: reader.number("ior", current.ior, kMinimumIor, kMaximumIor),
        reflectionSource: reader.enumeration("reflectionSource", current.reflectionSource, WaterReflectionSource),
        skyColour: readVector3(structured, "skyColour", current.skyColour, 0, kMaximumRadiance),
        absorption: readVector3(structured, "absorption", current.absorption, 0, kMaximumAbsorption),
        shallowTint: readVector3(structured, "shallowTint", current.shallowTint, 0, 1),
        deepColour: readVector3(structured, "deepColour", current.deepColour, 0, kMaximumRadiance),
        refractionOffset: reader.number("refractionOffset", current.refractionOffset, 0, kMaximumRefractionOffset),
        rippleStrength: reader.number("rippleStrength", current.rippleStrength, 0, kMaximumRippleStrength),
        shoreFadeDepth: reader.number("shoreFadeDepth", current.shoreFadeDepth, 0, kMaximumDepthScale),
        foamDepth: reader.number("foamDepth", current.foamDepth, 0, kMaximumDepthScale),
        foamIntensity: reader.number("foamIntensity", current.foamIntensity, 0, 1),
        foamColour: readVector3(structured, "foamColour", current.foamColour, 0, kMaximumRadiance),
        opacity: reader.number("opacity", current.opacity, 0, 1),
    };
    reader.rejectUnknown();
    // Whole-record checks: they depend on several properties at once.
    if (Math.hypot(...settings.upAxis) === 0) throw invalid("upAxis", "a non-zero direction", settings.upAxis);
    const basis = waterPlaneBasis(settings.upAxis);
    activeWaves(basis, settings);
    return settings;
}

/**
 * The resolved waves in effect (wind-generated or explicit, amplitudes scaled). Throws when a direction lies along the
 * up axis or the set would fold over (sum of Q k A above 1).
 */
export function activeWaves(basis: WaterPlaneBasis, settings: WaterSurfaceSettings): WaterWave[] {
    const specs = activeWaveSpecs(basis, settings);
    const waves = resolveWaterWaves(basis, specs, settings.amplitudeScale);
    const foldOver = waveFoldOver(waves);
    if (foldOver > 1) {
        throw new Error(
            `${kPassName}: the waves fold over (sum of steepness x wavenumber x amplitude = ${foldOver.toFixed(4)} > 1); ` +
                "lower steepness/choppiness or amplitudeScale",
        );
    }
    return waves;
}

/** The authored form of the waves in effect (world directions, unscaled amplitudes). */
export function activeWaveSpecs(basis: WaterPlaneBasis, settings: WaterSurfaceSettings): WaterWaveSpec[] {
    if (settings.waveSource === WaterWaveSource.Explicit) return settings.waves.map((wave) => ({ ...wave }));
    if (!planarDirection(basis, settings.windDirection))
        throw invalid("windDirection", "a direction not parallel to upAxis", settings.windDirection);
    return generateWindWaves(basis, settings);
}

/** Every property, enums by name; feeding it back through readWaterSurfaceSettings is a no-op. */
export function waterSurfaceProperties(settings: WaterSurfaceSettings): Properties {
    return new Properties({
        height: settings.height,
        upAxis: [...settings.upAxis],
        center: [...settings.center],
        extent: [...settings.extent],
        time: settings.time,
        waveSource: WaterWaveSource[settings.waveSource]!,
        windSpeed: settings.windSpeed,
        windDirection: [...settings.windDirection],
        waveCount: settings.waveCount,
        seed: settings.seed,
        choppiness: settings.choppiness,
        waves: settings.waves.map((wave) => ({ ...wave, direction: [...wave.direction] })),
        amplitudeScale: settings.amplitudeScale,
        ior: settings.ior,
        reflectionSource: WaterReflectionSource[settings.reflectionSource]!,
        skyColour: [...settings.skyColour],
        absorption: [...settings.absorption],
        shallowTint: [...settings.shallowTint],
        deepColour: [...settings.deepColour],
        refractionOffset: settings.refractionOffset,
        rippleStrength: settings.rippleStrength,
        shoreFadeDepth: settings.shoreFadeDepth,
        foamDepth: settings.foamDepth,
        foamIntensity: settings.foamIntensity,
        foamColour: [...settings.foamColour],
        opacity: settings.opacity,
    });
}

function readVector3(
    structured: ReadonlyMap<string, PropertyValue>,
    name: string,
    current: WaterVector3,
    minimum: number,
    maximum: number,
): WaterVector3 {
    const value = structured.get(name);
    if (value === undefined) return [current[0], current[1], current[2]];
    if (!isNumberTriple(value, minimum, maximum)) throw invalid(name, `three finite numbers, each in [${minimum}, ${maximum}]`, value);
    return [value[0], value[1], value[2]];
}

function readWaves(structured: ReadonlyMap<string, PropertyValue>, current: readonly WaterWaveSpec[]): WaterWaveSpec[] {
    const value = structured.get("waves");
    if (value === undefined) return current.map((wave) => ({ ...wave }));
    if (!Array.isArray(value) || value.length > kMaxWaterWaves) throw invalid("waves", `a list of at most ${kMaxWaterWaves} waves`, value);
    return value.map((entry, index) => readWave(entry, `waves[${index}]`));
}

function readWave(entry: unknown, name: string): WaterWaveSpec {
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) throw invalid(name, "an object", entry);
    const record = entry as Record<string, unknown>;
    for (const field of Object.keys(record)) {
        if (!kWaveFieldNames.includes(field))
            throw new Error(`${kPassName}: unknown field '${field}' in ${name} (known: ${kWaveFieldNames.join(", ")})`);
    }
    const number = (field: string, fallback: number | undefined, minimum: number, maximum: number): number => {
        const value = record[field] ?? fallback;
        if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
            throw invalid(`${name}.${field}`, `a finite number in [${minimum}, ${maximum}]`, value);
        }
        return value;
    };
    const direction = record["direction"];
    if (!isNumberTriple(direction, -1, 1) || Math.hypot(...direction) === 0) {
        throw invalid(`${name}.direction`, "three finite numbers in [-1, 1], not all zero", direction);
    }
    const wavelength = number("wavelength", undefined, kMinimumWavelength, kMaximumWavelength);
    return {
        wavelength,
        amplitude: number("amplitude", undefined, 0, kMaximumAmplitude),
        direction: [direction[0], direction[1], direction[2]],
        // Without a speed the wave travels at its deep-water phase speed.
        speed: number("speed", deepWaterSpeed(wavelength), -kMaximumWaveSpeed, kMaximumWaveSpeed),
        steepness: number("steepness", 0, 0, 1),
        phase: number("phase", 0, -kMaximumPhase, kMaximumPhase),
    };
}

function isNumberTriple(value: unknown, minimum: number, maximum: number): value is [number, number, number] {
    return (
        Array.isArray(value) &&
        value.length === 3 &&
        value.every(
            (component) => typeof component === "number" && Number.isFinite(component) && component >= minimum && component <= maximum,
        )
    );
}

function invalid(name: string, expected: string, value: unknown): Error {
    return new Error(`${kPassName}: property '${name}' must be ${expected}, got ${JSON.stringify(value)}`);
}
