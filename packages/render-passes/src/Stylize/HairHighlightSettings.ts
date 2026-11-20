/**
 * Settings of the HairHighlights pass: the two strand-highlight lobes, the secondary lobe's strand sparkle, the optional
 * painted band, and the light the highlight reflects. Kept apart from the pass so property validation, the property
 * form and the light resolution are plain functions (unit-tested without a GPU), as ThinLens.ts is for the camera passes.
 *
 * The lobe model is Kajiya and Kay's strand specular ("Rendering fur with three dimensional textures", SIGGRAPH 1989)
 * with the two shifted lobes of Scheuermann ("Hair Rendering and Shading", GDC 2004); HairHighlights.cs.slang documents
 * the per-pixel formula. Positive shifts move a lobe's band towards the direction the strand axis points.
 */

import type { PropertyValue, Scene } from "@web-falcor/falcor";
import { keyLightDir } from "./StyleCommon.js";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** Three components: a colour or a direction. */
export type HairVector3 = readonly [number, number, number];

/** Where the highlight's light direction comes from. */
export enum HairLightSource {
    /** The scene's first active directional light (StyleCommon.keyLightDir); straight up when the scene has none. */
    SceneKeyLight = 0,
    /** `lightDirection`, a world-space direction towards the light. */
    Explicit = 1,
}

/** How a lobe's strand term becomes the highlight. Values mirror kBandMode* in HairHighlights.cs.slang. */
export enum HairBandMode {
    /** The continuous Kajiya-Kay lobe: a soft, physically shaped sheen. */
    Continuous = 0,
    /** Each lobe thresholded into a flat band with a soft edge, the painted "angel ring" of anime hair. */
    Painted = 1,
}

/** Every property of the pass. */
export interface HairHighlightSettings {
    /** Multiplier of the whole highlight; 0 leaves the image untouched bit for bit. */
    readonly strength: number;
    /** Primary lobe: shift along the normal (added to the material's hairShift), exponent, intensity. */
    readonly primaryShift: number;
    readonly primaryExponent: number;
    readonly primaryIntensity: number;
    /** Secondary lobe, tinted by `secondaryTint`; broader and shifted the other way by default. */
    readonly secondaryShift: number;
    readonly secondaryExponent: number;
    readonly secondaryIntensity: number;
    /** Linear tint of the secondary lobe (the hair colour it picks up by travelling through the strand). */
    readonly secondaryTint: HairVector3;
    /** How much the strand noise breaks up the secondary lobe: 0 = untouched, 1 = noise from 0 to full. */
    readonly sparkle: number;
    /** Noise cells per texture-coordinate unit across the strands. */
    readonly sparkleFrequency: number;
    /** Seed of the strand noise. */
    readonly seed: number;
    readonly bandMode: HairBandMode;
    /** Painted mode: lobe value at the band edge. */
    readonly bandThreshold: number;
    /** Painted mode: width of the soft edge in lobe-value units; 0 is a hard edge. */
    readonly bandSoftness: number;
    readonly lightSource: HairLightSource;
    /** Explicit mode: world-space direction towards the light (normalised on use). */
    readonly lightDirection: HairVector3;
    /** Linear light colour; the light radiance is lightColor * lightIntensity. */
    readonly lightColor: HairVector3;
    readonly lightIntensity: number;
}

/**
 * Defaults: a white primary sheen shifted slightly towards the strand direction and a broader warm secondary lobe
 * shifted the other way, as in Scheuermann's sample (two separated bands read as hair rather than as plastic).
 */
export const kDefaultHairHighlightSettings: HairHighlightSettings = Object.freeze({
    strength: 1,
    primaryShift: 0.1,
    primaryExponent: 80,
    primaryIntensity: 0.6,
    secondaryShift: -0.15,
    secondaryExponent: 16,
    secondaryIntensity: 0.4,
    secondaryTint: [0.8, 0.55, 0.35] as const,
    sparkle: 0.5,
    sparkleFrequency: 48,
    seed: 0,
    bandMode: HairBandMode.Continuous,
    bandThreshold: 0.5,
    bandSoftness: 0.05,
    lightSource: HairLightSource.SceneKeyLight,
    lightDirection: [0, 1, 0] as const,
    lightColor: [1, 1, 1] as const,
    lightIntensity: 1,
});

// A highlight 16x the light radiance already saturates any tone mapper; larger values are typos.
const kMaximumStrength = 16;
const kMaximumIntensity = 16;
// The shift is in units of the normal added to the strand direction; beyond 1 (45 degrees) the band leaves the strand,
// as for the material's hairShift (CharacterStyleBindings.kMaximumHairShift).
const kMaximumShift = 1;
// Exponent 1 is a band as wide as the lit side; 4096 is narrower than a pixel on any realistic hair curvature.
const kMinimumExponent = 1;
const kMaximumExponent = 4096;
// Linear colours above 64 only appear as deliberate emissive values; the cap rejects 255-based colours.
const kMaximumColor = 64;
// 65504 is the largest half-float value, the range of HDR light intensities in the other passes.
const kMaximumLightIntensity = 65504;
// One noise cell per texture unit is a single stripe; 4096 cells is finer than texture coordinates resolve on hair cards.
const kMinimumSparkleFrequency = 1;
const kMaximumSparkleFrequency = 4096;
// The seed is hashed as a 32-bit unsigned integer; JSON-safe up to 2^31 - 1 in every script host.
const kMaximumSeed = 0x7fffffff;
// A direction shorter than this cannot be normalised reliably in float32.
const kMinimumDirectionLength = 1e-6;

/** Validates one property update against `current`; throws on the first invalid value and changes nothing. */
export function readHairHighlightSettings(reader: PropertyReader, current: HairHighlightSettings): HairHighlightSettings {
    return {
        strength: reader.number("strength", current.strength, 0, kMaximumStrength),
        primaryShift: reader.number("primaryShift", current.primaryShift, -kMaximumShift, kMaximumShift),
        primaryExponent: reader.number("primaryExponent", current.primaryExponent, kMinimumExponent, kMaximumExponent),
        primaryIntensity: reader.number("primaryIntensity", current.primaryIntensity, 0, kMaximumIntensity),
        secondaryShift: reader.number("secondaryShift", current.secondaryShift, -kMaximumShift, kMaximumShift),
        secondaryExponent: reader.number("secondaryExponent", current.secondaryExponent, kMinimumExponent, kMaximumExponent),
        secondaryIntensity: reader.number("secondaryIntensity", current.secondaryIntensity, 0, kMaximumIntensity),
        secondaryTint: reader.structured("secondaryTint", current.secondaryTint, parseColor),
        sparkle: reader.number("sparkle", current.sparkle, 0, 1),
        sparkleFrequency: reader.number("sparkleFrequency", current.sparkleFrequency, kMinimumSparkleFrequency, kMaximumSparkleFrequency),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        bandMode: reader.enumeration("bandMode", current.bandMode, HairBandMode),
        bandThreshold: reader.number("bandThreshold", current.bandThreshold, 0, 1),
        bandSoftness: reader.number("bandSoftness", current.bandSoftness, 0, 1),
        lightSource: reader.enumeration("lightSource", current.lightSource, HairLightSource),
        lightDirection: reader.structured("lightDirection", current.lightDirection, parseDirection),
        lightColor: reader.structured("lightColor", current.lightColor, parseColor),
        lightIntensity: reader.number("lightIntensity", current.lightIntensity, 0, kMaximumLightIntensity),
    };
}

/** The property form of `settings`, enums by name; feeding it back to readHairHighlightSettings is a no-op. */
export function hairHighlightProperties(settings: HairHighlightSettings): Record<string, PropertyValue> {
    return {
        strength: settings.strength,
        primaryShift: settings.primaryShift,
        primaryExponent: settings.primaryExponent,
        primaryIntensity: settings.primaryIntensity,
        secondaryShift: settings.secondaryShift,
        secondaryExponent: settings.secondaryExponent,
        secondaryIntensity: settings.secondaryIntensity,
        secondaryTint: [...settings.secondaryTint],
        sparkle: settings.sparkle,
        sparkleFrequency: settings.sparkleFrequency,
        seed: settings.seed,
        bandMode: HairBandMode[settings.bandMode]!,
        bandThreshold: settings.bandThreshold,
        bandSoftness: settings.bandSoftness,
        lightSource: HairLightSource[settings.lightSource]!,
        lightDirection: [...settings.lightDirection],
        lightColor: [...settings.lightColor],
        lightIntensity: settings.lightIntensity,
    };
}

/** The light a frame's highlight reflects. */
export interface ResolvedHairLight {
    /** Unit world-space direction towards the light. */
    readonly direction: HairVector3;
    /** lightColor * lightIntensity. */
    readonly radiance: HairVector3;
}

/** The light in effect for `scene` (null: no scene, so the scene key light falls back to straight up). */
export function resolveHairLight(scene: Scene | null, settings: HairHighlightSettings): ResolvedHairLight {
    const direction =
        settings.lightSource === HairLightSource.Explicit ? normalize(settings.lightDirection) : keyLightDir(scene, undefined);
    const [red, green, blue] = settings.lightColor;
    return {
        direction,
        radiance: [red * settings.lightIntensity, green * settings.lightIntensity, blue * settings.lightIntensity],
    };
}

/** Three finite numbers in [0, kMaximumColor]. */
function parseColor(value: unknown): HairVector3 {
    const components = parseVector3(value);
    if (components.some((component) => component < 0 || component > kMaximumColor)) {
        throw new Error(`each component must be in [0, ${kMaximumColor}], got ${JSON.stringify(value)}`);
    }
    return components;
}

/** Three finite numbers forming a direction of non-zero length (kept as given; normalised on use). */
function parseDirection(value: unknown): HairVector3 {
    const components = parseVector3(value);
    if (Math.hypot(...components) < kMinimumDirectionLength) throw new Error(`must have a non-zero length, got ${JSON.stringify(value)}`);
    return components;
}

function parseVector3(value: unknown): HairVector3 {
    const valid =
        Array.isArray(value) &&
        value.length === 3 &&
        value.every((component) => typeof component === "number" && Number.isFinite(component));
    if (!valid) throw new Error(`must be three finite numbers, got ${JSON.stringify(value)}`);
    return [value[0] as number, value[1] as number, value[2] as number];
}

function normalize(vector: HairVector3): HairVector3 {
    const length = Math.hypot(...vector);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}
