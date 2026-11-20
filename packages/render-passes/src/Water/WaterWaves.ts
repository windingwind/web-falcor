/**
 * Wave model of WaterSurface: a sum of directional Gerstner waves on a horizontal plane, the seeded wind-driven wave-set
 * generator, and the CPU form of the height and normal the shader evaluates (WaterWaves.slang mirrors waterWaveHeight
 * and waterWaveNormal). The plane basis is Ripples' (ripplesBasis), so ripple slopes and wave directions share one
 * planar frame.
 *
 * Wave i, with planar unit direction D, wavenumber k = 2 pi / wavelength, amplitude A, phase speed c, phase phi and
 * Gerstner steepness Q, has the phase theta = k (D . q - c t) + phi at planar position q and time t. Following Gerstner
 * waves as presented by Finch (GPU Gems, 2004, ch. 1):
 *     height h(q, t) = sum A sin(theta)
 *     normal N(q, t) = normalize(up (1 - sum Q k A sin(theta)) - sum k A cos(theta) (D.x t1 + D.y t2)).
 * With Q = 0 a wave is a plain sine wave and N is the exact normal of the height field. Q > 0 sharpens crests in the
 * shading; the horizontal Gerstner displacement Q A D cos(theta) itself is not traced (see docs/water-surface.md).
 */

import { seededUniform } from "@web-falcor/falcor";
import { ripplesBasis } from "./Ripples.js";

/** Three-component world vector (direction, position or linear RGB colour). */
export type WaterVector3 = [number, number, number];

/** Two-component planar vector in the (tangent, bitangent) basis of the water plane. */
export type WaterPlanarVector = [number, number];

/** Most waves one surface sums; mirrors kMaxWaterWaves in WaterWaves.slang. */
export const kMaxWaterWaves = 8;

// Standard gravity (m/s^2), for deep-water dispersion and the wind spectrum.
const kGravity = 9.81;
// Pierson-Moskowitz (1964): S(w) ~ exp(-0.74 (g / (U w))^4) peaks at w_p = (4 x 0.74 / 5)^(1/4) g / U = 0.877 g / U.
const kPiersonMoskowitzPeakFactor = 0.877;
// Cox & Munk (1954), clean sea surface: mean square slope = 0.003 + 0.00512 U (U in m/s).
const kCoxMunkSlopeOffset = 0.003;
const kCoxMunkSlopePerWindSpeed = 0.00512;
// Generated wavelengths spread over three octaves below the spectral peak: shorter waves add detail without
// replacing the dominant swell. A stylisation choice, not a measured spectrum shape.
const kWindOctaveSpan = 3;
// Generated directions spread uniformly over +-45 degrees around the wind, a common cos^2-like spreading width.
const kWindDirectionalSpread = Math.PI / 2;
// H09 streams of the generator: each wave property gets its own independent sequence.
const kWavelengthStream = 0;
const kDirectionStream = 1;
const kPhaseStream = 2;

/** One wave as authored (property `waves`), in world units and seconds. */
export interface WaterWaveSpec {
    /** Crest-to-crest distance, world units. */
    readonly wavelength: number;
    /** Crest height above the mean level, world units. */
    readonly amplitude: number;
    /** World direction of travel; projected onto the plane. */
    readonly direction: WaterVector3;
    /** Phase speed along `direction`, world units per second (negative = against it). */
    readonly speed: number;
    /** Gerstner steepness Q in [0, 1]; 0 = sine wave. */
    readonly steepness: number;
    /** Phase offset, radians. */
    readonly phase: number;
}

/** A wave resolved for evaluation: planar unit direction and wavenumber, amplitude already scaled. */
export interface WaterWave {
    readonly direction: WaterPlanarVector;
    readonly wavenumber: number;
    readonly amplitude: number;
    readonly speed: number;
    readonly steepness: number;
    readonly phase: number;
}

/** Inputs of the wind-driven wave-set generator. */
export interface WaterWindSettings {
    /** Wind speed, m/s (scene units are taken as metres). */
    readonly windSpeed: number;
    /** World direction the wind blows towards; projected onto the plane. */
    readonly windDirection: WaterVector3;
    /** Number of waves, 1 to kMaxWaterWaves. */
    readonly waveCount: number;
    /** H09 seed (uint32) of wavelength jitter, direction spread and phases. */
    readonly seed: number;
    /** Gerstner steepness of every generated wave, [0, 1]. */
    readonly choppiness: number;
}

/** Orthonormal frame of the water plane: `up` and the planar axes (identical to Ripples' basis for the same up axis). */
export interface WaterPlaneBasis {
    readonly up: WaterVector3;
    readonly tangent: WaterVector3;
    readonly bitangent: WaterVector3;
}

/** Height and unit normal of the surface at one planar position and time. */
export interface WaterWaveSample {
    readonly height: number;
    readonly normal: WaterVector3;
}

/** The plane frame for an up axis: Ripples' basis, so Ripples.height slopes (along t1, t2) apply directly. */
export function waterPlaneBasis(upAxis: WaterVector3): WaterPlaneBasis {
    const basis = ripplesBasis(upAxis);
    return { up: toVector3(basis.up), tangent: toVector3(basis.t1), bitangent: toVector3(basis.t2) };
}

/** Planar coordinates (along tangent, bitangent) of a world position or direction. */
export function toPlanar(basis: WaterPlaneBasis, vector: WaterVector3): WaterPlanarVector {
    return [dot(vector, basis.tangent), dot(vector, basis.bitangent)];
}

/** Planar unit direction of a world direction, or null when it is (nearly) parallel to the up axis. */
export function planarDirection(basis: WaterPlaneBasis, direction: WaterVector3): WaterPlanarVector | null {
    const [x, y] = toPlanar(basis, direction);
    const length = Math.hypot(x, y);
    // Below 1e-6 of the input's length the projection is numerically meaningless.
    if (!(length > 1e-6 * Math.hypot(...direction))) return null;
    return [x / length, y / length];
}

/** Deep-water phase speed of a wavelength: c = sqrt(g / k). */
export function deepWaterSpeed(wavelength: number): number {
    return Math.sqrt((kGravity * wavelength) / (2 * Math.PI));
}

/** Peak wavelength of a fully developed Pierson-Moskowitz sea: lambda_p = 2 pi g / w_p^2. */
export function peakWavelength(windSpeed: number): number {
    const peakFrequency = (kPiersonMoskowitzPeakFactor * kGravity) / windSpeed;
    return (2 * Math.PI * kGravity) / (peakFrequency * peakFrequency);
}

/**
 * A deterministic wave set for a wind (a pure function of the settings; H09 seededUniform draws).
 *  - wavelength i = lambda_p x 2^(-3 (i + u) / n): stratified over the three octaves below the Pierson-Moskowitz peak;
 *  - direction i = wind direction turned by (u - 1/2) x 90 degrees about the up axis;
 *  - amplitude: every wave gets slope k A = s sqrt(2 / n), so the set's mean square slope n (k A)^2 / 2 equals the
 *    Cox-Munk value s^2 = 0.003 + 0.00512 U;
 *  - speed: deep-water dispersion; phase 2 pi u; steepness = choppiness.
 * Directions are returned in world space (in the plane), so the set can be fed back as explicit `waves`.
 */
export function generateWindWaves(basis: WaterPlaneBasis, wind: WaterWindSettings): WaterWaveSpec[] {
    const windPlanar = planarDirection(basis, wind.windDirection);
    if (!windPlanar) throw new Error("WaterSurface: windDirection must not be parallel to upAxis");
    const meanSquareSlope = kCoxMunkSlopeOffset + kCoxMunkSlopePerWindSpeed * wind.windSpeed;
    const slopePerWave = Math.sqrt((2 * meanSquareSlope) / wind.waveCount);
    const peak = peakWavelength(wind.windSpeed);
    const waves: WaterWaveSpec[] = [];
    for (let index = 0; index < wind.waveCount; index++) {
        const wavelengthJitter = seededUniform(wind.seed, index, kWavelengthStream);
        const wavelength = peak * Math.pow(2, (-kWindOctaveSpan * (index + wavelengthJitter)) / wind.waveCount);
        const turn = (seededUniform(wind.seed, index, kDirectionStream) - 0.5) * kWindDirectionalSpread;
        const planar: WaterPlanarVector = [
            windPlanar[0] * Math.cos(turn) - windPlanar[1] * Math.sin(turn),
            windPlanar[0] * Math.sin(turn) + windPlanar[1] * Math.cos(turn),
        ];
        waves.push({
            wavelength,
            amplitude: (slopePerWave * wavelength) / (2 * Math.PI),
            direction: fromPlanar(basis, planar),
            speed: deepWaterSpeed(wavelength),
            steepness: wind.choppiness,
            phase: 2 * Math.PI * seededUniform(wind.seed, index, kPhaseStream),
        });
    }
    return waves;
}

/** Resolves authored waves for evaluation: planar unit directions, wavenumbers, amplitudes x amplitudeScale. */
export function resolveWaterWaves(basis: WaterPlaneBasis, specs: readonly WaterWaveSpec[], amplitudeScale: number): WaterWave[] {
    return specs.map((spec, index) => {
        const direction = planarDirection(basis, spec.direction);
        if (!direction) throw new Error(`WaterSurface: waves[${index}].direction must not be parallel to upAxis`);
        return {
            direction,
            wavenumber: (2 * Math.PI) / spec.wavelength,
            amplitude: spec.amplitude * amplitudeScale,
            speed: spec.speed,
            steepness: spec.steepness,
            phase: spec.phase,
        };
    });
}

/**
 * Sum of Q k A over the waves: the Gerstner surface folds over (crests loop) where the steepness term exceeds 1, so
 * the pass rejects wave sets whose worst case is above 1.
 */
export function waveFoldOver(waves: readonly WaterWave[]): number {
    return waves.reduce((total, wave) => total + wave.steepness * wave.wavenumber * wave.amplitude, 0);
}

/** Phase theta = k (D . q - c t) + phi of one wave. */
export function wavePhase(wave: WaterWave, planar: WaterPlanarVector, time: number): number {
    const along = wave.direction[0] * planar[0] + wave.direction[1] * planar[1];
    return wave.wavenumber * (along - wave.speed * time) + wave.phase;
}

/** Height and normal at a planar position and time (the CPU form of evaluateWaterWaves in WaterWaves.slang). */
export function evaluateWaterWaves(
    basis: WaterPlaneBasis,
    waves: readonly WaterWave[],
    planar: WaterPlanarVector,
    time: number,
): WaterWaveSample {
    let height = 0;
    let upTerm = 1;
    let slopeTangent = 0;
    let slopeBitangent = 0;
    for (const wave of waves) {
        const theta = wavePhase(wave, planar, time);
        const slope = wave.wavenumber * wave.amplitude;
        height += wave.amplitude * Math.sin(theta);
        upTerm -= wave.steepness * slope * Math.sin(theta);
        slopeTangent += slope * Math.cos(theta) * wave.direction[0];
        slopeBitangent += slope * Math.cos(theta) * wave.direction[1];
    }
    const normal = [0, 1, 2].map(
        (axis) => basis.up[axis]! * upTerm - basis.tangent[axis]! * slopeTangent - basis.bitangent[axis]! * slopeBitangent,
    );
    return { height, normal: normalize(toVector3(normal)) };
}

/** Schlick's normal-incidence reflectance of an interface from air (n = 1) into a medium of index `ior`. */
export function normalIncidenceReflectance(ior: number): number {
    const ratio = (ior - 1) / (ior + 1);
    return ratio * ratio;
}

/** Schlick's approximation: F = F0 + (1 - F0) (1 - cos)^5, cos = cosine between the normal and the view direction. */
export function schlickFresnel(reflectanceAtNormal: number, cosine: number): number {
    const clamped = Math.min(Math.max(cosine, 0), 1);
    return reflectanceAtNormal + (1 - reflectanceAtNormal) * Math.pow(1 - clamped, 5);
}

function fromPlanar(basis: WaterPlaneBasis, planar: WaterPlanarVector): WaterVector3 {
    return toVector3([0, 1, 2].map((axis) => basis.tangent[axis]! * planar[0] + basis.bitangent[axis]! * planar[1]));
}

function dot(a: WaterVector3, b: WaterVector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function normalize(vector: WaterVector3): WaterVector3 {
    const length = Math.hypot(...vector);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function toVector3(values: readonly number[]): WaterVector3 {
    return [values[0]!, values[1]!, values[2]!];
}
