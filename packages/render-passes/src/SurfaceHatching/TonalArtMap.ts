/**
 * TonalArtMap: CPU reference of the procedural tonal art map of D04 SurfaceTonalHatching (TonalArtMap.slang mirrors
 * it line for line). The idea follows Praun et al. 2001, "Real-Time Hatching": a ladder of tone levels whose stroke
 * sets are nested (every level keeps all strokes of the lighter one and adds more), blended between the two levels
 * that bracket the tone. Here the levels are generated procedurally in UV space instead of being stored as textures:
 *
 * - Strokes are rows of a stripe lattice in a rotated UV coordinate. For a direction at `angle` (degrees in UV space)
 *   the across-stroke coordinate is t = dot(uv, (-sin, cos)) and the along-stroke coordinate s = dot(uv, (cos, sin)).
 *   Row j of octave o lies at t = (j + offset_j) / 2^o. Strokes depend on the texture coordinate only, so they move
 *   with the surface (also on skinned meshes, where the per-triangle tangent is not continuous but the UV map is).
 * - Nesting: every row has a fixed rank in [0, 1), the van der Corput radical inverse of (j mod 8). A level activates
 *   the rows whose rank is below its primary (or cross) fraction; the fractions grow with the level, so a darker level
 *   inks a superset of a lighter one. Low ranks are spread evenly, so sparse levels stay evenly spaced.
 * - Levels: level 0 is blank paper; levels 1 .. levelCount - 1 add primary rows; from level 2 on, cross rows at
 *   `crossAngle` are added too (tamLevelFractions).
 * - Screen-constant width: the octave is chosen per pixel and per direction from the UV footprint (how far t moves per
 *   pixel), so that neighbouring rows of a full level are about `strokeSpacing` pixels apart. The continuous octave is
 *   split into the two integer octaves around it and their ink is blended linearly, so octaves fade instead of popping.
 *   Strokes are `lineWidth` pixels wide, box-filtered over one pixel.
 * - Irregularity (seeded, WebFalcor SeededNoise): per row a small offset across the stroke and a phase along it; each
 *   row is cut into segments of kSegmentLength rows, each ending in a gap of seeded length and with a seeded width.
 *   At irregularity 0 the pattern is regular and the seed has no effect.
 *
 * The functions run in float64, so they predict the shader to float32 rounding, not bit for bit (rows whose rank or
 * floor() lands exactly on a boundary may differ).
 */

import { seededHash, seededUniform } from "@web-falcor/falcor";

/** Two-component value in UV units (a texture coordinate or its change per pixel). */
export type HatchingUv = readonly [number, number];
/** Linear RGB colour. */
export type HatchingColor = readonly [number, number, number];

/** How luminance becomes tone. Values mirror kToneCurve* in TonalArtMap.slang. */
export enum HatchingToneCurve {
    /** tone = clamp(x, 0, 1): for inputs already in [0, 1]. */
    Linear = 0,
    /** tone = x / (1 + x): compresses HDR highlights, never reaches white. */
    Reinhard = 1,
    /** tone = sRGB encoding of clamp(x, 0, 1): perceptual spacing of the levels for linear lit colour. */
    Srgb = 2,
}

/** Tone controls: luminance x 2^exposure through the curve, then contrast around mid grey. */
export interface HatchingToneSettings {
    readonly toneCurve: HatchingToneCurve;
    /** Exposure in EV applied to the luminance before the curve. */
    readonly exposure: number;
    /** Contrast around tone 0.5 (1 = unchanged). */
    readonly contrast: number;
}

/** Stroke controls of the tonal art map. */
export interface HatchingStrokeSettings {
    /** Number of tone levels including blank paper (level 0). */
    readonly levelCount: number;
    /** Primary stroke direction in UV space, degrees counter-clockwise from +u. */
    readonly angle: number;
    /** Cross-hatching direction in UV space, degrees counter-clockwise from +u. */
    readonly crossAngle: number;
    /** Screen distance in pixels between neighbouring rows of a full level, at an integer octave. */
    readonly strokeSpacing: number;
    /** Stroke width in pixels. */
    readonly lineWidth: number;
    /** 0 = regular rows; 1 = the largest offsets, gaps and width variation. */
    readonly irregularity: number;
    /** Seed of the irregularity (uint32). */
    readonly seed: number;
}

/** Change of the texture coordinate per pixel along x and y; [0, 0] for an axis without a usable neighbour. */
export interface HatchingFootprint {
    readonly dx: HatchingUv;
    readonly dy: HatchingUv;
}

/** Share of primary and cross rows a level inks (each in [0, 1]). */
export interface TamLevelFractions {
    readonly primary: number;
    readonly cross: number;
}

/** Ink of one pixel and the continuous octave of its primary direction. */
export interface HatchingInkSample {
    /** Ink coverage in [0, 1]. */
    readonly ink: number;
    /** Continuous octave of the primary rows (clamped to the octave range). */
    readonly primaryOctave: number;
}

/** Rec. 709 luminance weights (linear RGB). Mirrors kLuminanceWeights in TonalArtMap.slang. */
export const kHatchingLuminanceWeights: HatchingColor = [0.2126, 0.7152, 0.0722];
/** Rows per rank period; ranks are the 3-bit van der Corput sequence. Mirrors kRankPeriodBits in TonalArtMap.slang. */
export const kRankPeriodBits = 3;
/**
 * Octave range: 2^-8 to 2^16 rows per UV unit. Above 2^16 rows the float32 row coordinate t * 2^o of UVs around 1
 * keeps less than 1/100 of a row of precision; below 2^-8 a row is 256 UV units apart, far beyond any UV layout.
 * Mirrors TonalArtMap.slang.
 */
export const kMinimumOctave = -8;
export const kMaximumOctave = 16;
/** Rows a stroke may sit from the evaluated pixel's nearest row: rows j0 - 2 .. j0 + 2 are visited (see lineWidth limit). */
export const kRowSearchRadius = 2;
/** Length of a stroke segment along the stroke, in row spacings (about 60 px at the default 6 px spacing). */
export const kSegmentLength = 10;
/** Largest gap at the end of a segment, in row spacings, at irregularity 1. */
export const kMaximumGapLength = 3;
/** Largest relative width reduction of a segment at irregularity 1. */
export const kMaximumWidthJitter = 0.35;
/** Largest row offset across the stroke, in row spacings, at irregularity 1 (keeps every row inside its slot). */
export const kMaximumRowOffset = 0.2;

// Hash streams (SeededNoise stream argument). Row keys use kRowStreamBase + direction * kOctaveStreams + octave index.
const kRowStreamBase = 0x100;
const kOctaveStreams = 32;
const kPhaseStream = 1;
const kOffsetStream = 2;
const kSegmentStream = 3;
const kGapStream = 4;
const kWidthStream = 5;
const kRadiansPerDegree = Math.PI / 180;

/** Darkness in [0, 1] (1 - tone) of a linear colour. Mirrors hatchingDarkness() in TonalArtMap.slang. */
export function hatchingDarkness(color: HatchingColor, tone: HatchingToneSettings): number {
    const luminance =
        color[0] * kHatchingLuminanceWeights[0] + color[1] * kHatchingLuminanceWeights[1] + color[2] * kHatchingLuminanceWeights[2];
    const exposed = Math.max(luminance, 0) * Math.pow(2, tone.exposure);
    const curved = applyToneCurve(exposed, tone.toneCurve);
    const contrasted = clampUnit((curved - 0.5) * tone.contrast + 0.5);
    return 1 - contrasted;
}

/** The tone curve on an exposed, non-negative luminance. */
export function applyToneCurve(exposed: number, curve: HatchingToneCurve): number {
    switch (curve) {
        case HatchingToneCurve.Linear:
            return clampUnit(exposed);
        case HatchingToneCurve.Reinhard:
            return exposed / (1 + exposed);
        case HatchingToneCurve.Srgb: {
            const clamped = clampUnit(exposed);
            // IEC 61966-2-1 sRGB encoding.
            return clamped <= 0.0031308 ? 12.92 * clamped : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
        }
    }
}

/**
 * Row fractions of level `level` (0 .. levelCount - 1). Primary rows fill up over the first half of the levels;
 * cross rows start at level 2 and fill up at the darkest level. Both grow with the level, which makes the stroke sets
 * nested. Mirrors tamLevelFractions() in TonalArtMap.slang.
 */
export function tamLevelFractions(level: number, levelCount: number): TamLevelFractions {
    if (level <= 0) return { primary: 0, cross: 0 };
    const primaryLevels = Math.ceil((levelCount - 1) / 2);
    const primary = Math.min(1, level / primaryLevels);
    const cross = level >= 2 ? (level - 1) / (levelCount - 2) : 0;
    return { primary, cross };
}

/** Rank of row j in [0, 1): the van der Corput radical inverse of (j mod 8). Mirrors hatchRowRank() in the shader. */
export function hatchRowRank(row: number): number {
    const period = 1 << kRankPeriodBits;
    let index = ((row % period) + period) % period;
    let reversed = 0;
    for (let bit = 0; bit < kRankPeriodBits; bit++) {
        reversed = (reversed << 1) | (index & 1);
        index >>= 1;
    }
    return reversed / period;
}

/**
 * The UV change per pixel along one screen axis: the forward or the backward difference, whichever is shorter (so a
 * UV seam or silhouette on one side does not inflate the footprint); null when neither neighbour is usable.
 * Mirrors selectUvDifference() in SurfaceTonalHatching.cs.slang.
 */
export function selectUvDifference(center: HatchingUv, forward: HatchingUv | null, backward: HatchingUv | null): HatchingUv | null {
    const forwardDifference: HatchingUv | null = forward ? [forward[0] - center[0], forward[1] - center[1]] : null;
    const backwardDifference: HatchingUv | null = backward ? [center[0] - backward[0], center[1] - backward[1]] : null;
    if (forwardDifference && backwardDifference) {
        return squaredLength(backwardDifference) < squaredLength(forwardDifference) ? backwardDifference : forwardDifference;
    }
    return forwardDifference ?? backwardDifference;
}

/** Ink of a pixel at texture coordinate `uv` with darkness `darkness`. Mirrors hatchingInk() in TonalArtMap.slang. */
export function hatchingInk(
    uv: HatchingUv,
    footprint: HatchingFootprint,
    darkness: number,
    strokes: HatchingStrokeSettings,
): HatchingInkSample {
    const scaled = clampUnit(darkness) * (strokes.levelCount - 1);
    const lowerLevel = Math.min(Math.floor(scaled), strokes.levelCount - 2);
    const blend = scaled - lowerLevel;
    const lower = tamLevelFractions(lowerLevel, strokes.levelCount);
    const upper = tamLevelFractions(lowerLevel + 1, strokes.levelCount);
    const primary = directionInk(uv, footprint, 0, strokes.angle, lower.primary, upper.primary, strokes);
    const cross = directionInk(uv, footprint, 1, strokes.crossAngle, lower.cross, upper.cross, strokes);
    const lowerInk = unionInk(primary.lower, cross.lower);
    const upperInk = unionInk(primary.upper, cross.upper);
    return { ink: lowerInk + (upperInk - lowerInk) * blend, primaryOctave: primary.octave };
}

/** Ink of tone level `level` alone (no blending between levels); a darker level never inks less at any point. */
export function tamLevelInk(uv: HatchingUv, footprint: HatchingFootprint, level: number, strokes: HatchingStrokeSettings): number {
    const fractions = tamLevelFractions(level, strokes.levelCount);
    const primary = directionInk(uv, footprint, 0, strokes.angle, fractions.primary, fractions.primary, strokes);
    const cross = directionInk(uv, footprint, 1, strokes.crossAngle, fractions.cross, fractions.cross, strokes);
    return unionInk(primary.upper, cross.upper);
}

/**
 * Mean ink of level `level` over a `samplesPerAxis`^2 grid of the UV square [0, 4)^2, for an isotropic footprint
 * that puts both directions exactly on octave 4 (rows exactly strokeSpacing pixels apart): the coverage the level
 * aims at, independent of any mesh or camera.
 */
export function tamLevelCoverage(level: number, strokes: HatchingStrokeSettings, samplesPerAxis = 256): number {
    const kReferenceOctave = 4;
    const uvPerPixel = 1 / (strokes.strokeSpacing * Math.pow(2, kReferenceOctave));
    const footprint: HatchingFootprint = { dx: [uvPerPixel, 0], dy: [0, uvPerPixel] };
    const kExtent = 4;
    let total = 0;
    for (let y = 0; y < samplesPerAxis; y++) {
        for (let x = 0; x < samplesPerAxis; x++) {
            const uv: HatchingUv = [((x + 0.5) / samplesPerAxis) * kExtent, ((y + 0.5) / samplesPerAxis) * kExtent];
            total += tamLevelInk(uv, footprint, level, strokes);
        }
    }
    return total / (samplesPerAxis * samplesPerAxis);
}

/**
 * Coverage a level would have with regular rows (irregularity 0) and independent directions: the inked share of
 * primary rows times lineWidth / strokeSpacing, the same for cross rows, combined as a union.
 */
export function tamLevelNominalCoverage(level: number, strokes: HatchingStrokeSettings): number {
    const fractions = tamLevelFractions(level, strokes.levelCount);
    const widthShare = strokes.lineWidth / strokes.strokeSpacing;
    const activeShare = (fraction: number): number => {
        const period = 1 << kRankPeriodBits;
        let active = 0;
        for (let row = 0; row < period; row++) if (hatchRowRank(row) < fraction) active++;
        return active / period;
    };
    return unionInk(activeShare(fractions.primary) * widthShare, activeShare(fractions.cross) * widthShare);
}

/** Ink of the lower and upper level of one stroke direction, blended between the two octaves around the footprint. */
function directionInk(
    uv: HatchingUv,
    footprint: HatchingFootprint,
    direction: number,
    angleDegrees: number,
    lowerFraction: number,
    upperFraction: number,
    strokes: HatchingStrokeSettings,
): { lower: number; upper: number; octave: number } {
    const angle = angleDegrees * kRadiansPerDegree;
    const along: HatchingUv = [Math.cos(angle), Math.sin(angle)];
    const across: HatchingUv = [-Math.sin(angle), Math.cos(angle)];
    const acrossPerPixel = Math.hypot(dot(footprint.dx, across), dot(footprint.dy, across));
    const alongPerPixel = Math.hypot(dot(footprint.dx, along), dot(footprint.dy, along));
    if (!(acrossPerPixel > 0) || upperFraction <= 0) return { lower: 0, upper: 0, octave: kMaximumOctave };
    const octave = clamp(Math.log2(1 / (strokes.strokeSpacing * acrossPerPixel)), kMinimumOctave, kMaximumOctave);
    const coarse = Math.floor(octave);
    const fineWeight = octave - coarse;
    const t = dot(uv, across);
    const s = dot(uv, along);
    const coarseInk = octaveInk(t, s, coarse, acrossPerPixel, alongPerPixel, direction, lowerFraction, upperFraction, strokes);
    if (fineWeight <= 0) return { ...coarseInk, octave };
    const fineInk = octaveInk(t, s, coarse + 1, acrossPerPixel, alongPerPixel, direction, lowerFraction, upperFraction, strokes);
    return {
        lower: coarseInk.lower + (fineInk.lower - coarseInk.lower) * fineWeight,
        upper: coarseInk.upper + (fineInk.upper - coarseInk.upper) * fineWeight,
        octave,
    };
}

/** Ink of the rows of one octave around (t, s): the strongest active row for the lower and for the upper level. */
function octaveInk(
    t: number,
    s: number,
    octave: number,
    acrossPerPixel: number,
    alongPerPixel: number,
    direction: number,
    lowerFraction: number,
    upperFraction: number,
    strokes: HatchingStrokeSettings,
): { lower: number; upper: number } {
    const rowsPerUv = Math.pow(2, octave);
    const rowCoordinate = t * rowsPerUv;
    const alongRows = s * rowsPerUv;
    const pixelsPerRow = 1 / (rowsPerUv * acrossPerPixel);
    // Half a pixel along the stroke, in row spacings: the box filter of the gap ends.
    const halfPixelAlong = 0.5 * rowsPerUv * alongPerPixel;
    const nearestRow = Math.floor(rowCoordinate + 0.5);
    const rowStream = kRowStreamBase + direction * kOctaveStreams + (octave - kMinimumOctave);
    let lower = 0;
    let upper = 0;
    for (let row = nearestRow - kRowSearchRadius; row <= nearestRow + kRowSearchRadius; row++) {
        const rank = hatchRowRank(row);
        if (!(rank < upperFraction)) continue;
        const rowKey = seededHash(strokes.seed, row >>> 0, rowStream);
        const offset = (seededUniform(rowKey, 0, kOffsetStream) - 0.5) * 2 * kMaximumRowOffset * strokes.irregularity;
        const phase = seededUniform(rowKey, 0, kPhaseStream);
        const segmentCoordinate = alongRows / kSegmentLength + phase;
        const segment = Math.floor(segmentCoordinate);
        const alongSegment = (segmentCoordinate - segment) * kSegmentLength;
        const segmentKey = seededHash(rowKey, segment >>> 0, kSegmentStream);
        const gapLength = seededUniform(segmentKey, 0, kGapStream) * kMaximumGapLength * strokes.irregularity;
        const widthFactor = 1 - seededUniform(segmentKey, 0, kWidthStream) * kMaximumWidthJitter * strokes.irregularity;

        const distancePixels = Math.abs(rowCoordinate - (row + offset)) * pixelsPerRow;
        const halfWidthPixels = 0.5 * strokes.lineWidth * widthFactor;
        const acrossCoverage = clampUnit(halfWidthPixels - distancePixels + 0.5);
        const gapCoverage = gapShare(alongSegment, gapLength, halfPixelAlong);
        const value = acrossCoverage * (1 - gapCoverage);
        upper = Math.max(upper, value);
        if (rank < lowerFraction) lower = Math.max(lower, value);
    }
    return { lower, upper };
}

/**
 * Share of the pixel footprint [p - h, p + h] along the stroke that falls into the gap [L - gap, L] at the end of the
 * segment (L = kSegmentLength); a hard test when the footprint has no extent.
 */
function gapShare(alongSegment: number, gapLength: number, halfPixel: number): number {
    if (!(gapLength > 0)) return 0;
    const gapStart = kSegmentLength - gapLength;
    if (!(halfPixel > 0)) return alongSegment >= gapStart ? 1 : 0;
    const overlap = Math.min(alongSegment + halfPixel, kSegmentLength) - Math.max(alongSegment - halfPixel, gapStart);
    return clampUnit(overlap / (2 * halfPixel));
}

/** Union of two ink coverages treated as independent within the pixel. */
function unionInk(a: number, b: number): number {
    return 1 - (1 - a) * (1 - b);
}

function dot(a: HatchingUv, b: HatchingUv): number {
    return a[0] * b[0] + a[1] * b[1];
}

function squaredLength(a: HatchingUv): number {
    return dot(a, a);
}

function clamp(value: number, minimum: number, maximum: number): number {
    return Math.min(Math.max(value, minimum), maximum);
}

function clampUnit(value: number): number {
    return clamp(value, 0, 1);
}
