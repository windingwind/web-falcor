/**
 * TonalArtMap: the procedural tonal art map of D04 SurfaceTonalHatching. Mirrors TonalArtMap.ts, which documents the
 * construction (nested stroke rows in rotated UV, levels, octave choice from the UV footprint, seeded irregularity)
 * and serves as the CPU reference. Idea after Praun et al. 2001, "Real-Time Hatching"; the strokes are generated
 * here, no texture is read.
 *
 * Use: `import RenderPasses.SurfaceHatching.TonalArtMap;`, fill a HatchingStrokeParams and call
 * hatchingInk(uv, uvPerPixelX, uvPerPixelY, darkness, strokes). Pure functions: no state, no time input.
 */
import WebFalcor.SeededNoise;

/** Tone curves. Values mirror HatchingToneCurve in TonalArtMap.ts. */
static const uint kToneCurveLinear = 0;
static const uint kToneCurveReinhard = 1;
static const uint kToneCurveSrgb = 2;

/** Rec. 709 luminance weights (linear RGB). */
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);
/** Rows per rank period is 2^kRankPeriodBits; ranks are the 3-bit van der Corput sequence. */
static const uint kRankPeriodBits = 3;
/** Octave range, 2^-8 .. 2^16 rows per UV unit; see kMinimumOctave in TonalArtMap.ts for the float32 reasoning. */
static const int kMinimumOctave = -8;
static const int kMaximumOctave = 16;
/** Rows j0 - 2 .. j0 + 2 around the nearest row are visited; enough for lineWidth <= strokeSpacing (see the pass). */
static const int kRowSearchRadius = 2;
/** Segment length along the stroke, in row spacings. */
static const float kSegmentLength = 10.f;
/** Largest end-of-segment gap, in row spacings, at irregularity 1. */
static const float kMaximumGapLength = 3.f;
/** Largest relative width reduction of a segment at irregularity 1. */
static const float kMaximumWidthJitter = 0.35f;
/** Largest row offset across the stroke, in row spacings, at irregularity 1 (rows stay inside their slot). */
static const float kMaximumRowOffset = 0.2f;

// SeededNoise streams; row keys use kRowStreamBase + direction * kOctaveStreams + (octave - kMinimumOctave).
static const uint kRowStreamBase = 0x100;
static const uint kOctaveStreams = 32;
static const uint kPhaseStream = 1;
static const uint kOffsetStream = 2;
static const uint kSegmentStream = 3;
static const uint kGapStream = 4;
static const uint kWidthStream = 5;

/** Tone controls (HatchingToneSettings in TonalArtMap.ts); exposureScale = 2^exposure. */
struct HatchingToneParams
{
    uint curve;
    float exposureScale;
    float contrast;
};

/** Stroke controls (HatchingStrokeSettings in TonalArtMap.ts); directions are precomputed on the host. */
struct HatchingStrokeParams
{
    float2 primaryAlong;  ///< (cos, sin) of the primary angle in UV space.
    float2 crossAlong;    ///< (cos, sin) of the cross angle.
    uint levelCount;      ///< Tone levels including blank paper.
    float strokeSpacing;  ///< Pixels between neighbouring rows of a full level at an integer octave.
    float lineWidth;      ///< Stroke width in pixels.
    float irregularity;   ///< 0 .. 1.
    uint seed;
};

/** Ink of the lower and upper level of one stroke direction. */
struct DirectionInk
{
    float lower;
    float upper;
    float octave;
};

/** The tone curve on an exposed, non-negative luminance. */
float applyToneCurve(const float exposed, const uint curve)
{
    if (curve == kToneCurveReinhard) return exposed / (1.f + exposed);
    const float clamped = saturate(exposed);
    if (curve == kToneCurveLinear) return clamped;
    // IEC 61966-2-1 sRGB encoding.
    return clamped <= 0.0031308f ? 12.92f * clamped : 1.055f * pow(clamped, 1.f / 2.4f) - 0.055f;
}

/** Darkness (1 - tone) of a linear colour. */
float hatchingDarkness(const float3 color, const HatchingToneParams tone)
{
    const float exposed = max(dot(color, kLuminanceWeights), 0.f) * tone.exposureScale;
    const float curved = applyToneCurve(exposed, tone.curve);
    return 1.f - saturate((curved - 0.5f) * tone.contrast + 0.5f);
}

/** Primary (x) and cross (y) row fractions of a level; both grow with the level, which nests the stroke sets. */
float2 tamLevelFractions(const uint level, const uint levelCount)
{
    if (level == 0) return float2(0.f);
    // ceil((levelCount - 1) / 2) in integers: the levels over which the primary rows fill up.
    const uint primaryLevels = levelCount / 2;
    const float primary = min(1.f, float(level) / float(primaryLevels));
    const float cross = level >= 2 ? float(level - 1) / float(levelCount - 2) : 0.f;
    return float2(primary, cross);
}

/** Rank of row j in [0, 1): the van der Corput radical inverse of (j mod 8). */
float hatchRowRank(const int row)
{
    const uint index = uint(row) & ((1u << kRankPeriodBits) - 1u);
    return float(reversebits(index) >> (32u - kRankPeriodBits)) / float(1u << kRankPeriodBits);
}

/** Share of the pixel footprint [p - h, p + h] along the stroke inside the gap at the end of the segment. */
float gapShare(const float alongSegment, const float gapLength, const float halfPixel)
{
    if (!(gapLength > 0.f)) return 0.f;
    const float gapStart = kSegmentLength - gapLength;
    if (!(halfPixel > 0.f)) return alongSegment >= gapStart ? 1.f : 0.f;
    const float overlap = min(alongSegment + halfPixel, kSegmentLength) - max(alongSegment - halfPixel, gapStart);
    return saturate(overlap / (2.f * halfPixel));
}

/** Strongest active row of one octave around (t, s), for the lower (x) and the upper (y) level. */
float2 octaveInk(
    const float t,
    const float s,
    const int octave,
    const float acrossPerPixel,
    const float alongPerPixel,
    const uint direction,
    const float lowerFraction,
    const float upperFraction,
    const HatchingStrokeParams strokes
)
{
    const float rowsPerUv = exp2(float(octave));
    const float rowCoordinate = t * rowsPerUv;
    const float alongRows = s * rowsPerUv;
    const float pixelsPerRow = 1.f / (rowsPerUv * acrossPerPixel);
    // Half a pixel along the stroke, in row spacings: the box filter of the gap ends.
    const float halfPixelAlong = 0.5f * rowsPerUv * alongPerPixel;
    const int nearestRow = int(floor(rowCoordinate + 0.5f));
    const uint rowStream = kRowStreamBase + direction * kOctaveStreams + uint(octave - kMinimumOctave);
    float2 ink = float2(0.f);
    for (int row = nearestRow - kRowSearchRadius; row <= nearestRow + kRowSearchRadius; row++)
    {
        const float rank = hatchRowRank(row);
        if (!(rank < upperFraction)) continue;
        const uint rowKey = seededHash(strokes.seed, uint(row), rowStream);
        const float offset = (seededUniform(rowKey, 0u, kOffsetStream) - 0.5f) * 2.f * kMaximumRowOffset * strokes.irregularity;
        const float phase = seededUniform(rowKey, 0u, kPhaseStream);
        const float segmentCoordinate = alongRows / kSegmentLength + phase;
        const float segment = floor(segmentCoordinate);
        const float alongSegment = (segmentCoordinate - segment) * kSegmentLength;
        const uint segmentKey = seededHash(rowKey, uint(int(segment)), kSegmentStream);
        const float gapLength = seededUniform(segmentKey, 0u, kGapStream) * kMaximumGapLength * strokes.irregularity;
        const float widthFactor = 1.f - seededUniform(segmentKey, 0u, kWidthStream) * kMaximumWidthJitter * strokes.irregularity;

        const float distancePixels = abs(rowCoordinate - (float(row) + offset)) * pixelsPerRow;
        const float halfWidthPixels = 0.5f * strokes.lineWidth * widthFactor;
        const float acrossCoverage = saturate(halfWidthPixels - distancePixels + 0.5f);
        const float value = acrossCoverage * (1.f - gapShare(alongSegment, gapLength, halfPixelAlong));
        ink.y = max(ink.y, value);
        if (rank < lowerFraction) ink.x = max(ink.x, value);
    }
    return ink;
}

/** One stroke direction, blended between the two integer octaves around the footprint's continuous octave. */
DirectionInk directionInk(
    const float2 uv,
    const float2 uvPerPixelX,
    const float2 uvPerPixelY,
    const uint direction,
    const float2 along,
    const float lowerFraction,
    const float upperFraction,
    const HatchingStrokeParams strokes
)
{
    DirectionInk result;
    result.lower = 0.f;
    result.upper = 0.f;
    result.octave = float(kMaximumOctave);
    const float2 across = float2(-along.y, along.x);
    const float acrossPerPixel = length(float2(dot(uvPerPixelX, across), dot(uvPerPixelY, across)));
    const float alongPerPixel = length(float2(dot(uvPerPixelX, along), dot(uvPerPixelY, along)));
    if (!(acrossPerPixel > 0.f) || upperFraction <= 0.f) return result;
    const float octave = clamp(log2(1.f / (strokes.strokeSpacing * acrossPerPixel)), float(kMinimumOctave), float(kMaximumOctave));
    const float coarse = floor(octave);
    const float fineWeight = octave - coarse;
    const float t = dot(uv, across);
    const float s = dot(uv, along);
    const float2 coarseInk = octaveInk(t, s, int(coarse), acrossPerPixel, alongPerPixel, direction, lowerFraction, upperFraction, strokes);
    float2 ink = coarseInk;
    if (fineWeight > 0.f)
    {
        const float2 fineInk = octaveInk(t, s, int(coarse) + 1, acrossPerPixel, alongPerPixel, direction, lowerFraction, upperFraction, strokes);
        ink = coarseInk + (fineInk - coarseInk) * fineWeight;
    }
    result.lower = ink.x;
    result.upper = ink.y;
    result.octave = octave;
    return result;
}

/** Union of two ink coverages treated as independent within the pixel. */
float unionInk(const float a, const float b)
{
    return 1.f - (1.f - a) * (1.f - b);
}

/**
 * Ink in [0, 1] at texture coordinate `uv` for darkness `darkness`, given the UV change per pixel along x and y
 * (zero for an axis without a usable neighbour). `primaryOctave` returns the continuous octave of the primary rows.
 */
float hatchingInk(
    const float2 uv,
    const float2 uvPerPixelX,
    const float2 uvPerPixelY,
    const float darkness,
    const HatchingStrokeParams strokes,
    out float primaryOctave
)
{
    const float scaled = saturate(darkness) * float(strokes.levelCount - 1);
    const uint lowerLevel = min(uint(floor(scaled)), strokes.levelCount - 2);
    const float blend = scaled - float(lowerLevel);
    const float2 lower = tamLevelFractions(lowerLevel, strokes.levelCount);
    const float2 upper = tamLevelFractions(lowerLevel + 1, strokes.levelCount);
    const DirectionInk primary = directionInk(uv, uvPerPixelX, uvPerPixelY, 0, strokes.primaryAlong, lower.x, upper.x, strokes);
    const DirectionInk cross = directionInk(uv, uvPerPixelX, uvPerPixelY, 1, strokes.crossAlong, lower.y, upper.y, strokes);
    primaryOctave = primary.octave;
    const float lowerInk = unionInk(primary.lower, cross.lower);
    const float upperInk = unionInk(primary.upper, cross.upper);
    return lowerInk + (upperInk - lowerInk) * blend;
}
