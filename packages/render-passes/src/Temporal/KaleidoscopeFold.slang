/**
 * Kaleidoscope fold: the mirror symmetry of a physical kaleidoscope about a centre.
 *
 * The circle around the centre is cut into `segments` equal segments. Every segment shows the same half-segment wedge,
 * mirrored about the segment's centre line, so neighbouring wedges reflect into each other across every boundary.
 * The result has `segments` rotational copies and `segments` mirror lines; segments = 1 is a single mirror line through
 * the centre (bilateral, inkblot symmetry).
 *
 * Works in pixel units so that wedges stay circular on any aspect ratio. Original derivation from the dihedral-group
 * definition. The CPU restatement lives in tests/gpu/suites/feedback-helpers.ts; RecursiveKaleidoscope.ts uploads it.
 */

/** One full turn in radians (2 pi). */
static const float kFullTurn = 6.28318531f;

/** Fold parameters, in pixel units. */
struct KaleidoscopeFold
{
    float2 center;  ///< Centre of symmetry, in pixels.
    float rotation; ///< Direction of the first mirror line, radians counter-clockwise on screen from +x.
    uint segments;  ///< Rotational copies around the centre, at least 1.
};

/** Polar angle of an offset, counter-clockwise on screen; pixel y points down, so y is negated. */
float screenAngle(float2 offset)
{
    return atan2(-offset.y, offset.x);
}

/** Offset of length `radius` in the on-screen direction `angle` (inverse of screenAngle). */
float2 screenOffset(float angle, float radius)
{
    return radius * float2(cos(angle), -sin(angle));
}

/**
 * Maps a position to its representative in the fundamental wedge, which spans pi / segments counter-clockwise from the
 * first mirror line. A pass fetches its source at this position, so all symmetric copies of a pixel fetch the same
 * point and the output is symmetric by construction.
 */
float2 foldIntoWedge(KaleidoscopeFold fold, float2 position)
{
    const float2 offset = position - fold.center;
    const float radius = length(offset);
    // The centre is its own image; atan2(0, 0) is undefined in WGSL, so do not ask for its angle.
    if (radius == 0.f) return fold.center;
    const float segmentAngle = kFullTurn / float(fold.segments);
    const float angle = screenAngle(offset) - fold.rotation;
    // Angle within the position's segment, in [0, segmentAngle): segments repeat around the centre.
    const float withinSegment = angle - segmentAngle * floor(angle / segmentAngle);
    // The second half of each segment mirrors the first about the segment's centre line.
    const float folded = min(withinSegment, segmentAngle - withinSegment);
    return fold.center + screenOffset(folded + fold.rotation, radius);
}
