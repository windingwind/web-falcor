/**
 * One feedback iteration, shared by TransformVideoFeedback and RecursiveKaleidoscope:
 *  - where to fetch the previous output so that its content appears moved by an affine zoom, rotation and
 *    translation about a pivot;
 *  - how the fetched color changes per iteration (hue turn and saturation at constant luminance, gain, bound);
 *  - how the result combines with the live frame.
 * Mirrors FeedbackTransform.ts, which validates and uploads these values.
 */

/** Affine motion of the previous output per frame, in pixel units so that rotation stays circular on any aspect. */
struct FeedbackTransform
{
    float2 pivot;       ///< Fixed point of zoom and rotation, in pixels.
    float2 translation; ///< Shift applied after zoom and rotation, in pixels per frame.
    float zoom;         ///< Scale per frame: > 1 grows the previous image, < 1 shrinks it into a receding tunnel.
    float rotation;     ///< Radians per frame; positive turns counter-clockwise on screen.
};

/** Color change of the feedback per frame. */
struct FeedbackColor
{
    float gain;        ///< Linear multiplier per frame.
    float hueRotation; ///< Hue turn in radians per frame; positive moves red towards green.
    float saturation;  ///< Chroma scale per frame: 0 = grey, 1 = unchanged.
    float ceiling;     ///< Upper bound of every channel after the change; the lower bound is 0.
};

/** Composite codes; mirror the FeedbackComposite enum in FeedbackTransform.ts. */
static const uint kFeedbackCompositeMix = 0;
static const uint kFeedbackCompositeAdd = 1;
static const uint kFeedbackCompositeMax = 2;

/** ITU-R BT.709 luminance weights (linear Rec.709 / sRGB primaries), the luminance that hue and saturation keep. */
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);

/**
 * Orthonormal axes of the plane perpendicular to the grey axis (1, 1, 1): (2, -1, -1) / sqrt(6) and (0, 1, -1) / sqrt(2).
 * In this plane the three primaries sit 120 degrees apart with equal length, so a hue turn treats them alike.
 */
static const float3 kChromaAxisRed = float3(0.81649658f, -0.40824829f, -0.40824829f);
static const float3 kChromaAxisGreenBlue = float3(0.f, 0.70710678f, -0.70710678f);

/** Rotates an on-screen offset counter-clockwise. Pixel y points down, so this is the transposed textbook matrix. */
float2 rotateCounterClockwiseOnScreen(float2 offset, float angle)
{
    const float cosine = cos(angle);
    const float sine = sin(angle);
    return float2(cosine * offset.x + sine * offset.y, -sine * offset.x + cosine * offset.y);
}

/**
 * Where to fetch the previous output for the pixel at `position`. Content moves forward by
 * x -> pivot + zoom * rotate(x - pivot) + translation, so the fetch inverts that map: undo the shift, then the turn,
 * then the scale. Fetching (instead of scattering) leaves no holes.
 */
float2 feedbackSourcePosition(FeedbackTransform transform, float2 position)
{
    const float2 offset = position - transform.translation - transform.pivot;
    return transform.pivot + rotateCounterClockwiseOnScreen(offset, -transform.rotation) / transform.zoom;
}

/** Rec.709 relative luminance of a linear color. */
float rec709Luminance(float3 color)
{
    return dot(kLuminanceWeights, color);
}

/**
 * Turns the hue by `angle` radians and scales the chroma by `saturation` while keeping Rec.709 luminance.
 * The offset from grey is rotated in the plane perpendicular to the grey axis; that plane ignores grey, so adding the
 * grey level that restores the original luminance afterwards is always possible. The chroma length is unchanged by
 * the turn, so repeated turns cycle instead of drifting.
 */
float3 rotateHueAndSaturate(float3 color, float angle, float saturation)
{
    const float2 chroma = float2(dot(kChromaAxisRed, color), dot(kChromaAxisGreenBlue, color));
    const float cosine = cos(angle);
    const float sine = sin(angle);
    const float2 turned = saturation * float2(cosine * chroma.x - sine * chroma.y, sine * chroma.x + cosine * chroma.y);
    const float3 chromaOffset = turned.x * kChromaAxisRed + turned.y * kChromaAxisGreenBlue;
    return chromaOffset + (rec709Luminance(color) - rec709Luminance(chromaOffset));
}

/**
 * One iteration of the feedback color. Hue turns can leave the gamut (negative channels) and gain above 1 grows every
 * iteration; clamping to [0, ceiling] keeps every fed-back value bounded however many frames recurse.
 */
float3 applyFeedbackColor(FeedbackColor parameters, float3 color)
{
    const float3 graded = parameters.gain * rotateHueAndSaturate(color, parameters.hueRotation, parameters.saturation);
    return clamp(graded, 0.f, parameters.ceiling);
}

/** Combines the live color with the recolored feedback. Mix is a weighted sum so amount 1 shows the feedback alone. */
float3 compositeFeedback(uint mode, float3 live, float3 feedback, float amount)
{
    if (mode == kFeedbackCompositeAdd) return live + feedback * amount;
    if (mode == kFeedbackCompositeMax) return max(live, feedback * amount);
    return live * (1.f - amount) + feedback * amount;
}
