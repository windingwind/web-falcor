/**
 * ApertureBokeh, gather kernel: every pixel scatters its colour uniformly over its footprint (ApertureFootprint.slang),
 * evaluated as a gather. Each output pixel p visits every pixel q within its tile's reach (dense: every offset, so an
 * isolated highlight lands on every pixel of its footprint) and sorts q into one of two layers:
 *
 *  - veil: q lies in front of the focal plane (signed CoC < 0) and is not hidden behind p, i.e. p is itself in front of
 *    the focal plane or q is not farther than p. A defocused foreground is semi-transparent: it reaches p with its own
 *    footprint, over sharp or blurred background alike.
 *  - background: everything else. If q is farther than p, p's surface hides it except within p's own blur: the reach
 *    is min(r_q, r_p) when p is at or behind the focal plane (a sharp foreground stays sharp), and max(r_q, r_p) when p
 *    is in front of it (the background behind a semi-transparent defocused pixel is estimated from the background taps
 *    inside its CoC).
 *
 * A tap of CoC radius r_q weighs coverage / area(r_q), its colour's density over its footprint. The background layer
 * is normalised (its weights sum to one); the veil keeps its summed coverage as opacity:
 *     output = lerp(background, veil colour, saturate(veil weight)).
 * Near-field footprints are point-reflected, as front bokeh is in a real lens.
 *
 * Exactness: the background sum is accumulated relative to p's own colour, so a pixel that nothing else reaches (an
 * in-focus pixel away from defocused foreground) is written bit for bit.
 * Cost: at most (2 floor(reach + 0.5) + 1)^2 offsets per pixel, of which about pi (reach + 0.5)^2 lie inside the disc
 * that is loaded; reach is at most maxCoC and 0 in tiles that no footprint reaches.
 * Taps beyond the frame repeat the edge pixels (the scene is extended at the border).
 */
import RenderPasses.Camera.ApertureFootprint;

cbuffer CB
{
    uint2 gFrameDim;
    ApertureShapeParams gAperture;
};

Texture2D<float4> gColor;
Texture2D<float4> gScatterSource; ///< rgb = scattered colour, a = signed CoC clamped to maxCoC (BokehPrepare).
Texture2D<float2> gCocField;      ///< g = view depth (BokehCoc).
Texture2D<float> gTileReach;      ///< Gather reach of every tile (BokehDilate); one thread group per tile.
RWTexture2D<float4> gDestination;

/** The pixel being gathered. */
struct Receiver
{
    float3 color;  ///< Its scattered colour; the reference of the background sum.
    float radius;
    float depth;
    bool inFront;  ///< In front of the focal plane.
};

/** Running sums of the two layers. */
struct LayerSums
{
    float3 veilColor;
    float veilWeight;
    float3 backgroundDelta; ///< Sum of weight * (tap colour - receiver colour).
    float backgroundWeight;
};

/**
 * Adds one tap. `tapToReceiver` is the offset from the tap to the receiver in pixels with y up; a footprint behind the
 * focal plane is the shape itself, one in front of it is the shape point-reflected.
 */
void accumulateTap(inout LayerSums sums, Receiver receiver, float4 tap, float tapDepth, float2 tapToReceiver)
{
    const float tapCoc = tap.a;
    const float tapRadius = abs(tapCoc);
    const bool tapInFront = tapCoc < 0.f;
    const float gauge = apertureGauge(gAperture, tapInFront ? -tapToReceiver : tapToReceiver);
    const float density = 1.f / footprintArea(gAperture, tapRadius);

    if (tapInFront && (receiver.inFront || tapDepth <= receiver.depth))
    {
        const float weight = footprintCoverage(gauge, tapRadius) * density;
        if (weight > 0.f)
        {
            sums.veilColor += weight * tap.rgb;
            sums.veilWeight += weight;
        }
        return;
    }

    float reach = tapRadius;
    if (tapDepth > receiver.depth) reach = receiver.inFront ? max(tapRadius, receiver.radius) : min(tapRadius, receiver.radius);
    const float weight = footprintCoverage(gauge, reach) * density;
    // Skipping zero weights also keeps a non-finite colour outside its footprint from poisoning the sums (0 * inf).
    if (weight > 0.f)
    {
        sums.backgroundDelta += weight * (tap.rgb - receiver.color);
        sums.backgroundWeight += weight;
    }
}

/** The background layer; only valid when some tap contributed to it. */
float3 normalisedBackground(LayerSums sums, Receiver receiver)
{
    return receiver.color + sums.backgroundDelta / sums.backgroundWeight;
}

/** Composites the veil over the normalised background. */
float3 compositeLayers(LayerSums sums, Receiver receiver)
{
    // A receiver behind the focal plane always contributes to its own background, so an empty veil leaves a valid
    // background; a receiver in front of it always contributes to its own veil.
    if (sums.veilWeight <= 0.f) return normalisedBackground(sums, receiver);
    const float3 veil = sums.veilColor / sums.veilWeight;
    if (sums.backgroundWeight <= 0.f) return veil;
    return lerp(normalisedBackground(sums, receiver), veil, saturate(sums.veilWeight));
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint3 groupId: SV_GroupID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;

    const float4 centre = gScatterSource[pixel];
    Receiver receiver;
    receiver.color = centre.rgb;
    receiver.radius = abs(centre.a);
    receiver.depth = gCocField[pixel].y;
    receiver.inFront = centre.a < 0.f;

    // The thread group is the tile, so every thread runs the same offsets.
    const float reach = gTileReach[groupId.xy] + kCoverageRampHalfWidth;
    const float reachSquared = reach * reach;
    const int extent = int(floor(reach));
    const int2 lastPixel = int2(gFrameDim) - 1;

    LayerSums sums = { float3(0.f), 0.f, float3(0.f), 0.f };
    for (int dy = -extent; dy <= extent; dy++)
    {
        for (int dx = -extent; dx <= extent; dx++)
        {
            if (float(dx * dx + dy * dy) >= reachSquared) continue;
            const uint2 tapPixel = uint2(clamp(int2(pixel) + int2(dx, dy), int2(0), lastPixel));
            // Texture rows grow downwards; footprint offsets have y up.
            const float2 tapToReceiver = float2(-dx, dy);
            accumulateTap(sums, receiver, gScatterSource[tapPixel], gCocField[tapPixel].y, tapToReceiver);
        }
    }
    gDestination[pixel] = float4(compositeLayers(sums, receiver), gColor[pixel].a);
}
