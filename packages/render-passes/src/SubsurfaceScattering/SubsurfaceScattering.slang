/**
 * SubsurfaceScattering (SubsurfaceScattering.ts): tables and the separable gather shared by the blur kernels.
 *
 * Tables (packed by SubsurfaceProfiles.ts):
 *  - material profiles : one uint per scene material, its profile index or kNoProfile;
 *  - profiles          : one SubsurfaceProfile header per profile binding;
 *  - taps              : tapCount float4 per profile, rgb = channel weights (each channel sums to 1), w = world offset
 *                        along the blur axis (BurleyProfile.ts builds them).
 * Surface texture (written by SubsurfaceSetup): r = view depth, g = profile index of a scattering pixel, or
 * kNotScattering on pixels that keep their colour (background, unselected materials, zero strength or zero reach).
 */

/** Mirrors kNoProfile in SubsurfaceProfiles.ts. */
static const uint kNoProfile = 0xffffffff;
/** Surface texture value (g) of a pixel that does not scatter; profile indices are >= 0. */
static const float kNotScattering = -1.f;
/**
 * Largest kernel reach in pixels. Taps are spread over the reach, so the cost does not grow with it, but beyond 128 px the
 * taps no longer share cache lines and a close-up degenerates into sparse ghosts; the kernel is shrunk to fit instead.
 */
static const float kMaximumScreenRadius = 128.f;

/** 16 bytes; mirrors packProfileHeaders() in SubsurfaceProfiles.ts. */
struct SubsurfaceProfile
{
    float strength; ///< Binding strength in [0, 1]; the pass multiplies it by its global strength.
    float radius;   ///< World-space reach of the kernel (offset of the outermost tap); also the depth tolerance.
    uint firstTap;  ///< Index of the profile's first tap in the tap table.
    uint tapCount;  ///< Taps per blur axis (the pass's sampleCount).
};

/** Per-frame camera terms that turn world offsets into pixels. */
struct SubsurfaceCamera
{
    float3 position;
    float pixelsPerUnitAtUnitDepth; ///< H / (2 tan(fovY / 2)): pixels per world unit at view depth 1.
    float3 forward;                 ///< Unit view direction.
    float farDepth;                 ///< View depth reported for pixels without geometry (never read for scattering).
};

/** View depth of a GBuffer posW texel; posW.w = 0 marks pixels without geometry. */
float subsurfaceViewDepth(SubsurfaceCamera camera, float4 positionW)
{
    if (positionW.w == 0.f) return camera.farDepth;
    return dot(positionW.xyz - camera.position, camera.forward);
}

/**
 * One separable blur step of the scattering pixel `pixel` along `axis` ((1, 0) or (0, 1)):
 *     result = centre + sum_i w_i * acceptance_i * (sample_i - centre).
 * Written as a sum of differences, every rejected or equal sample adds exactly 0: a constant region stays bit-identical
 * and a rejected tap behaves as if it saw the centre (the weights never need renormalising).
 * A sample is accepted only on a scattering pixel inside the frame, with a weight falling linearly from 1 at equal depth
 * to 0 at a depth difference of the kernel reach: light diffusing under the skin cannot cross a gap deeper than the
 * profile's reach, so a silhouette over a farther surface does not bleed (Jimenez et al. 2015 fade by depth likewise).
 * Taps snap to the nearest pixel (floor(offset + 0.5)), which keeps the gather exact and the response CPU-computable.
 */
float3 gatherSubsurface(
    Texture2D<float4> source,
    Texture2D<float2> surface,
    StructuredBuffer<float4> taps,
    SubsurfaceProfile profile,
    SubsurfaceCamera camera,
    uint2 pixel,
    int2 axis,
    uint2 frameDim
)
{
    const float3 center = source[pixel].rgb;
    const float centerDepth = surface[pixel].r;
    float pixelsPerUnit = camera.pixelsPerUnitAtUnitDepth / centerDepth;
    // Shrink the kernel rather than spread its taps past kMaximumScreenRadius (see there).
    pixelsPerUnit = min(pixelsPerUnit, kMaximumScreenRadius / profile.radius);

    float3 sum = float3(0.f);
    for (uint tap = 0; tap < profile.tapCount; tap++)
    {
        const float4 weightsAndOffset = taps[profile.firstTap + tap];
        const int pixelStep = int(floor(weightsAndOffset.w * pixelsPerUnit + 0.5f));
        const int2 samplePixel = int2(pixel) + pixelStep * axis;
        if (any(samplePixel < 0) || any(samplePixel >= int2(frameDim))) continue;
        const float2 sampleSurface = surface[samplePixel];
        if (sampleSurface.g == kNotScattering) continue;
        const float acceptance = saturate(1.f - abs(sampleSurface.r - centerDepth) / profile.radius);
        sum += weightsAndOffset.rgb * (acceptance * (source[samplePixel].rgb - center));
    }
    return center + sum;
}
