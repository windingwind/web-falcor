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
 * Light textures (irradiance, horizontal): rgb = light per channel, a = demodulation mask (bit c set when channel c was
 * divided by the albedo; 0 everywhere without the albedo input).
 */

/**
 * Albedo floor of demodulation, per channel. A channel whose albedo is below it (or not a number) is scattered as
 * diffuse light, not divided by the albedo: dividing by a (near-)zero albedo amplifies the light without bound, and
 * remodulating by it removes all of it again. That happens on materials whose G-buffer diffuse albedo is zero while the
 * lighting's diffuse output still carries their light (DeferredLighting's Material model puts the whole analytic BSDF
 * term into `diffuse`, e.g. on metallic-flagged imported skin). 0.01 linear is 8-bit sRGB 25: below the darkest channel
 * of real skin and wax albedo textures, so ordinary textures stay demodulated.
 */
static const float kMinimumDemodulationAlbedo = 0.01f;

/** Bit c set where channel c of `albedo` is at least kMinimumDemodulationAlbedo (NaN compares false: not set). */
uint demodulationMask(float3 albedo)
{
    uint mask = 0;
    for (uint channel = 0; channel < 3; channel++)
    {
        if (albedo[channel] >= kMinimumDemodulationAlbedo) mask |= 1u << channel;
    }
    return mask;
}

/** 1 for the channels whose bit is set in `mask`, else 0. */
float3 maskedChannels(uint mask)
{
    return float3(float(mask & 1u), float((mask >> 1) & 1u), float((mask >> 2) & 1u));
}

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
 * Per channel, a sample is also accepted only when it carries the same unit as the centre (both demodulated irradiance
 * or both undemodulated light, see kMinimumDemodulationAlbedo), so a black texel neither darkens the irradiance of its
 * neighbours nor receives irradiance it would remodulate to nothing.
 * Taps snap to the nearest pixel (floor(offset + 0.5)), which keeps the gather exact and the response CPU-computable.
 * Returns the blurred light (rgb) and the centre's demodulation mask (a), unchanged.
 */
float4 gatherSubsurface(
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
    const float4 centerLight = source[pixel];
    const float3 center = centerLight.rgb;
    const uint centerMask = uint(centerLight.a);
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
        const float4 sampleLight = source[samplePixel];
        // Channels whose demodulation state differs from the centre's are rejected (bitwise XNOR of the masks).
        const float3 sameUnit = maskedChannels(~(uint(sampleLight.a) ^ centerMask));
        const float acceptance = saturate(1.f - abs(sampleSurface.r - centerDepth) / profile.radius);
        sum += weightsAndOffset.rgb * sameUnit * (acceptance * (sampleLight.rgb - center));
    }
    return float4(center + sum, centerLight.a);
}
