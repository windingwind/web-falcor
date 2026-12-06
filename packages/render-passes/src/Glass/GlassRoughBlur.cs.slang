/**
 * GlassRoughBlur: second dispatch of GlassRefraction's RayTraced background (GlassRefraction.ts). The first dispatch
 * traces a few cone rays per rough glass pixel, turned per pixel, so the traced background is noisy; this pass
 * replaces each rough glass pixel by
 *     dst = partial + factor * blur(background),
 * where partial is dst without the transmitted term, factor the background's weight in dst (Fresnel, tint,
 * absorption, transmission weight) and blur a Gaussian of sigma = roughness * roughnessBlur pixels over the traced
 * background of neighbouring glass pixels only. Unlike the ScreenSpace blur (5 x 5 bilinear taps of a clean image) the
 * gather is dense, every pixel within 1.5 sigma, because each pixel holds only a few noisy rays: the blur is what
 * averages them.
 * Smooth glass (sigma 0) and pixels without glass keep the first dispatch's output untouched.
 */

// Kernel reach in standard deviations, as the ScreenSpace blur (+-1.5 sigma holds 87 % of a 1D Gaussian's weight).
static const float kBlurReachSigmas = 1.5f;
// Most taps per side: beyond 8 (a 17 x 17 gather) the taps are spread out with a stride, so very wide blurs stay cheap.
static const int kMaxTapsPerSide = 8;

cbuffer CB
{
    uint2 gFrameDim;
};

Texture2D<float4> gBlurPartial;     ///< rgb = dst without the transmitted term, a = color alpha.
Texture2D<float4> gBlurFactor;      ///< rgb = weight of the background in dst, a = blur sigma in pixels (0 = keep).
Texture2D<float4> gBlurBackground;  ///< rgb = traced background radiance, a = 1 on glass pixels.
Texture2D<float4> gSharp;
RWTexture2D<float4> gOutput;

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 factor = gBlurFactor[pixel];
    const float sigma = factor.a;
    if (!(sigma > 0.f)) { gOutput[pixel] = gSharp[pixel]; return; }

    const int reach = int(ceil(kBlurReachSigmas * sigma));
    const int stride = max(1, (reach + kMaxTapsPerSide - 1) / kMaxTapsPerSide);
    const int taps = reach / stride;
    const float inverseVariance = 1.f / (sigma * sigma);
    float3 sum = float3(0.f);
    float total = 0.f;
    for (int y = -taps; y <= taps; y++)
    {
        for (int x = -taps; x <= taps; x++)
        {
            const int2 offset = int2(x, y) * stride;
            const int2 tap = int2(pixel) + offset;
            if (any(tap < 0) || any(tap >= int2(gFrameDim))) continue;
            const float4 background = gBlurBackground[tap];
            // Only glass pixels hold a traced background; opaque neighbours would leak the frame into the glass.
            if (!(background.a > 0.f)) continue;
            const float weight = exp(-0.5f * inverseVariance * float(dot(offset, offset)));
            sum += weight * background.rgb;
            total += weight;
        }
    }
    // The centre tap is always a glass pixel, so total > 0.
    const float4 partial = gBlurPartial[pixel];
    gOutput[pixel] = float4(partial.rgb + factor.rgb * (sum / total), partial.a);
}
