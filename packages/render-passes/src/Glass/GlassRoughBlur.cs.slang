/**
 * GlassRoughBlur: second dispatch of GlassRefraction's RayTraced background (GlassRefraction.ts). The first dispatch
 * traces a few cone rays per rough glass pixel, turned per pixel, so the traced background is noisy; this pass
 * replaces each rough glass pixel by
 *     dst = partial + factor * blur(background),
 * where partial is dst without the transmitted term, factor the background's weight in dst (Fresnel, tint,
 * absorption, transmission weight) and blur a Gaussian of sigma = roughness * roughnessBlur pixels over the traced
 * background of neighbouring glass pixels only (the same 5 x 5 kernel as the ScreenSpace blur, GlassOptics.ts).
 * Smooth glass (sigma 0) and pixels without glass keep the first dispatch's output untouched.
 */

// Mirror kBlurTapRadius / kBlurTapSpacing in GlassOptics.ts (5 x 5 taps over +-1.5 sigma).
static const int kBlurTapRadius = 2;
static const float kBlurTapSpacing = 0.75f;

cbuffer CB
{
    uint2 gFrameDim;
};

Texture2D<float4> gBlurPartial;     ///< rgb = dst without the transmitted term, a = color alpha.
Texture2D<float4> gBlurFactor;      ///< rgb = weight of the background in dst, a = blur sigma in pixels (0 = keep).
Texture2D<float4> gBlurBackground;  ///< rgb = traced background radiance, a = 1 on glass pixels.
RWTexture2D<float4> gOutput;

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 factor = gBlurFactor[pixel];
    const float sigma = factor.a;
    if (!(sigma > 0.f)) return;

    float3 sum = float3(0.f);
    float total = 0.f;
    for (int y = -kBlurTapRadius; y <= kBlurTapRadius; y++)
    {
        for (int x = -kBlurTapRadius; x <= kBlurTapRadius; x++)
        {
            const int2 tap = int2(pixel) + int2(round(float2(x, y) * (kBlurTapSpacing * sigma)));
            if (any(tap < 0) || any(tap >= int2(gFrameDim))) continue;
            const float4 background = gBlurBackground[tap];
            // Only glass pixels hold a traced background; opaque neighbours would leak the frame into the glass.
            if (!(background.a > 0.f)) continue;
            const float weight = exp(-0.5f * kBlurTapSpacing * kBlurTapSpacing * float(x * x + y * y));
            sum += weight * background.rgb;
            total += weight;
        }
    }
    // The centre tap is always a glass pixel, so total > 0.
    const float4 partial = gBlurPartial[pixel];
    gOutput[pixel] = float4(partial.rgb + factor.rgb * (sum / total), partial.a);
}
