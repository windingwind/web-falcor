/**
 * AutoExposureHistogramPass kernels (AutoExposureHistogramPass.ts). Histogram metering after Filament / UE:
 *  clearMain   : zero the kBinCount counters.
 *  buildMain   : one thread per pixel; Rec.709 luminance -> log2 -> one of kBinCount bins over
 *                [gMinLogLum, gMinLogLum + gLogLumRange] (values outside clamp to the end bins; pixels with a NaN or
 *                infinite channel are skipped); exact integer counts with atomics.
 *  resolveMain : one thread; mean log2 luminance of the pixels between the low and high percentiles, the EV100 that
 *                exposes it (Lagarde 2014: EV100 = log2(L * S / K), S = 100, K = 12.5), clamped to [gMinEV, gMaxEV],
 *                then exponential adaptation from the previous frame's EV (gSpeedUp towards brighter targets, gSpeedDown
 *                towards darker; per frame) unless gReset. Writes exposure = 1 / (1.2 * 2^EV100).
 * Integer counts and a single-thread fixed-order resolve: bitwise reproducible.
 */

static const uint kBinCount = 64;
static const float kReflectedLightCalibration = 12.5; // K, reflected-light meter calibration constant
static const float kLensAttenuation = 1.2;            // q, lens and vignetting attenuation

cbuffer CB
{
    uint2 gFrameDim;
    float gMinLogLum;
    float gLogLumRange;
    float gLowPercentile;
    float gHighPercentile;
    float gMinEV;
    float gMaxEV;
    float gSpeedUp;
    float gSpeedDown;
    uint gReset;
};

Texture2D<float4> gColor;
RWStructuredBuffer<Atomic<uint>> gHistogram;
RWStructuredBuffer<float4> gState; ///< [0].x = adapted EV100 of the previous frame
RWTexture2D<float4> gExposure;     ///< (exposure, adapted EV100, metered luminance, target EV100)

[numthreads(64, 1, 1)]
void clearMain(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x < kBinCount) gHistogram[tid.x].store(0u);
}

[numthreads(16, 16, 1)]
void buildMain(uint3 tid: SV_DispatchThreadID)
{
    if (any(tid.xy >= gFrameDim)) return;
    const float3 color = gColor[tid.xy].rgb;
    // Non-finite pixels (NaN or +-Inf in any channel) are not metered. Tested on the raw bits, before any max/clamp
    // that could hide them, and immune to fast-math folding of isnan/isinf: an all-ones exponent is Inf or NaN.
    const uint3 bits = asuint(color);
    if (any((bits & 0x7f800000u) == 0x7f800000u)) return;
    const float luminance = dot(max(color, float3(0.f)), float3(0.2126f, 0.7152f, 0.0722f));
    const float t = saturate((log2(max(luminance, 1e-20f)) - gMinLogLum) / gLogLumRange);
    gHistogram[min(uint(t * float(kBinCount)), kBinCount - 1)].add(1u);
}

[numthreads(1, 1, 1)]
void resolveMain()
{
    uint total = 0;
    for (uint i = 0; i < kBinCount; i++) total += gHistogram[i].load();

    const float low = gLowPercentile * float(total);
    const float high = gHighPercentile * float(total);
    float cumulative = 0.f;
    float weightedLogLum = 0.f;
    float weight = 0.f;
    for (uint i = 0; i < kBinCount; i++)
    {
        const float count = float(gHistogram[i].load());
        const float w = max(0.f, min(cumulative + count, high) - max(cumulative, low));
        weightedLogLum += w * (gMinLogLum + (float(i) + 0.5f) * gLogLumRange / float(kBinCount));
        weight += w;
        cumulative += count;
    }
    // No counted pixel (all non-finite): meter the bottom of the range, which the EV clamp then bounds.
    const float logLum = weight > 0.f ? weightedLogLum / weight : gMinLogLum;
    const float luminance = exp2(logLum);
    const float targetEV = clamp(log2(luminance * 100.f / kReflectedLightCalibration), gMinEV, gMaxEV);

    float ev = targetEV;
    if (gReset == 0)
    {
        const float previous = gState[0].x;
        const float speed = targetEV > previous ? gSpeedUp : gSpeedDown;
        ev = targetEV + (previous - targetEV) * exp(-speed);
    }
    gState[0] = float4(ev, 0.f, 0.f, 0.f);
    gExposure[uint2(0, 0)] = float4(1.f / (kLensAttenuation * exp2(ev)), ev, luminance, targetEV);
}
