/***************************************************************************
 # WebFalcor override of Falcor's RenderPasses/TAA/TAA.ps.slang (A336).
 #
 # With every TAA_* define at 0 (TAA_CATMULL_ROM 1) this is the unmodified Falcor kernel (YCgCo neighbourhood clamp, longest-vector
 # motion, Catmull-Rom history, anti-flicker by distance to the clamp box), which is what the native-oracle test pins. The upgrades are
 # compile-time options (Filament TAA, Karis SIGGRAPH 2014, Salvi GDC 2016):
 #   TAA_TONEMAP_BLEND   neighbourhood statistics, history clip and blend in Reinhard-compressed (c / (1 + luma)) YCgCo, variance clipping
 #                       along the ray to the mean (not a component-wise clamp); anti-flicker works as in Falcor, on the compressed luma
 #   TAA_HAS_DEPTH       `depth` input present: with TAA_VELOCITY_DILATION the motion vector of the closest 3x3 depth is used, and the
 #                       relative change against the previous frame's depth raises the current-frame weight (disocclusion)
 #   TAA_HAS_REACTIVE_MASK  `reactiveMask` input present: alpha = max(alpha, mask * reactiveStrength)
 #   TAA_CATMULL_ROM     history fetched with the 5-tap-class Catmull-Rom filter (0 = bilinear)
 # Original Falcor code: Copyright (c) 2015-23, NVIDIA CORPORATION (BSD-3-Clause, see the Falcor source file).
 **************************************************************************/
import Utils.Color.ColorHelpers;

#ifndef TAA_TONEMAP_BLEND
#define TAA_TONEMAP_BLEND 0
#endif
#ifndef TAA_HAS_DEPTH
#define TAA_HAS_DEPTH 0
#endif
#ifndef TAA_HAS_REACTIVE_MASK
#define TAA_HAS_REACTIVE_MASK 0
#endif
#ifndef TAA_VELOCITY_DILATION
#define TAA_VELOCITY_DILATION 0
#endif
#ifndef TAA_CATMULL_ROM
#define TAA_CATMULL_ROM 1
#endif

cbuffer PerFrameCB
{
    float gAlpha;
    float gColorBoxSigma;
    bool gAntiFlicker;
    float gDisocclusionThreshold;
    float gReactiveStrength;
};

Texture2D gTexColor;
Texture2D gTexMotionVec;
Texture2D gTexPrevColor;
#if TAA_HAS_DEPTH
Texture2D gTexDepth;
Texture2D gTexPrevDepth;
#endif
#if TAA_HAS_REACTIVE_MASK
Texture2D gTexReactiveMask;
#endif
SamplerState gSampler;

// Catmull-Rom filtering code from http://vec3.ca/bicubic-filtering-in-fewer-taps/
float3 bicubicSampleCatmullRom(Texture2D tex, SamplerState samp, float2 samplePos, float2 texDim)
{
    float2 invTextureSize = 1.0 / texDim;
    float2 tc = floor(samplePos - 0.5f) + 0.5f;
    float2 f = samplePos - tc;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1 - w0 - w1 - w3;

    float2 w12 = w1 + w2;

    float2 tc0 = (tc - 1.f) * invTextureSize;
    float2 tc12 = (tc + w2 / w12) * invTextureSize;
    float2 tc3 = (tc + 2.f) * invTextureSize;

    // clang-format off
    float3 result =
        tex.SampleLevel(samp, float2(tc0.x,  tc0.y), 0.f).rgb  * (w0.x  * w0.y) +
        tex.SampleLevel(samp, float2(tc0.x,  tc12.y), 0.f).rgb * (w0.x  * w12.y) +
        tex.SampleLevel(samp, float2(tc0.x,  tc3.y), 0.f).rgb  * (w0.x  * w3.y) +
        tex.SampleLevel(samp, float2(tc12.x, tc0.y), 0.f).rgb  * (w12.x * w0.y) +
        tex.SampleLevel(samp, float2(tc12.x, tc12.y), 0.f).rgb * (w12.x * w12.y) +
        tex.SampleLevel(samp, float2(tc12.x, tc3.y), 0.f).rgb  * (w12.x * w3.y) +
        tex.SampleLevel(samp, float2(tc3.x,  tc0.y), 0.f).rgb  * (w3.x  * w0.y) +
        tex.SampleLevel(samp, float2(tc3.x,  tc12.y), 0.f).rgb * (w3.x  * w12.y) +
        tex.SampleLevel(samp, float2(tc3.x,  tc3.y), 0.f).rgb  * (w3.x  * w3.y);
    // clang-format on
    return result;
}

#if TAA_TONEMAP_BLEND
float taaLuma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

/// Finite, non-negative colour (a NaN/Inf/negative tap must not enter the statistics or the history).
float3 taaSanitize(float3 c)
{
    return all(isfinite(c)) ? max(c, 0.f) : float3(0.f);
}

/// Reversible Reinhard compression and its inverse.
float3 taaCompress(float3 c) { return c / (1.f + taaLuma(c)); }
float3 taaExpand(float3 c) { return c / max(1.f - taaLuma(c), 1e-4f); }

/// Clips q towards p (the neighbourhood mean) onto the box [aabbMin, aabbMax] along the ray p -> q (Salvi 2016).
float3 taaClipAABB(float3 aabbMin, float3 aabbMax, float3 p, float3 q)
{
    float3 r = q - p;
    const float3 rmax = aabbMax - p;
    const float3 rmin = aabbMin - p;
    const float eps = 1e-7f;
    float t = 1.f;
    if (r.x > rmax.x + eps) t = min(t, rmax.x / r.x);
    if (r.y > rmax.y + eps) t = min(t, rmax.y / r.y);
    if (r.z > rmax.z + eps) t = min(t, rmax.z / r.z);
    if (r.x < rmin.x - eps) t = min(t, rmin.x / r.x);
    if (r.y < rmin.y - eps) t = min(t, rmin.y / r.y);
    if (r.z < rmin.z - eps) t = min(t, rmin.z / r.z);
    return p + r * t;
}
#endif

float4 main(float2 texC: TEXCOORD) : SV_TARGET0
{
    const int2 offset[8] = {
        int2(-1, -1),
        int2(-1, 1),
        int2(1, -1),
        int2(1, 1),
        int2(1, 0),
        int2(0, -1),
        int2(0, 1),
        int2(-1, 0),
    };

    uint2 texDim;
    uint levels;
    gTexColor.GetDimensions(0, texDim.x, texDim.y, levels);

    float2 pos = texC * texDim;
    int2 ipos = int2(pos);
    const int2 maxPos = int2(texDim) - 1;

    // Motion: the longest vector of the 3x3 neighbourhood (Falcor), or the vector of the closest depth when a depth input is present
    // and velocity dilation is on.
    float2 motion = gTexMotionVec.Load(int3(ipos, 0)).xy;
#if TAA_HAS_DEPTH && TAA_VELOCITY_DILATION
    {
        float nearest = gTexDepth.Load(int3(ipos, 0)).x;
        [unroll]
        for (int a = 0; a < 8; a++)
        {
            const int2 p = clamp(ipos + offset[a], int2(0), maxPos);
            const float d = gTexDepth.Load(int3(p, 0)).x;
            if (d < nearest)
            {
                nearest = d;
                motion = gTexMotionVec.Load(int3(p, 0)).xy;
            }
        }
    }
#else
    [unroll]
    for (int a = 0; a < 8; a++)
    {
        float2 m = gTexMotionVec.Load(int3(ipos + offset[a], 0)).rg;
        motion = dot(m, m) > dot(motion, motion) ? m : motion;
    }
#endif
    const float2 prevUV = texC + motion;

#if TAA_TONEMAP_BLEND
    // Neighbourhood statistics (3x3 mean and standard deviation, unweighted) in compressed YCgCo: the compression already bounds
    // bright outliers, and weighting them down would also pull the clip box away from a steady highlight and dim it for good.
    float3 colorRGB = taaSanitize(gTexColor.Load(int3(ipos, 0)).rgb);
    float3 color = RGBToYCgCo(taaCompress(colorRGB));
    float3 colorAvg = color;
    float3 colorVar = color * color;
    [unroll]
    for (int k = 0; k < 8; k++)
    {
        const float3 raw = taaSanitize(gTexColor.Load(int3(clamp(ipos + offset[k], int2(0), maxPos), 0)).rgb);
        const float3 c = RGBToYCgCo(taaCompress(raw));
        colorAvg += c;
        colorVar += c * c;
    }
    colorAvg /= 9.f;
    colorVar /= 9.f;
    const float3 sigma = sqrt(max(0.f, colorVar - colorAvg * colorAvg));
    // The box always contains the current sample: an isolated steady feature (a 1-pixel highlight is an outlier of its own 3x3
    // variance) must not be pulled down by its own history clip.
    const float3 colorMin = min(colorAvg - gColorBoxSigma * sigma, color);
    const float3 colorMax = max(colorAvg + gColorBoxSigma * sigma, color);

#if TAA_CATMULL_ROM
    float3 historyRGB = bicubicSampleCatmullRom(gTexPrevColor, gSampler, prevUV * texDim, texDim);
#else
    float3 historyRGB = gTexPrevColor.SampleLevel(gSampler, prevUV, 0.f).rgb;
#endif
    // The negative lobes of the Catmull-Rom filter must not produce negative radiance.
    float3 history = RGBToYCgCo(taaCompress(taaSanitize(historyRGB)));
    history = taaClipAABB(colorMin, colorMax, colorAvg, history);

    float alpha = gAlpha;
    // Anti-flickering (Karis 2014), as in the Falcor kernel: reduce the blend factor when the history is near the clip box.
    if (gAntiFlicker)
    {
        const float distToClamp = min(abs(colorMin.x - history.x), abs(colorMax.x - history.x));
        alpha = clamp((gAlpha * distToClamp) / max(distToClamp + colorMax.x - colorMin.x, 1e-6f), 0.f, 1.f);
    }
    if (any(prevUV < 0.f) || any(prevUV > 1.f)) alpha = 1.f;
#if TAA_HAS_DEPTH
    {
        const int2 pp = clamp(int2(prevUV * texDim), int2(0), maxPos);
        const float dCur = gTexDepth.Load(int3(ipos, 0)).x;
        const float dPrev = gTexPrevDepth.Load(int3(pp, 0)).x;
        const float rel = abs(dPrev - dCur) / max(dCur, 1e-6f);
        // Smooth ramp over [0.8, 1.2] x threshold: 0 below, 1 above.
        const float disocclusion = gDisocclusionThreshold > 0.f ? smoothstep(0.8f * gDisocclusionThreshold, 1.2f * gDisocclusionThreshold, rel) : 0.f;
        alpha = max(alpha, disocclusion);
    }
#endif
#if TAA_HAS_REACTIVE_MASK
    alpha = max(alpha, saturate(gTexReactiveMask.Load(int3(ipos, 0)).x) * gReactiveStrength);
#endif
    const float3 result = taaExpand(YCgCoToRGB(lerp(history, color, alpha)));
    return float4(result, 1.f);
#else
    // Falcor kernel (unmodified apart from the history fetch option and the extra weights below).
    float3 color = gTexColor.Load(int3(ipos, 0)).rgb;
    color = RGBToYCgCo(color);
    float3 colorAvg = color;
    float3 colorVar = color * color;
    [unroll]
    for (int k = 0; k < 8; k++)
    {
        float3 c = gTexColor.Load(int3(ipos + offset[k], 0)).rgb;
        c = RGBToYCgCo(c);
        colorAvg += c;
        colorVar += c * c;
    }

    float oneOverNine = 1.f / 9.f;
    colorAvg *= oneOverNine;
    colorVar *= oneOverNine;

    float3 sigma = sqrt(max(0.f, colorVar - colorAvg * colorAvg));
    float3 colorMin = colorAvg - gColorBoxSigma * sigma;
    float3 colorMax = colorAvg + gColorBoxSigma * sigma;

#if TAA_CATMULL_ROM
    float3 history = bicubicSampleCatmullRom(gTexPrevColor, gSampler, prevUV * texDim, texDim);
#else
    float3 history = gTexPrevColor.SampleLevel(gSampler, prevUV, 0.f).rgb;
#endif
    history = RGBToYCgCo(history);

    float alpha = gAlpha;

    // Anti-flickering, based on Brian Karis talk @Siggraph 2014
    // https://de45xmedrsdbp.cloudfront.net/Resources/files/TemporalAA_small-59732822.pdf
    // Reduce blend factor when history is near clamping
    if (gAntiFlicker)
    {
        float distToClamp = min(abs(colorMin.x - history.x), abs(colorMax.x - history.x));
        alpha = clamp((gAlpha * distToClamp) / (distToClamp + colorMax.x - colorMin.x), 0.f, 1.f);
    }
#if TAA_HAS_DEPTH
    {
        const int2 pp = clamp(int2(prevUV * texDim), int2(0), maxPos);
        const float dCur = gTexDepth.Load(int3(ipos, 0)).x;
        const float dPrev = gTexPrevDepth.Load(int3(pp, 0)).x;
        const float rel = abs(dPrev - dCur) / max(dCur, 1e-6f);
        const float disocclusion = gDisocclusionThreshold > 0.f ? smoothstep(0.8f * gDisocclusionThreshold, 1.2f * gDisocclusionThreshold, rel) : 0.f;
        alpha = max(alpha, disocclusion);
    }
#endif
#if TAA_HAS_REACTIVE_MASK
    alpha = max(alpha, saturate(gTexReactiveMask.Load(int3(ipos, 0)).x) * gReactiveStrength);
#endif

    history = clamp(history, colorMin, colorMax);
    float3 result = YCgCoToRGB(lerp(history, color, alpha));
    return float4(result, 1.f);
#endif
}
