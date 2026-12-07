// Equal-area octahedral luminance hierarchy for SampledSkyGGX environment MIS (A383, Clarberg 2008 / Cycles / pbrt-v4).
#include "Utils/Math/MathConstants.slangh"
import Utils.Math.MathHelpers;

cbuffer CB
{
    uint gSize;
    uint gClear;
};

RWTexture2D<float> gOutput;
#if REDUCE_IMPORTANCE
Texture2D<float> gPrevious;
#else
TextureCube<float4> gSky;
SamplerState gSampler;
#endif

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint2 p = id.xy;
    if (any(p >= gSize)) return;
#if REDUCE_IMPORTANCE
    const uint2 q = 2u * p;
    gOutput[p] = 0.25f * (gPrevious.Load(int3(q, 0)) + gPrevious.Load(int3(q + uint2(1u, 0u), 0))
                        + gPrevious.Load(int3(q + uint2(0u, 1u), 0)) + gPrevious.Load(int3(q + uint2(1u, 1u), 0)));
#else
    float luminance = 0.f;
    if (gClear == 0u)
    {
        // 2x2 stratified sub-cell probes cover the bilinear cubemap footprint of compact solar peaks.
        const float invSize = 1.f / float(gSize);
        float sumLum = 0.f;
        [unroll]
        for (uint sy = 0u; sy < 2u; ++sy)
        {
            [unroll]
            for (uint sx = 0u; sx < 2u; ++sx)
            {
                const float2 uv = (float2(p) + float2(0.25f + 0.5f * float(sx), 0.25f + 0.5f * float(sy))) * invSize;
                const float3 dir = oct_to_ndir_equal_area_unorm(uv);
                const float3 rgb = max(float3(0.f), gSky.SampleLevel(gSampler, dir, 0.f).rgb);
                const float lum = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
                if (isfinite(lum)) sumLum += lum;
            }
        }
        luminance = 0.25f * sumLum;
    }
    gOutput[p] = luminance;
#endif
}
