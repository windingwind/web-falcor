/** Bloom (port of rpi passes.py _bloom): relu(x-thr) -> 4x4 avg-pool -> 3 separable Gaussians (sigma r/4, r/2, r,
 *  replicate padding, radius ceil(3 sigma)+1) -> mean -> bilinear upsample (align_corners=False) -> x + intensity * bloom.
 *  One shader, four modes (selected by CB.mode). */
cbuffer CB
{
    uint2 frameDim;   // output (full) size
    uint2 smallDim;   // W/4, H/4
    uint mode;        // 0 down, 1 blur-h, 2 blur-v, 3 combine
    float threshold;
    float intensity;
    float sigma;
}
Texture2D<float4> src;    // full-res colour
Texture2D<float4> inA;    // stage input
Texture2D<float4> b0;
Texture2D<float4> b1;
Texture2D<float4> b2;
RWTexture2D<float4> outT; // stage output

float3 blur1d(int2 p, int2 dir, int2 dim)
{
    float s = max(sigma, 0.3f);
    int R = int(ceil(3.f * s)) + 1;
    float3 acc = 0.f; float wsum = 0.f;
    for (int t = -R; t <= R; t++)
    {
        float w = exp(-0.5f * (float(t) / s) * (float(t) / s));
        int2 q = clamp(p + dir * t, int2(0), dim - 1);
        acc += w * inA[q].rgb; wsum += w;
    }
    return acc / wsum;
}

float3 fetchMean(int2 q) { return (b0[q].rgb + b1[q].rgb + b2[q].rgb) / 3.f; }

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    if (mode == 0)
    {
        if (any(p >= int2(smallDim))) return;
        float3 a = 0.f;
        for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) a += max(src[p * 4 + int2(i, j)].rgb - threshold, 0.f);
        outT[p] = float4(a / 16.f, 1.f);
    }
    else if (mode == 1 || mode == 2)
    {
        if (any(p >= int2(smallDim))) return;
        outT[p] = float4(blur1d(p, mode == 1 ? int2(1, 0) : int2(0, 1), int2(smallDim)), 1.f);
    }
    else
    {
        if (any(p >= int2(frameDim))) return;
        float2 sc = float2(smallDim) / float2(frameDim);
        float2 c = max((float2(p) + 0.5f) * sc - 0.5f, 0.f);
        int2 i0 = int2(floor(c)); float2 f = c - float2(i0);
        int2 i1 = min(i0 + 1, int2(smallDim) - 1); i0 = min(i0, int2(smallDim) - 1);
        float3 v = lerp(lerp(fetchMean(i0), fetchMean(int2(i1.x, i0.y)), f.x), lerp(fetchMean(int2(i0.x, i1.y)), fetchMean(i1), f.x), f.y);
        outT[p] = float4(src[p].rgb + intensity * v, 1.f);
    }
}
