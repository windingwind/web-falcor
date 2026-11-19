/** RPIGrainT (port of rpi passes_temporal.py _grain_t): Gaussian lattice-hash noise re-seeded every `hold` frames
 *  (seed = 1000 + t // hold, 4 channels), mono/chroma mix, separable Gaussian blur (replicate), normalised by its global
 *  (unbiased) std, out = max(x + amount n, 0).
 *  Modes: 0 noise, 1 blur-h, 2 blur-v, 3 partial sum, 4 mean, 5 partial sum of squared deviations, 6 std, 7 apply. */
cbuffer CB
{
    uint2 frameDim;
    uint2 partDim;
    uint mode;
    int seed;
    float chroma;
    float sigma;
    int radius;
    float amount;
}
Texture2D<float4> src;
Texture2D<float4> inA;
Texture2D<float4> part;
Texture2D<float4> stat;
RWTexture2D<float4> outA;
RWTexture2D<float4> partOut;
RWTexture2D<float4> statOut;

float3 blur1d(int2 p, int2 dir, int2 dim)
{
    float wsum = 0.f;
    for (int t = -radius; t <= radius; t++) { float u = float(t) / sigma; wsum += exp(-0.5f * (u * u)); }
    float3 acc = 0.f;
    for (int t = -radius; t <= radius; t++)
    {
        float u = float(t) / sigma;
        float w = exp(-0.5f * (u * u)) / wsum;
        acc += w * inA[clamp(p + dir * t, int2(0), dim - 1)].rgb;
    }
    return acc;
}

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint li: SV_GroupIndex)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    const float N = 3.f * float(frameDim.x) * float(frameDim.y);
    if (mode == 3 || mode == 5)
    {
        float v = 0.f;
        if (all(p < dim))
        {
            float3 c = inA[p].rgb;
            if (mode == 5) { float mu = stat[int2(0)].x; c = (c - mu) * (c - mu); }
            v = c.r + c.g + c.b;
        }
        float s = groupSum(li, v);
        if (li == 0) partOut[int2(gid.xy)] = float4(s, 0.f, 0.f, 0.f);
        return;
    }
    if (mode == 4 || mode == 6)
    {
        float v = 0.f;
        uint np = partDim.x * partDim.y;
        for (uint i = li; i < np; i += 256u) v += part[int2(i % partDim.x, i / partDim.x)].x;
        float s = groupSum(li, v);
        if (li == 0)
        {
            if (mode == 4) statOut[int2(0)] = float4(s / N, 0.f, 0.f, 0.f);
            else { float sd = sqrt(s / (N - 1.f)); statOut[int2(0)] = float4(stat[int2(0)].x, max(sd, 1e-6f), 0.f, 0.f); }
        }
        return;
    }
    if (any(p >= dim)) return;
    if (mode == 0)
    {
        int s0 = seed * 7;
        float n0 = gaussNoise(p, s0);
        float3 nc = float3(gaussNoise(p, s0 + 2), gaussNoise(p, s0 + 4), gaussNoise(p, s0 + 6));
        outA[p] = float4((1.f - chroma) * n0 + chroma * nc, 1.f);
    }
    else if (mode == 1) outA[p] = float4(blur1d(p, int2(1, 0), dim), 1.f);
    else if (mode == 2) outA[p] = float4(blur1d(p, int2(0, 1), dim), 1.f);
    else
    {
        float sd = stat[int2(0)].y;
        float3 n = inA[p].rgb / sd;
        outA[p] = float4(max(src[p].rgb + amount * n, float3(0.f)), 1.f);
    }
}
