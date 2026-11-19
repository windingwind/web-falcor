/** RPITaa (port of rpi passes_temporal.py _taa): Halton(2,3) sub-pixel jitter of the current frame, MV-reprojected history,
 *  3x3 clamp (none / min-max / variance mean +- gamma std, replicate padding), out = lerp(hist_c, cur, a),
 *  a = alpha + (1 - alpha) disocc; first frame of a clip: out = cur. */
cbuffer CB
{
    uint2 frameDim;
    uint mode;        // 0 jitter: curOut = warp(src, jitterOff); 1 resolve
    uint hasHist;
    float2 jitterOff; // fraction of W/H
    uint hasMv;
    uint hasDisocc;
    uint clampMode;   // 0 none, 1 minmax, 2 variance
    float alpha;
    float gamma;
}
Texture2D<float4> src;
Texture2D<float4> cur;
Texture2D<float4> hist;
Texture2D<float4> mv;
Texture2D<float4> disocc;
RWTexture2D<float4> curOut;
RWTexture2D<float4> dst;
RWTexture2D<float4> histOut;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    if (any(p >= dim)) return;
    if (mode == 0) { curOut[p] = float4(warpBorder(src, p, jitterOff, dim).rgb, 1.f); return; }
    float3 c = cur[p].rgb;
    float3 o = c;
    if (hasHist != 0)
    {
        float2 m = hasMv != 0 ? mv[p].xy : float2(0.f);
        float3 hp = warpBorder(hist, p, m, dim).rgb;
        float3 hc = hp;
        if (clampMode != 0)
        {
            float3 lo = float3(1e30f), hi = float3(-1e30f), s1 = float3(0.f), s2 = float3(0.f);
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                {
                    float3 v = cur[clamp(p + int2(dx, dy), int2(0), dim - 1)].rgb;
                    lo = min(lo, v); hi = max(hi, v); s1 += v; s2 += v * v;
                }
            if (clampMode == 2)
            {
                float3 mu = s1 / 9.f;
                float3 sd = sqrt(max(s2 / 9.f - mu * mu, float3(0.f)) + 1e-8f);
                lo = mu - gamma * sd; hi = mu + gamma * sd;
            }
            hc = max(min(hp, hi), lo);
        }
        float a = alpha;
        float d = hasDisocc != 0 ? disocc[p].x : 0.f;
        a = a + (1.f - a) * d;
        o = hc + a * (c - hc);
    }
    dst[p] = float4(o, 1.f);
    histOut[p] = float4(o, 1.f);
}
