/** RPIAutoExposure (port of rpi passes_temporal.py _auto_exposure): la = mean log(1e-4 + L); a_t = a_{t-1} + (la - a_{t-1})
 *  (1 - exp(-speed/fps)), a_0 = la; EV = clamp(log2 key - a_t / ln 2, +-limit); out = x 2^(strength EV).
 *  Mode 0: per-group partial sums; 1: final reduce + adaptation (state a in a 1x1 ping-pong history texture); 2: apply.
 *  Everything stays on the GPU (no readback). */
cbuffer CB
{
    uint2 frameDim;
    uint2 partDim;
    uint mode;
    uint hasHist;
    float speed;
    float fps;
    float key;
    float limit;
    float strength;
}
Texture2D<float4> src;
Texture2D<float4> part;
Texture2D<float4> aPrev;
Texture2D<float4> stat;
RWTexture2D<float4> partOut;
RWTexture2D<float4> aNext;
RWTexture2D<float4> dst;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint li: SV_GroupIndex)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    if (mode == 0)
    {
        float v = all(p < dim) ? log(lumRPI(src[p].rgb) + 1e-4f) : 0.f;
        float s = groupSum(li, v);
        if (li == 0) partOut[int2(gid.xy)] = float4(s, 0.f, 0.f, 0.f);
        return;
    }
    if (mode == 1)
    {
        float v = 0.f;
        uint np = partDim.x * partDim.y;
        for (uint i = li; i < np; i += 256u) v += part[int2(i % partDim.x, i / partDim.x)].x;
        float s = groupSum(li, v);
        if (li == 0)
        {
            float la = s / float(frameDim.x * frameDim.y);
            float a = la;
            if (hasHist != 0)
            {
                float a0 = aPrev[int2(0)].x;
                float k = 1.f - exp(-speed / fps);
                a = a0 + (la - a0) * k;
            }
            float ev = max(min(log2(key) - a / 0.6931472f, limit), -limit);
            aNext[int2(0)] = float4(a, exp2(strength * ev), la, ev);
        }
        return;
    }
    if (any(p >= dim)) return;
    dst[p] = float4(src[p].rgb * stat[int2(0)].y, 1.f);
}
