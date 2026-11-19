/** RPITrails (port of rpi passes_temporal.py _trails): exponential history feedback; history = previous output,
 *  screen-space or MV-reprojected; mix: (1-d) x + d h, max: max(x, d h); first frame: out = x. */
cbuffer CB
{
    uint2 frameDim;
    uint hasHist;
    uint useMv;       // reproject == "mv" and an mv input is connected
    uint modeMax;
    float decay;
}
Texture2D<float4> src;
Texture2D<float4> hist;
Texture2D<float4> mv;
RWTexture2D<float4> dst;
RWTexture2D<float4> histOut;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    if (any(p >= dim)) return;
    float3 x = src[p].rgb, o = x;
    if (hasHist != 0)
    {
        float3 hp = useMv != 0 ? reproject(hist, mv, p, dim).rgb : hist[p].rgb;
        o = modeMax != 0 ? max(x, decay * hp) : (1.f - decay) * x + decay * hp;
    }
    dst[p] = float4(o, 1.f);
    histOut[p] = float4(o, 1.f);
}
