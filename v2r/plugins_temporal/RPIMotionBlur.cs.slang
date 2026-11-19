/** RPIMotionBlur (port of rpi passes_temporal.py _motion_blur): mean of n bilinear taps along the per-pixel MV over the
 *  shutter interval centred on the current frame, tap k at mv * c_k, c_k = (k/(n-1) - 0.5) shutter. Gather only. */
cbuffer CB
{
    uint2 frameDim;
    uint n;
    uint hasMv;
    float4 cs[4];     // c_k, k < n <= 16
}
Texture2D<float4> src;
Texture2D<float4> mv;
RWTexture2D<float4> dst;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    if (any(p >= dim)) return;
    float2 m = hasMv != 0 ? mv[p].xy : float2(0.f);
    float3 acc = 0.f;
    for (uint k = 0; k < n; k++)
    {
        float c = cs[k >> 2][k & 3];
        acc = acc + warpBorder(src, p, m * c, dim).rgb;
    }
    dst[p] = float4(acc / float(n), 1.f);
}
