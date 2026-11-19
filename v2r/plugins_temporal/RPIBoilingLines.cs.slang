/** RPIBoilingLines (port of rpi passes_temporal.py _boiling): the v1 outline edge mask (depth-Laplacian of 1/z + normal Sobel,
 *  soft threshold, max-dilation; as plugins/Outline) displaced by smooth value noise (cell px, amplitude px at 512), re-drawn
 *  every `hold` frames (seed = t // hold), composited like outline. Mode 0: edge mask; 1: warp mask + composite. */
cbuffer CB
{
    uint2 frameDim;
    uint mode;
    float threshold;
    int halfK;
    float scale;      // W/512
    float opacity;
    float color;
    float amp;        // amplitude * scale (px)
    float cellPx;     // cell * scale (px)
    int seed;         // t // hold
}
Texture2D<float4> src;
Texture2D<float4> depth;
Texture2D<float4> normal;
Texture2D<float4> mask;
RWTexture2D<float4> maskOut;
RWTexture2D<float4> dst;

int2 cl(int2 q) { return clamp(q, int2(0), int2(frameDim) - 1); }
float iz(int2 q) { return 1.f / (depth[cl(q)].r + 0.02f); }
float3 nrm(int2 q) { return normal[cl(q)].rgb; }

float edgeMask(int2 q)
{
    float c = iz(q);
    float lap = abs(iz(q + int2(0, -1)) + iz(q + int2(-1, 0)) + iz(q + int2(1, 0)) + iz(q + int2(0, 1)) - 4.f * c) / c;
    float3 gx = (-nrm(q + int2(-1, -1)) + nrm(q + int2(1, -1)) - 2.f * nrm(q + int2(-1, 0)) + 2.f * nrm(q + int2(1, 0))
                 - nrm(q + int2(-1, 1)) + nrm(q + int2(1, 1))) / 8.f;
    float3 gy = (-nrm(q + int2(-1, -1)) - 2.f * nrm(q + int2(0, -1)) - nrm(q + int2(1, -1))
                 + nrm(q + int2(-1, 1)) + 2.f * nrm(q + int2(0, 1)) + nrm(q + int2(1, 1))) / 8.f;
    float3 mag = sqrt(gx * gx + gy * gy + 1e-12f);
    float sob = mag.x + mag.y + mag.z;
    float e = max(lap * 4.f, max(sob / 2.f - 0.1f, 0.f) / scale);
    return 1.f / (1.f + exp(-(e - threshold) / (0.15f * threshold)));
}

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    if (any(p >= dim)) return;
    if (mode == 0)
    {
        float m = 0.f;
        for (int dy = -halfK; dy <= halfK; dy++)
            for (int dx = -halfK; dx <= halfK; dx++)
            {
                int2 q = p + int2(dx, dy);
                if (any(q < 0) || any(q >= dim)) continue;
                m = max(m, edgeMask(q));
            }
        // torch: m = 1 - outline(ones, opacity 1, color 0)[:, :1] = 1 - ((1 - m) + 0)
        maskOut[p] = float4(1.f - (1.f - m), 0.f, 0.f, 1.f);
        return;
    }
    float nx = valueNoise(p, cellPx, 2 * seed + 101) * 2.f - 1.f;
    float ny = valueNoise(p, cellPx, 2 * seed + 102) * 2.f - 1.f;
    float2 off = float2(nx * amp / float(dim.x), ny * amp / float(dim.y));
    float m = warpBorder(mask, p, off, dim).x;
    float3 x = src[p].rgb;
    dst[p] = float4(x * (1.f - opacity * m) + (color * opacity) * m, 1.f);
}
