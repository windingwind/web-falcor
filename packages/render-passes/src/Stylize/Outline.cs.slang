/** Outline (port of rpi passes.py _outline): depth-Laplacian(1/z) + normal-Sobel edges, soft threshold, max-dilation.
 *  Replicate padding for the 3x3 stencils; max-pool ignores out-of-image taps (= torch max_pool2d padding). */
cbuffer CB
{
    uint2 frameDim;
    float threshold;
    int halfK;      // (k-1)/2, k = 2*max(1,round(thickness*scale))-1
    float opacity;
    float color;
    float scale;    // W/512
}
Texture2D<float4> src;
Texture2D<float4> depth;
Texture2D<float4> normal;
RWTexture2D<float4> dst;

int2 cl(int2 q) { return clamp(q, int2(0), int2(frameDim) - 1); }
float iz(int2 q) { return 1.f / (depth[cl(q)].r + 0.02f); }
float3 nrm(int2 q) { return normal[cl(q)].rgb; }

float edgeMask(int2 q)
{
    float c = iz(q);
    float lap = abs(iz(q + int2(0, -1)) + iz(q + int2(-1, 0)) + iz(q + int2(1, 0)) + iz(q + int2(0, 1)) - 4.f * c) / c;
    // Sobel (kernel/8, cross-correlation as F.conv2d), per channel magnitude, summed over channels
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
    if (any(p >= int2(frameDim))) return;
    float m = 0.f;
    for (int dy = -halfK; dy <= halfK; dy++)
        for (int dx = -halfK; dx <= halfK; dx++)
        {
            int2 q = p + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(frameDim))) continue;
            m = max(m, edgeMask(q));
        }
    float3 x = src[p].rgb;
    dst[p] = float4(x * (1.f - opacity * m) + color * opacity * m, 1.f);
}
