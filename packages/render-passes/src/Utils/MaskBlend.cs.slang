// MaskBlendMode in MaskBlend.ts
static const uint kAdd = 1;
static const uint kMultiply = 2;

cbuffer CB
{
    uint2 gFrameDim;
    uint gMode;
    float gFeather;
    uint gInvert;
};

Texture2D<float4> gA;
Texture2D<float4> gB;
Texture2D<float4> gMask;
RWTexture2D<float4> gDst;

float coverage(int2 pixel)
{
    if (gFeather == 0.f) return saturate(gMask[pixel].r);

    // Integrate a square centered on this pixel. Fractional radii weight the outer
    // texels by their overlap with the footprint. Repeat edge texels at the frame boundary.
    const int radius = int(ceil(gFeather));
    const int2 last = int2(gFrameDim) - 1;
    float total = 0.f;
    float weightSum = 0.f;
    for (int y = -radius; y <= radius; ++y)
    {
        const float wy = saturate(gFeather + 1.f - float(abs(y)));
        for (int x = -radius; x <= radius; ++x)
        {
            const float weight = wy * saturate(gFeather + 1.f - float(abs(x)));
            const int2 tap = clamp(pixel + int2(x, y), int2(0), last);
            total += weight * saturate(gMask[tap].r);
            weightSum += weight;
        }
    }
    return total / weightSum;
}

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pixel = tid.xy;
    if (any(pixel >= gFrameDim)) return;

    const float mask = coverage(int2(pixel));
    const float factor = gInvert != 0 ? 1.f - mask : mask;
    const float4 base = gA[pixel];
    if (factor == 0.f)
    {
        gDst[pixel] = base;
        return;
    }

    float4 blended = gB[pixel];
    if (gMode == kAdd) blended.rgb = base.rgb + blended.rgb;
    if (gMode == kMultiply) blended.rgb = base.rgb * blended.rgb;
    gDst[pixel] = factor == 1.f ? blended : lerp(base, blended, factor);
}
