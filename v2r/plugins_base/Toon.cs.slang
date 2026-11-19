/** Toon (port of rpi passes.py _toon): shading-quantised colour. out = src * clamp((q+0.05)/(t+0.05), 0, 4),
 *  t = clamp(shading,0,1), q = soft staircase (k + sigmoid((f-0.5)/softness)) / levels. */
cbuffer CB
{
    uint2 frameDim;
    float levels;
    float softness;
}
Texture2D<float4> src;
Texture2D<float4> shading;
RWTexture2D<float4> dst;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint2 p = tid.xy;
    if (any(p >= frameDim)) return;
    float4 x = src[p];
    float t = clamp(shading[p].r, 0.f, 1.f);
    float y = t * levels;
    float k = floor(min(y, levels - 1e-4f));
    float f = y - k;
    float q = (k + 1.f / (1.f + exp(-(f - 0.5f) / softness))) / levels;
    float g = clamp((q + 0.05f) / (t + 0.05f), 0.f, 4.f);
    dst[p] = float4(x.rgb * g, 1.f);
}
