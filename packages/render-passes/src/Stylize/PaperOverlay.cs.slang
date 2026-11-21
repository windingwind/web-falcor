/** Clean-room paper texture: correlated horizontal fibres and fine grain. */
cbuffer CB
{
    uint2 gFrameDim;
    float gStrength;
    float gScale;
    uint gSeed;
    float3 gTint;
#ifdef PAPER_RELIEF_SCALED
    float gRelief; ///< Amplitude of the fibre and grain relief (only in the scaled variant; the default is 1).
#endif
};
Texture2D<float4> gSrc;
RWTexture2D<float4> gDst;

float hashPaper(uint2 pixel)
{
    uint value = pixel.x * 1973u + pixel.y * 9277u + gSeed * 26699u;
    value = (value ^ (value >> 16)) * 2246822519u;
    return float(value >> 8) * (1.f / 16777216.f);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gSrc[pixel];
    const uint2 fine = uint2(floor(float2(pixel) / gScale));
    const uint2 fibres = uint2(floor(float2(pixel) / (float2(9.f, 1.8f) * gScale)));
#ifdef PAPER_RELIEF_SCALED
    // Compiled only for relief != 1: an extra multiply changes how the compiler fuses this expression, so the default
    // variant keeps the original source and with it the original bytes.
    const float relief = gRelief * (0.16f * (hashPaper(fine) - 0.5f) + 0.12f * (hashPaper(fibres) - 0.5f));
#else
    const float relief = 0.16f * (hashPaper(fine) - 0.5f) + 0.12f * (hashPaper(fibres) - 0.5f);
#endif
    const float3 paper = max(float3(0.f), gTint * (1.f + relief));
    gDst[pixel] = float4(lerp(source.rgb, source.rgb * paper, gStrength), source.a);
}
