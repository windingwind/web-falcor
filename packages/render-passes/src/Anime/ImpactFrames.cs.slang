/** Original impact accents. Enum values mirror ImpactFrameMode in the host. */
cbuffer CB
{
    uint2 gDimensions;
    uint gMode;
    float gIntensity;
    uint gHasMask;
};
Texture2D<float4> gSource;
Texture2D<float4> gPosition;
Texture2D<float4> gMask;
RWTexture2D<float4> gDestination;

static const uint kWhiteFlash = 0;
static const uint kBlackOnWhite = 1;
static const uint kWhiteOnBlack = 2;
static const uint kInvert = 3;

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 source = gSource[pixel];
    // Direct copy preserves signed zero and alpha outside the event.
    if (gIntensity == 0.f)
    {
        gDestination[pixel] = source;
        return;
    }
    float3 accent = float3(1.f);
    if (gMode == kBlackOnWhite || gMode == kWhiteOnBlack)
    {
        const float foreground = gHasMask != 0 ? saturate(gMask[pixel].r) : (gPosition[pixel].w != 0.f ? 1.f : 0.f);
        const float level = gMode == kBlackOnWhite ? 1.f - foreground : foreground;
        accent = float3(level);
    }
    else if (gMode == kInvert) accent = 1.f - saturate(source.rgb);
    gDestination[pixel] = float4(lerp(source.rgb, accent, gIntensity), source.a);
}
