/**
 * ApertureBokeh, prepare kernel: the scatter source of the gather and the largest CoC radius of every tile.
 *
 * The scatter source holds rgb = the colour each pixel scatters (with optional highlight emphasis) and a = its signed
 * CoC clamped to +-maxCoC. One thread group covers one tile and reduces the clamped radii in group-shared memory.
 *
 * Highlight emphasis: spreading a highlight over a footprint of area A divides its brightness by A, so after tone mapping
 * defocused highlights of moderate HDR values fade and their shapes stop reading. Emphasis multiplies the scattered
 * colour of pixels brighter than the threshold by up to 1 + gain:
 *     factor = 1 + gain * saturate((luminance - threshold) / threshold) * saturate((radius - 0.5) / kEmphasisRampPixels).
 * It reaches full strength at twice the threshold and only on pixels that actually spread (radius above half a pixel),
 * so in-focus pixels are scattered unchanged.
 */
import RenderPasses.Camera.ApertureFootprint;
import RenderPasses.Camera.BokehTiling;

static const uint kTileThreads = kTileSize * kTileSize;
// Rec. 709 luminance weights (linear HDR input).
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);
// Emphasis fades in over the first two pixels of spread, so it does not switch on abruptly at the focal plane.
static const float kEmphasisRampPixels = 2.f;

cbuffer CB
{
    uint2 gFrameDim;
    float gMaxCoC;
    float gHighlightGain;
    float gHighlightThreshold;
};

Texture2D<float4> gColor;
Texture2D<float2> gCocField;
RWTexture2D<float4> gScatterSource;
RWTexture2D<float> gTileMax;

groupshared float sTileRadius[kTileThreads];

/** Factor applied to the scattered colour of a pixel; exactly 1 for pixels that do not spread. */
float highlightEmphasis(float3 color, float radius)
{
    const float brightness = saturate((dot(color, kLuminanceWeights) - gHighlightThreshold) / gHighlightThreshold);
    const float spread = saturate((radius - kMinimumFootprintRadius) / kEmphasisRampPixels);
    return 1.f + gHighlightGain * brightness * spread;
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint3 groupId: SV_GroupID, uint groupIndex: SV_GroupIndex)
{
    const uint2 pixel = threadId.xy;
    float radius = 0.f;
    if (all(pixel < gFrameDim))
    {
        const float coc = clamp(gCocField[pixel].x, -gMaxCoC, gMaxCoC);
        radius = abs(coc);
        const float4 color = gColor[pixel];
        gScatterSource[pixel] = float4(color.rgb * highlightEmphasis(color.rgb, radius), coc);
    }

    // Every thread of the group takes part in the reduction (barriers need uniform control flow); pixels outside the
    // frame contribute radius 0.
    sTileRadius[groupIndex] = radius;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kTileThreads / 2; stride > 0; stride >>= 1)
    {
        if (groupIndex < stride) sTileRadius[groupIndex] = max(sTileRadius[groupIndex], sTileRadius[groupIndex + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (groupIndex == 0) gTileMax[groupId.xy] = sTileRadius[0];
}
