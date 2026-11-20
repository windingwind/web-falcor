/** Original two-scale film-scatter approximation, operating on linear HDR color. */
cbuffer CB
{
    uint2 gDimensions;
    float gStrength;
    float gThreshold;
    float gKnee;
    float gRadiusPixels;
    float3 gTint;
    uint gHasMask;
};
Texture2D<float4> gSource;
Texture2D<float4> gInput;
Texture2D<float4> gExtracted;
Texture2D<float4> gMask;
RWTexture2D<float4> gOutput;
// Three standard deviations at the host's maximum wide radius of 16 pixels.
static const int kHalfKernelWidth = 48;
static const float kNarrowScale = 0.35f;
static const float kNarrowFraction = 0.7f;
static const float kMinimumSigma = 0.5f;

float3 extractEnergy(uint2 pixel)
{
    const float3 color = max(gSource[pixel].rgb, 0.f);
    const float brightness = max(color.r, max(color.g, color.b));
    const float selection = gHasMask != 0 ? saturate(gMask[pixel].r) : 1.f;
    // A smooth transition above the threshold leaves ordinary dark tones alone.
    const float response = gKnee > 0.f ? smoothstep(gThreshold, gThreshold + gKnee, brightness) : (brightness > gThreshold ? 1.f : 0.f);
    return color * response * selection * gTint;
}

[numthreads(16, 16, 1)]
void extract(uint3 thread : SV_DispatchThreadID)
{
    if (any(thread.xy >= gDimensions)) return;
    gOutput[thread.xy] = float4(extractEnergy(thread.xy), 0.f);
}

float3 scatter(uint2 pixel, int2 axis)
{
    const float narrowSigma = max(gRadiusPixels * kNarrowScale, kMinimumSigma);
    float3 narrow = 0.f;
    float3 wide = 0.f;
    float narrowWeight = 0.f;
    float wideWeight = 0.f;
    const int support = int(ceil(3.f * gRadiusPixels));
    for (int offset = -kHalfKernelWidth; offset <= kHalfKernelWidth; ++offset)
    {
        if (abs(offset) > support) continue;
        const float distance = float(offset);
        const float w0 = exp(-0.5f * distance * distance / (narrowSigma * narrowSigma));
        const float w1 = exp(-0.5f * distance * distance / (gRadiusPixels * gRadiusPixels));
        const uint2 samplePixel = uint2(clamp(int2(pixel) + axis * offset, int2(0), int2(gDimensions) - 1));
        const float3 value = gInput[samplePixel].rgb;
        narrow += value * w0;
        wide += value * w1;
        narrowWeight += w0;
        wideWeight += w1;
    }
    return lerp(wide / wideWeight, narrow / narrowWeight, kNarrowFraction);
}

[numthreads(16, 16, 1)]
void blurHorizontal(uint3 thread : SV_DispatchThreadID)
{
    if (any(thread.xy >= gDimensions)) return;
    gOutput[thread.xy] = float4(scatter(thread.xy, int2(1, 0)), 0.f);
}

[numthreads(16, 16, 1)]
void blurVertical(uint3 thread : SV_DispatchThreadID)
{
    if (any(thread.xy >= gDimensions)) return;
    gOutput[thread.xy] = float4(scatter(thread.xy, int2(0, 1)), 0.f);
}

[numthreads(16, 16, 1)]
void composite(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 source = gSource[pixel];
    // Redistribute extracted warm energy: a uniform field is an exact fixed point
    // up to floating rounding, and the highlight core is not brightened twice.
    gOutput[pixel] = float4(source.rgb + gStrength * (gInput[pixel].rgb - gExtracted[pixel].rgb), source.a);
}
