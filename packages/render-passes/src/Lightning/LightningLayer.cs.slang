/** Seeded bolt polylines supplied in world space; no history or random GPU atomics. */
cbuffer CB
{
    uint2 gFrameDim;
    uint gSegmentCount;
    float gFlash;
    float gWidth;
    float gIntensity;
    float3 gColour;
    float3 gCameraPosition;
    float3 gCameraForward;
    float4 gProjection0;
    float4 gProjection1;
    float4 gProjection2;
    float4 gProjection3;
    float gPixelsAtUnitDepth;
};
StructuredBuffer<float4> gSegments;
Texture2D<float4> gPosW;
RWTexture2D<float4> gColor;
RWTexture2D<float4> gDepth;
RWTexture2D<float4> gFlashSignal;

float3 projectPoint(float3 world)
{
    const float4 point = float4(world, 1.f);
    const float clipW = dot(gProjection3, point);
    const float2 ndc = float2(dot(gProjection0, point), dot(gProjection1, point)) / max(clipW, 1e-6f);
    return float3((ndc.x * 0.5f + 0.5f) * gFrameDim.x,
                  (0.5f - ndc.y * 0.5f) * gFrameDim.y,
                  dot(world - gCameraPosition, gCameraForward));
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 surface = gPosW[pixel];
    const float surfaceDepth = surface.w != 0.f ? dot(surface.xyz - gCameraPosition, gCameraForward) : 3.4e38f;
    float emission = 0.f;
    float nearest = 3.4e38f;
    if (gFlash > 0.f && gIntensity > 0.f)
    {
        for (uint segment = 0; segment < gSegmentCount; segment++)
        {
            const float4 endpointA = gSegments[segment * 2];
            const float4 endpointB = gSegments[segment * 2 + 1];
            const float3 a = projectPoint(endpointA.xyz), b = projectPoint(endpointB.xyz);
            if (min(a.z, b.z) <= 0.05f) continue;
            const float2 direction = b.xy - a.xy;
            const float along = saturate(dot(float2(pixel) + 0.5f - a.xy, direction) / max(dot(direction, direction), 1e-6f));
            const float depth = lerp(a.z, b.z, along);
            if (depth >= surfaceDepth) continue;
            const float distance = length(float2(pixel) + 0.5f - lerp(a.xy, b.xy, along));
            const float width = max(0.7f, gWidth * gPixelsAtUnitDepth / depth);
            const float core = exp(-distance * distance / (width * width));
            const float glow = 0.15f * exp(-distance * distance / (width * width * 16.f));
            const float contribution = endpointA.w * (core + glow);
            emission = max(emission, contribution);
            if (contribution > 0.001f) nearest = min(nearest, depth);
        }
    }
    const float energy = emission * gFlash * max(gIntensity, 0.f);
    gColor[pixel] = float4(gColour * energy, saturate(energy));
    gDepth[pixel] = float4(nearest, 0.f, 0.f, 1.f);
    gFlashSignal[pixel] = float4(gFlash, gFlash, gFlash, 1.f);
}
