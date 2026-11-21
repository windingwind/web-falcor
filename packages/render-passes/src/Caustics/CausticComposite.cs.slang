/**
 * Caustics resolve and composite kernels (see Caustics.ts; CausticsOptics.ts is the CPU model).
 * Entry points, in frame order (after CausticPhotons.cs.slang has filled the flux counters):
 *  resolve   (per map cell): fixed-point counts x irradiance per count -> caustic irradiance map (rgb, a = 1);
 *  composite (per pixel)   : a pixel whose posW lies in the receiver slab looks up the map bilinearly at its planar
 *                            position and adds Lambertian radiance strength x albedo x E / pi to `color`.
 * Pixels without geometry, outside the receiver slab, with zero caustic irradiance or at strength 0 copy `color` bit
 * for bit. Neither kernel keeps state between frames.
 */
#include "Utils/Math/MathConstants.slangh"

cbuffer CB
{
    uint2 gFrameDim;
    uint gResolution;              ///< map cells per side
    float gStrength;               ///< multiplies the added radiance; 0 = copy
    float3 gTangent;               ///< receiver plane frame (WaterSurface's basis for upAxis)
    float gPlaneHeight;
    float3 gBitangent;
    float gReceiverBelow;
    float3 gUp;
    float gReceiverAbove;
    float2 gRegionMin;             ///< planar corner of the receiver rectangle
    float2 gRegionSize;
    float3 gIrradiancePerCount;    ///< E cos(theta) A_tile / (A_cell x fixed-point scale), per channel
    uint gHasIrradiance;           ///< 1 = the irradiance output is bound
};

StructuredBuffer<uint> gFlux;      ///< 3 counters per map cell, from CausticPhotons
RWTexture2D<float4> gMapOut;       ///< resolve: caustic irradiance per cell
Texture2D<float4> gMap;            ///< composite: the resolved map
Texture2D<float4> gColor;
Texture2D<float4> gPosW;           ///< scene world position; w = 0 without geometry
Texture2D<float4> gAlbedo;         ///< diffuse albedo (GBuffer diffuseOpacity rgb)
RWTexture2D<float4> gOutput;
RWTexture2D<float4> gIrradiance;   ///< optional: caustic irradiance per pixel (0 outside receivers)

[numthreads(16, 16, 1)]
void resolve(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 cell = threadId.xy;
    if (any(cell >= uint2(gResolution))) return;
    const uint index = 3 * (cell.y * gResolution + cell.x);
    const float3 counts = float3(gFlux[index], gFlux[index + 1], gFlux[index + 2]);
    gMapOut[cell] = float4(counts * gIrradiancePerCount, 1.f);
}

/** Map value at a continuous map position (cell centres at + 0.5), bilinear between cell centres, clamped at the edge. */
float3 mapLookup(const float2 position)
{
    const float2 last = float2(gResolution - 1);
    const float2 coordinate = clamp(position - 0.5f, float2(0.f), last);
    const float2 lower = floor(coordinate);
    const float2 fraction = coordinate - lower;
    const int2 c0 = int2(lower);
    const int2 c1 = min(c0 + 1, int2(gResolution - 1));
    const float3 v00 = gMap[int2(c0.x, c0.y)].rgb;
    const float3 v10 = gMap[int2(c1.x, c0.y)].rgb;
    const float3 v01 = gMap[int2(c0.x, c1.y)].rgb;
    const float3 v11 = gMap[int2(c1.x, c1.y)].rgb;
    return lerp(lerp(v00, v10, fraction.x), lerp(v01, v11, fraction.x), fraction.y);
}

/** Caustic irradiance at a world point; 0 outside the receiver slab. */
float3 causticIrradiance(const float3 position)
{
    const float2 local = float2(dot(position, gTangent), dot(position, gBitangent)) - gRegionMin;
    const float height = dot(position, gUp) - gPlaneHeight;
    if (any(local < 0.f) || any(local >= gRegionSize) || height < -gReceiverBelow || height > gReceiverAbove) return float3(0.f);
    return mapLookup(local / gRegionSize * float(gResolution));
}

[numthreads(16, 16, 1)]
void composite(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 color = gColor[pixel];
    const float4 position = gPosW[pixel];
    const float3 irradiance = position.w != 0.f ? causticIrradiance(position.xyz) : float3(0.f);
    if (gHasIrradiance != 0) gIrradiance[pixel] = float4(irradiance, 0.f);
    // No caustic light or strength 0: copy, so untouched pixels stay bit-identical (the sum would add +0 anyway, but
    // an explicit copy also keeps -0 and NaN payloads of the input).
    if (gStrength == 0.f || all(irradiance == 0.f))
    {
        gOutput[pixel] = color;
        return;
    }
    const float3 radiance = gStrength * gAlbedo[pixel].rgb * irradiance * M_1_PI;
    gOutput[pixel] = float4(color.rgb + radiance, color.a);
}
