#include "RenderPasses/Glass/GlassWaveRecords.slangh"
cbuffer CB { uint2 gTileOrigin; uint2 gFrameDim; uint gRoughRays; };
StructuredBuffer<uint4> gRecords;
StructuredBuffer<float4> gLitHits;
Texture2D<float4> gColor;
RWTexture2D<float4> gOutput;
#if is_valid_gTransmission
RWTexture2D<float> gTransmission;
#endif
#if is_valid_gRefractedPixel
RWTexture2D<float2> gRefractedPixel;
#endif
#if ROUGH_BLUR
RWTexture2D<float4> gBlurPartial;
RWTexture2D<float4> gBlurFactor;
RWTexture2D<float4> gBlurBackground;
#endif

float3 resolveReceiver(uint pixel, uint slot)
{
    const uint rec = receiverAddress(pixel, gRoughRays, slot);
    const uint4 header = gRecords[rec+4u];
    if (header.w == 0u) return asfloat(header.xyz);
    float4 diffuse = asfloat(gRecords[rec]);
    float4 specular = asfloat(gRecords[rec+1u]);
    const float4 additive = asfloat(gRecords[rec+2u]);
    if (header.w >= 2u)
    {
        const float3 baseAlbedo = asfloat(gRecords[rec+3u].xyz);
        float3 lobes[2];
        for (uint lobe = 0u; lobe < 2u; ++lobe)
        {
            const uint addr = lobeAddress(rec, lobe);
            float3 local = float3(0.f);
            if (gRecords[addr+1u].w != 0u)
                local = asfloat(gRecords[addr+2u].xyz) * gLitHits[lightingAddress(pixel, gRoughRays, slot, lobe)].xyz;
            lobes[lobe] = asfloat(gRecords[addr+3u].xyz) + local + asfloat(gRecords[addr+4u].xyz);
        }
        const float share = additive.w;
        const float3 coat = share * lobes[1];
        if (header.w == 3u)
        {
            diffuse.xyz *= 1.f - share;
            specular.xyz = (1.f - share) * (specular.xyz + lobes[0] * baseAlbedo) + coat;
        }
        else specular.xyz += (lobes[0] * max(baseAlbedo - share, float3(0.f)) + coat) * specular.w;
    }
    return diffuse.xyz * diffuse.w + specular.xyz + additive.xyz;
}

float3 resolvePath(uint pixel, uint path, uint count, float3 constantRadiance)
{
    if (count == 0u) return constantRadiance;
    const uint first = path * gRoughRays;
    float3 sum = resolveReceiver(pixel, first);
    for (uint ray = 1u; ray < count; ++ray) sum += resolveReceiver(pixel, first + ray);
    return count == 1u ? sum : sum / float(count);
}

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pixel = gTileOrigin + tid.xy;
    if (any(pixel >= gFrameDim)) return;
    const uint i = tid.y * kTileWidth + tid.x;
    const uint rec = pixelAddress(i, gRoughRays);
    const uint4 header = gRecords[rec];
    const float4 color = gColor[pixel];
    if (header.x == 0u)
    {
        gOutput[pixel] = color;
#if is_valid_gTransmission
        gTransmission[pixel] = 0.f;
#endif
#if is_valid_gRefractedPixel
        gRefractedPixel[pixel] = float2(pixel) + 0.5f;
#endif
#if ROUGH_BLUR
        gBlurPartial[pixel] = color;
        gBlurBackground[pixel] = float4(0.f);
        gBlurFactor[pixel] = float4(0.f);
#endif
        return;
    }
    const float4 optics = asfloat(gRecords[rec+1u]);
    const float4 attenuation = asfloat(gRecords[rec+2u]);
    const float4 emissionAndFg = asfloat(gRecords[rec+3u]);
    const float4 backgroundAndFb = asfloat(gRecords[rec+4u]);
    const float3 emission = emissionAndFg.xyz;
    const float3 entryFresnel = float3(optics.w, emissionAndFg.w, backgroundAndFb.w);
    const float3 background = resolvePath(i, 0u, header.y, backgroundAndFb.xyz);
    const float3 reflected = resolvePath(i, 1u, header.z, asfloat(gRecords[rec+5u].xyz));
    const float3 reflectedAndEmitted = entryFresnel * reflected + emission;
    const float3 radiance = reflectedAndEmitted + (1.f - entryFresnel) * (attenuation.xyz * background);
    gOutput[pixel] = float4(color.rgb * (1.f - optics.z) + radiance * optics.z, color.a);
#if is_valid_gTransmission
    gTransmission[pixel] = optics.z;
#endif
#if is_valid_gRefractedPixel
    gRefractedPixel[pixel] = optics.xy;
#endif
#if ROUGH_BLUR
    gBlurPartial[pixel] = float4(color.rgb * (1.f - optics.z) + reflectedAndEmitted * optics.z, color.a);
    gBlurFactor[pixel] = float4((1.f - entryFresnel) * attenuation.xyz * optics.z, attenuation.w);
    gBlurBackground[pixel] = float4(background, 1.f);
#endif
}
