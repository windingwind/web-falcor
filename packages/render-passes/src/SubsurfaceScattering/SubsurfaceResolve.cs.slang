/**
 * SubsurfaceScattering, resolve kernel: the second separable step (gatherSubsurface along y) and the composite
 *     dst = color + strength x (scattered diffuse - diffuse),
 * where diffuse is the `diffuse` input (or `color` when none is connected) and the scattered diffuse is the blurred
 * irradiance, times the pixel's albedo in the channels the setup demodulated (albedo input connected and at least
 * kMinimumDemodulationAlbedo). Specular, emission and anything else in
 * `color` stay untouched. Pixels that do not scatter copy `color` bit for bit, alpha always comes from `color`.
 */
import RenderPasses.SubsurfaceScattering.SubsurfaceScattering;

cbuffer CB
{
    uint2 gFrameDim;
    float gStrength; ///< Global strength, multiplied by the profile's.
    uint gHasDiffuse; ///< 1 when the diffuse input is connected (uint: bool constants do not map to every backend).
    uint gHasAlbedo;  ///< 1 when the albedo input is connected.
    SubsurfaceCamera gCamera;
};

Texture2D<float4> gHorizontal;
Texture2D<float2> gSurface;
Texture2D<float4> gColor;
Texture2D<float4> gDiffuse;
Texture2D<float4> gAlbedo;
StructuredBuffer<SubsurfaceProfile> gProfiles;
StructuredBuffer<float4> gTaps;

RWTexture2D<float4> gDestination;

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;

    const float4 color = gColor[pixel];
    const float profileIndex = gSurface[pixel].g;
    if (profileIndex == kNotScattering)
    {
        gDestination[pixel] = color;
        return;
    }
    const SubsurfaceProfile profile = gProfiles[uint(profileIndex)];
    const float4 light = gatherSubsurface(gHorizontal, gSurface, gTaps, profile, gCamera, pixel, int2(0, 1), gFrameDim);
    // Remodulate exactly the channels the setup demodulated (none without the albedo input).
    const uint mask = uint(light.a);
    const float3 albedo = gAlbedo[pixel].rgb;
    float3 scattered = light.rgb;
    for (uint channel = 0; channel < 3; channel++)
    {
        if (((mask >> channel) & 1u) != 0u) scattered[channel] *= albedo[channel];
    }
    const float3 diffuse = gHasDiffuse != 0 ? gDiffuse[pixel].rgb : color.rgb;
    const float strength = gStrength * profile.strength;
    gDestination[pixel] = float4(color.rgb + strength * (scattered - diffuse), color.a);
}
