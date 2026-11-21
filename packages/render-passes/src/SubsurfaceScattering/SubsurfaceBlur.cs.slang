/**
 * SubsurfaceScattering, horizontal blur kernel: the first separable step (gatherSubsurface along x) of every scattering
 * pixel. Pixels that do not scatter copy their irradiance; the resolve kernel never reads them as samples.
 */
import RenderPasses.SubsurfaceScattering.SubsurfaceScattering;

cbuffer CB
{
    uint2 gFrameDim;
    SubsurfaceCamera gCamera;
};

Texture2D<float4> gIrradiance;
Texture2D<float2> gSurface;
StructuredBuffer<SubsurfaceProfile> gProfiles;
StructuredBuffer<float4> gTaps;

RWTexture2D<float4> gHorizontal;

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;

    const float profileIndex = gSurface[pixel].g;
    if (profileIndex == kNotScattering)
    {
        gHorizontal[pixel] = gIrradiance[pixel];
        return;
    }
    const SubsurfaceProfile profile = gProfiles[uint(profileIndex)];
    // The demodulation mask (a) travels with the light to the vertical step.
    gHorizontal[pixel] = gatherSubsurface(gIrradiance, gSurface, gTaps, profile, gCamera, pixel, int2(1, 0), gFrameDim);
}
