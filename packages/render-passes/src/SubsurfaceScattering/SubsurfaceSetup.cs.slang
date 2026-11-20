/**
 * SubsurfaceScattering, setup kernel: per pixel, whether it scatters (and with which profile), its view depth, and the
 * light the blur spreads.
 *  gSurface    : r = view depth, g = profile index, or kNotScattering (SubsurfaceScattering.slang);
 *  gIrradiance : the diffuse light to scatter: the `diffuse` input, or `color` when none is connected; divided by the
 *                albedo when the `albedo` input is connected (the resolve kernel multiplies the receiver's albedo back,
 *                so texture detail stays sharp: Jimenez et al.'s post-scatter texturing).
 */
#include "Scene/SceneDefines.slangh"

import Scene.Scene;
import Scene.HitInfo;
import RenderPasses.SubsurfaceScattering.SubsurfaceScattering;

// Albedo below this is treated as this when demodulating: such a pixel reflects (almost) no diffuse light, and the
// floor keeps the division finite. 1/1024 is below any albedo of a real skin or wax texture (8-bit sRGB 1 is 3e-4
// linear, but texels that dark have no diffuse light to spread).
static const float kMinimumAlbedo = 1.f / 1024.f;
// Pixels this close to the camera plane cannot be measured in pixels per unit; they keep their colour.
static const float kMinimumDepth = 1e-6f;

cbuffer CB
{
    uint2 gFrameDim;
    uint gMaterialCount;  ///< Entries in gMaterialProfiles.
    float gStrength;      ///< Global strength; a pixel scatters when gStrength x its profile strength is > 0.
    uint gHasDiffuse;     ///< 1 when the diffuse input is connected (uint: bool constants do not map to every backend).
    uint gHasAlbedo;      ///< 1 when the albedo input is connected.
    SubsurfaceCamera gCamera;
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gPosW;
Texture2D<float4> gColor;
Texture2D<float4> gDiffuse;
Texture2D<float4> gAlbedo;
StructuredBuffer<uint> gMaterialProfiles;
StructuredBuffer<SubsurfaceProfile> gProfiles;

RWTexture2D<float2> gSurface;
RWTexture2D<float4> gIrradiance;

/** Profile index of the surface seen by `pixel`, or kNoProfile when it does not scatter. */
uint scatteringProfile(uint2 pixel, float depth)
{
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid() || hit.getType() != HitType::Triangle || depth < kMinimumDepth) return kNoProfile;
    const uint materialID = gScene.getGeometryInstance(hit.getTriangleHit().instanceID).materialID;
    // A material past the end of the table (the scene gained materials since the upload) does not scatter.
    if (materialID >= gMaterialCount) return kNoProfile;
    const uint profileIndex = gMaterialProfiles[materialID];
    if (profileIndex == kNoProfile) return kNoProfile;
    const SubsurfaceProfile profile = gProfiles[profileIndex];
    return gStrength * profile.strength > 0.f && profile.radius > 0.f ? profileIndex : kNoProfile;
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;

    const float depth = subsurfaceViewDepth(gCamera, gPosW[pixel]);
    const uint profileIndex = scatteringProfile(pixel, depth);
    gSurface[pixel] = float2(depth, profileIndex == kNoProfile ? kNotScattering : float(profileIndex));

    float3 light = gHasDiffuse != 0 ? gDiffuse[pixel].rgb : gColor[pixel].rgb;
    if (gHasAlbedo != 0) light /= max(gAlbedo[pixel].rgb, kMinimumAlbedo);
    gIrradiance[pixel] = float4(light, 1.f);
}
