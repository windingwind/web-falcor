#include "Utils/Math/MathConstants.slangh"
#include "Scene/SceneDefines.slangh"
#include "RenderPasses/Glass/GlassWaveRecords.slangh"
import Scene.Shading;
import Scene.RaytracingInline;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;
#endif
cbuffer CB
{
    uint2 gTileOrigin;
    uint2 gFrameDim;
    uint gRoughRays;
};
StructuredBuffer<uint4> gRecords;
RWStructuredBuffer<float4> gLitHits;
#if USE_ENV_LIGHT
#define GLASS_LIGHTING_ONLY 1
#include "RenderPasses/RasterLighting/SampledSkyGGX.slangh"
#endif

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint index = id.x;
    const uint lobe = index % 2u;
    const uint slot = index / 2u % (2u * gRoughRays);
    const uint pixel = index / (4u * gRoughRays);
    const uint2 receiver = gTileOrigin + uint2(pixel % kTileWidth, pixel / kTileWidth);
    if (any(receiver >= gFrameDim)) return;
    gLitHits[index] = float4(0.f);
#if USE_ENV_LIGHT
    const uint4 header = gRecords[pixelAddress(pixel, gRoughRays)];
    if (slot % gRoughRays >= header[1u + slot / gRoughRays]) return;
    const uint rec = receiverAddress(pixel, gRoughRays, slot);
    if (gRecords[rec+4u].w < 2u) return;
    const uint addr = lobeAddress(rec, lobe);
    const uint4 direction = gRecords[addr+1u];
    if (direction.w == 0u) return;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(receiver);
#endif
    const uint4 packed = gRecords[addr];
    TriangleHit hit;
    hit.instanceID.index = packed.x;
    hit.primitiveIndex = packed.y;
    hit.barycentrics = asfloat(packed.zw);
    gLitHits[index] = float4(reflectedHitRadiance(hit, asfloat(direction.xyz), receiver), 0.f);
#endif
}
