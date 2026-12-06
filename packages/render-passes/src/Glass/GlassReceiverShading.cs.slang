#include "RenderPasses/Glass/GlassWaveRecords.slangh"

StructuredBuffer<uint4> gReceiverHits;
RWStructuredBuffer<uint4> gRecords;
cbuffer CB
{
    uint2 gFrameDim;
    uint2 gTileOrigin;
    uint gRoughRays;
    uint gSkySpecularSamples;
    uint gSkySpecularSeed;
    uint gSkyUnitVisibility;
    uint gShadowsThroughGlass;
    uint gSkyVisibility;
    float gEnvLodScale;
};

#if !GLASS_EMPTY
#include "Scene/SceneDefines.slangh"
import Scene.Shading;
#include "RenderPasses/RasterLighting/SkyEnvironment.slangh"
#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;
#endif
static uint gReceiverAddress;
uint beginReceiver() { return gReceiverAddress; }
#include "RenderPasses/Glass/GlassSceneRadiance.slangh"
#endif

[numthreads(256, 1, 1)]
void main(uint3 dispatch : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
#ifdef LEGACY_TEXTURED_SH
    initWorkgroupEnvSH(lane, gEnvLodScale);
#endif
    const uint pixel = dispatch.x / (2u * gRoughRays);
    const uint slot = dispatch.x % (2u * gRoughRays);
    const uint2 receiver = gTileOrigin + uint2(pixel % kTileWidth, pixel / kTileWidth);
    if (any(receiver >= gFrameDim)) return;
    const uint header = hitPixelAddress(pixel, gRoughRays);
    const uint4 counts = gReceiverHits[header];
    if (slot == 0u)
    {
        const uint dst = pixelAddress(pixel, gRoughRays);
        gRecords[dst] = counts;
        for (uint i = 1u; i < kPixelLanes; ++i)
            gRecords[dst+i] = counts.x != 0u ? gReceiverHits[header+i] : uint4(0u);
    }
#if !GLASS_EMPTY
    const uint path = slot / gRoughRays;
    if (counts.x == 0u || slot % gRoughRays >= counts[1u+path]) return;
    const uint addr = hitAddress(pixel, gRoughRays, slot);
    const uint4 ray = gReceiverHits[addr+1u];
    gReceiverAddress = receiverAddress(pixel, gRoughRays, slot);
    if (ray.w == 0u)
    {
        gRecords[gReceiverAddress+4u] = ray;
        return;
    }
#ifdef INSTANCE_CLIP
    gClipPixel = int2(receiver);
#endif
    const uint4 id = gReceiverHits[addr];
    TriangleHit hit;
    hit.instanceID.index = id.x;
    hit.primitiveIndex = id.y;
    hit.barycentrics = asfloat(id.zw);
    GlassTraceSettings settings;
    settings.pixel = receiver;
    settings.envLodScale = gEnvLodScale;
    settings.shadowsThroughGlass = gShadowsThroughGlass != 0;
    settings.skyVisibility = gSkyVisibility != 0;
    shadeOpaqueHit(hit, asfloat(ray.xyz), settings);
#endif
}
