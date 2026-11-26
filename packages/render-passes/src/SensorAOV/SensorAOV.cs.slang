/** Encode depth and labels from the same visible triangle. */
#include "Scene/SceneDefines.slangh"

import Scene.Scene;
import Scene.HitInfo;

cbuffer CB
{
    uint2 gFrameDim;
    float3 gCameraPosition;
    float3 gCameraForward;
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gPosW;
RWTexture2D<float> gViewDepth;
RWTexture2D<float> gRayDistance;
RWTexture2D<uint> gInstanceId;
RWTexture2D<uint> gMaterialId;

[numthreads(8, 8, 1)]
void main(uint3 threadID : SV_DispatchThreadID)
{
    const uint2 pixel = threadID.xy;
    if (any(pixel >= gFrameDim)) return;

    float viewDepth = -1.f;
    float rayDistance = viewDepth;
    uint instanceId = 0;
    uint materialId = 0;
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (hit.isValid() && hit.getType() == HitType::Triangle)
    {
        const float3 delta = gPosW[pixel].xyz - gCameraPosition;
        viewDepth = dot(delta, gCameraForward);
        rayDistance = length(delta);
        const GeometryInstanceID instance = hit.getInstanceID();
        instanceId = instance.index + 1;
        materialId = gScene.getMaterialID(instance) + 1;
    }
    gViewDepth[pixel] = viewDepth;
    gRayDistance[pixel] = rayDistance;
    gInstanceId[pixel] = instanceId;
    gMaterialId[pixel] = materialId;
}
