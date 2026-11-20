/**
 * SkinnedSurfaceAnchors (see SkinnedSurfaceAnchors.ts): resolves anchors to surface frames at the current and the
 * previous pose, and writes per-pixel frames from a V-buffer. The frame math is SurfaceFrame.slang.
 *
 * resolveAnchors : one thread per anchor -> gAnchors[i] (SurfaceAnchorRecord). Anchors with an instance or triangle
 *                  out of range get an all-zero record (no kSurfaceFrameValid); nothing out of range is read.
 *                  Screen position from the current (jittered, as rasterised) view-projection: pixel coordinates with
 *                  x right, y down and pixel centres at +0.5. Offscreen: behind the eye, outside the frame or outside
 *                  the depth range. Occlusion (only on screen and with a depth input): the scene depth texel under the
 *                  anchor is unprojected at the texel centre; the anchor is occluded when its view depth exceeds that
 *                  view depth by more than gOcclusionTolerance (relative).
 * resolveFrames  : per pixel of gVBuffer, evalSurfaceFrameFromPackedHit at the current pose; background texels are 0.
 */
#include "Scene/SceneDefines.slangh"

import Scene.Scene;
import RenderPasses.SurfaceAnchors.SurfaceFrame;

/** Anchor flags in SurfaceAnchorRecord.flags, above the frame flags. Values mirror SurfaceAnchorFlags in SkinnedSurfaceAnchors.ts. */
static const uint kAnchorOffscreen = 0x100;
static const uint kAnchorOccluded = 0x200;
static const uint kAnchorDepthTested = 0x400;

cbuffer AnchorCB
{
    uint2 gFrameDim;           ///< Pixel grid of the screen positions (and of the depth input).
    uint gAnchorCount;         ///< Entries in gAnchorInputs and gAnchors.
    uint gInstanceCount;       ///< Geometry instances of the scene.
    float gOcclusionTolerance; ///< Relative view-depth margin before an anchor counts as occluded.
    uint gHasDepth;            ///< 1 when gDepth holds the scene depth.
};

/** 16 bytes; mirrors packSurfaceAnchors() in SkinnedSurfaceAnchors.ts. */
struct SurfaceAnchorInput
{
    uint instance;
    uint triangle;
    float2 barycentrics; ///< Weights of vertices 1 and 2; vertex 0 gets 1 - u - v.
};

/** 160 bytes; mirrors decodeSurfaceAnchorRecords() in SkinnedSurfaceAnchors.ts. */
struct SurfaceAnchorRecord
{
    float4 positionW;       ///< xyz current position, w = view depth along the camera forward axis.
    float4 prevPositionW;   ///< xyz previous position, w = 0.
    float4 normalW;         ///< xyz current shading normal, w = 0.
    float4 prevNormalW;     ///< xyz previous shading normal, w = 0.
    float4 faceNormalW;     ///< xyz current face normal, w = 0.
    float4 prevFaceNormalW; ///< xyz previous face normal, w = 0.
    float4 tangentW;        ///< xyz current tangent, w = bitangent sign.
    float4 prevTangentW;    ///< xyz previous tangent, w = bitangent sign.
    float4 screen;          ///< xy pixel position, z = NDC depth, w = scene view depth under the anchor (0 if untested).
    float2 texC;            ///< Texture coordinate (both poses).
    uint flags;             ///< Current frame flags (kSurfaceFrame*) | anchor flags (kAnchor*).
    uint prevFlags;         ///< Previous frame flags (kSurfaceFrame*).
};

StructuredBuffer<SurfaceAnchorInput> gAnchorInputs;
RWStructuredBuffer<SurfaceAnchorRecord> gAnchors;
/** Scene depth (GBufferRaster / VBufferRaster `depth`), read in its first channel. */
Texture2D<float4> gDepth;

Texture2D<PackedHitInfo> gVBuffer;
RWTexture2D<float4> gSurfaceNormal;
RWTexture2D<float4> gSurfaceTangent;
RWTexture2D<float4> gSurfaceTexC;

SurfaceAnchorRecord makeEmptyRecord()
{
    SurfaceAnchorRecord record;
    record.positionW = float4(0.f);
    record.prevPositionW = float4(0.f);
    record.normalW = float4(0.f);
    record.prevNormalW = float4(0.f);
    record.faceNormalW = float4(0.f);
    record.prevFaceNormalW = float4(0.f);
    record.tangentW = float4(0.f);
    record.prevTangentW = float4(0.f);
    record.screen = float4(0.f);
    record.texC = float2(0.f);
    record.flags = 0;
    record.prevFlags = 0;
    return record;
}

/** Distance of `positionW` in front of the eye along the camera forward axis. */
float viewDepth(const float3 positionW)
{
    return dot(positionW - gScene.camera.data.posW, normalize(gScene.camera.data.cameraW));
}

/** View depth of the scene surface stored in depth texel `texel` (unprojected at the texel centre). */
float sceneViewDepth(const uint2 texel)
{
    const float depth = gDepth[texel].x;
    const float2 uv = (float2(texel) + 0.5f) / float2(gFrameDim);
    const float4 ndc = float4(uv.x * 2.f - 1.f, 1.f - uv.y * 2.f, depth, 1.f);
    const float4 world = mul(gScene.camera.data.invViewProj, ndc);
    return viewDepth(world.xyz / world.w);
}

/** Screen position, offscreen and occlusion flags of a current-pose position; see the file comment. */
void resolveVisibility(const float3 positionW, inout SurfaceAnchorRecord record)
{
    const float4 clip = mul(gScene.camera.getViewProj(), float4(positionW, 1.f));
    if (!(clip.w > 0.f))
    {
        record.flags |= kAnchorOffscreen;
        return;
    }
    const float3 ndc = clip.xyz / clip.w;
    const float2 pixel = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f) * float2(gFrameDim);
    record.screen = float4(pixel, ndc.z, 0.f);
    const bool inside = all(pixel >= 0.f) && all(pixel < float2(gFrameDim)) && ndc.z >= 0.f && ndc.z <= 1.f;
    if (!inside)
    {
        record.flags |= kAnchorOffscreen;
        return;
    }
    if (gHasDepth == 0) return;
    const float sceneDepth = sceneViewDepth(uint2(pixel));
    record.screen.w = sceneDepth;
    record.flags |= kAnchorDepthTested;
    if (record.positionW.w > sceneDepth * (1.f + gOcclusionTolerance)) record.flags |= kAnchorOccluded;
}

[numthreads(64, 1, 1)]
void resolveAnchors(uint3 threadID: SV_DispatchThreadID)
{
    const uint index = threadID.x;
    if (index >= gAnchorCount) return;
    const SurfaceAnchorInput anchor = gAnchorInputs[index];
    GeometryInstanceID instanceID;
    instanceID.index = anchor.instance;
    SurfaceAnchorRecord record = makeEmptyRecord();
    if (!isSurfaceAnchorInRange(instanceID, anchor.triangle, gInstanceCount))
    {
        gAnchors[index] = record;
        return;
    }

    const float3 barycentrics = float3(1.f - anchor.barycentrics.x - anchor.barycentrics.y, anchor.barycentrics);
    const SurfaceFrame current = evalSurfaceFrame(instanceID, anchor.triangle, barycentrics, false);
    const SurfaceFrame previous = evalSurfaceFrame(instanceID, anchor.triangle, barycentrics, true);
    record.positionW = float4(current.positionW, viewDepth(current.positionW));
    record.prevPositionW = float4(previous.positionW, 0.f);
    record.normalW = float4(current.normalW, 0.f);
    record.prevNormalW = float4(previous.normalW, 0.f);
    record.faceNormalW = float4(current.faceNormalW, 0.f);
    record.prevFaceNormalW = float4(previous.faceNormalW, 0.f);
    record.tangentW = float4(current.tangentW, current.bitangentSign);
    record.prevTangentW = float4(previous.tangentW, previous.bitangentSign);
    record.texC = current.texC;
    record.flags = current.flags;
    record.prevFlags = previous.flags;
    resolveVisibility(current.positionW, record);
    gAnchors[index] = record;
}

[numthreads(16, 16, 1)]
void resolveFrames(uint3 threadID: SV_DispatchThreadID)
{
    const uint2 pixel = threadID.xy;
    if (any(pixel >= gFrameDim)) return;
    const SurfaceFrame frame = evalSurfaceFrameFromPackedHit(gVBuffer[pixel], false);
    if (!frame.isValid())
    {
        gSurfaceNormal[pixel] = float4(0.f);
        gSurfaceTangent[pixel] = float4(0.f);
        gSurfaceTexC[pixel] = float4(0.f);
        return;
    }
    gSurfaceNormal[pixel] = float4(frame.normalW, 1.f);
    gSurfaceTangent[pixel] = float4(frame.tangentW, frame.bitangentSign);
    gSurfaceTexC[pixel] = float4(frame.texC, float(frame.flags), 1.f);
}
