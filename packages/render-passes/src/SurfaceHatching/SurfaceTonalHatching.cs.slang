/**
 * SurfaceTonalHatching (see SurfaceTonalHatching.ts): per pixel, the V-buffer hit is decoded into its surface frame
 * (H06 SurfaceFrame.slang), the lit colour's darkness picks the tone levels, and the tonal art map (TonalArtMap.slang)
 * is evaluated at the frame's texture coordinate. Strokes are functions of the UV only, so they stay on the surface.
 *
 * UV footprint: per screen axis the texture coordinate of the neighbour on each side is read through the same frame
 * evaluation; a neighbour counts when it is a valid frame of the same geometry instance with usable UVs. The shorter
 * of the forward and backward difference is used (a UV seam or a silhouette on one side does not inflate it); an
 * axis without a usable neighbour contributes zero, and a pixel without any is passed through.
 *
 * Passed through unchanged (dst = color, inkMask = 0): strength 0, background, non-triangle hits, degenerate
 * triangles, degenerate UVs (meshes without UVs) and isolated pixels without a usable neighbour.
 */
#include "Scene/SceneDefines.slangh"

import Scene.Scene;
import RenderPasses.SurfaceAnchors.SurfaceFrame;
import RenderPasses.SurfaceHatching.TonalArtMap;

/** Frames with these flags carry no usable UV parametrisation around the pixel. */
static const uint kUnusableUvFlags = kSurfaceFrameDegenerateTriangle | kSurfaceFrameDegenerateUv;

cbuffer HatchingCB
{
    uint2 gFrameDim;
    float gStrength;   ///< 0 = identity, 1 = full hatching.
    float gPaperMix;   ///< How much of the lit colour under the strokes is replaced by the paper colour.
    float3 gInkColor;  ///< Linear RGB.
    float3 gPaperColor;
    HatchingToneParams gTone;
    HatchingStrokeParams gStrokes;
};

Texture2D<float4> gColor;
Texture2D<PackedHitInfo> gVBuffer;
RWTexture2D<float4> gDestination;
/** (ink, darkness, primary octave, 1) on hatched pixels, 0 elsewhere. */
RWTexture2D<float4> gInkMask;

/** The surface under one pixel, as far as the footprint needs it. */
struct PixelSurface
{
    bool usable;  ///< Valid triangle-mesh frame with usable UVs.
    uint instance;
    float2 texC;
};

PixelSurface loadSurface(const int2 pixel)
{
    PixelSurface surface;
    surface.usable = false;
    surface.instance = 0;
    surface.texC = float2(0.f);
    if (any(pixel < 0) || any(pixel >= int2(gFrameDim))) return surface;
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    const SurfaceFrame frame = evalSurfaceFrameFromHit(hit, false);
    if (!frame.isValid() || (frame.flags & kUnusableUvFlags) != 0) return surface;
    surface.usable = true;
    surface.instance = hit.getTriangleHit().instanceID.index;
    surface.texC = frame.texC;
    return surface;
}

/** True when `neighbor` may be differenced with `center`. */
bool isFootprintNeighbor(const PixelSurface center, const PixelSurface neighbor)
{
    return neighbor.usable && neighbor.instance == center.instance;
}

/**
 * UV change per pixel along one axis: the shorter of the forward and backward difference among usable neighbours;
 * `found` is false when neither is usable. Mirrors selectUvDifference() in TonalArtMap.ts.
 */
float2 selectUvDifference(const PixelSurface center, const PixelSurface forward, const PixelSurface backward, out bool found)
{
    const bool hasForward = isFootprintNeighbor(center, forward);
    const bool hasBackward = isFootprintNeighbor(center, backward);
    const float2 forwardDifference = forward.texC - center.texC;
    const float2 backwardDifference = center.texC - backward.texC;
    found = hasForward || hasBackward;
    if (hasForward && hasBackward)
        return dot(backwardDifference, backwardDifference) < dot(forwardDifference, forwardDifference) ? backwardDifference : forwardDifference;
    if (hasForward) return forwardDifference;
    if (hasBackward) return backwardDifference;
    return float2(0.f);
}

void passThrough(const uint2 pixel, const float4 color)
{
    gDestination[pixel] = color;
    gInkMask[pixel] = float4(0.f);
}

[numthreads(16, 16, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    const uint2 pixel = threadID.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 color = gColor[pixel];
    if (gStrength == 0.f)
    {
        passThrough(pixel, color);
        return;
    }

    const int2 position = int2(pixel);
    const PixelSurface center = loadSurface(position);
    if (!center.usable)
    {
        passThrough(pixel, color);
        return;
    }
    bool foundX;
    bool foundY;
    const float2 uvPerPixelX = selectUvDifference(center, loadSurface(position + int2(1, 0)), loadSurface(position - int2(1, 0)), foundX);
    const float2 uvPerPixelY = selectUvDifference(center, loadSurface(position + int2(0, 1)), loadSurface(position - int2(0, 1)), foundY);
    if (!foundX && !foundY)
    {
        passThrough(pixel, color);
        return;
    }

    const float darkness = hatchingDarkness(color.rgb, gTone);
    float primaryOctave;
    const float ink = hatchingInk(center.texC, uvPerPixelX, uvPerPixelY, darkness, gStrokes, primaryOctave);
    const float3 base = lerp(color.rgb, gPaperColor, gPaperMix);
    const float3 hatched = lerp(base, gInkColor, ink);
    gDestination[pixel] = float4(lerp(color.rgb, hatched, gStrength), color.a);
    gInkMask[pixel] = float4(ink, darkness, primaryOctave, 1.f);
}
