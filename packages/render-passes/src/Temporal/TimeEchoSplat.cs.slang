/**
 * DepthAwareTimeEcho, world reprojection: forward-splats one captured echo into the current camera.
 *
 * A past frame cannot be gathered from the current view (the mapping is only known from the past texel), so each
 * captured texel is reconstructed in world space with its capture camera and projected into the current camera.
 * Several texels may land on one pixel; the nearest must win, deterministically, with only 32-bit atomics:
 *  1. splatDepth: atomically keep the largest depth key per pixel (key = ~asuint(depth), larger = nearer);
 *  2. splatTexel: texels whose key equals the winner atomically keep the largest texel index (+ 1), a fixed tie-break.
 * Both buffers start zero-filled (clearBuffer), so 0 means "no echo sample" in either encoding.
 */
import RenderPasses.Temporal.EchoProjection;

cbuffer CB
{
    uint2 gDimensions;
    uint gSlotOffset; ///< First element of this echo slot in the per-slot buffers (slot * pixel count).
    EchoCamera gCaptureCamera;
    EchoCamera gCurrentCamera;
};

Texture2D<float4> gEcho;
RWStructuredBuffer<Atomic<uint>> gNearestDepth;
RWStructuredBuffer<Atomic<uint>> gNearestTexel;

/** Where one captured texel lands in the current view. */
struct SplatTarget
{
    bool valid;
    uint pixelIndex;
    uint depthKey;
};

/**
 * Positive floats order like their bit patterns; inverting makes nearer depths larger, so that the zero-filled
 * buffer means "empty" and atomic max keeps the nearest sample. A positive finite depth never yields key 0.
 */
uint depthKey(float depth)
{
    return ~asuint(depth);
}

/** Reconstructs the texel's world position and projects it into the current camera. */
SplatTarget projectEchoTexel(uint2 texel)
{
    SplatTarget target = { false, 0, 0 };
    if (any(texel >= gDimensions)) return target;
    const float4 echo = gEcho[texel];
    if (echo.a <= 0.f) return target;

    const float2 captureUV = (float2(texel) + 0.5f) / float2(gDimensions);
    const float3 positionW = reconstructPosition(gCaptureCamera, captureUV, echo.a);
    const float depth = viewDepth(gCurrentCamera, positionW);
    if (!(depth > 0.f)) return target; // Behind the current camera: not visible.

    const float2 pixel = floor(projectPosition(gCurrentCamera, positionW, depth) * float2(gDimensions));
    if (any(pixel < 0.f) || any(pixel >= float2(gDimensions))) return target;
    target.valid = true;
    target.pixelIndex = uint(pixel.y) * gDimensions.x + uint(pixel.x);
    target.depthKey = depthKey(depth);
    return target;
}

[numthreads(16, 16, 1)]
void splatDepth(uint3 thread: SV_DispatchThreadID)
{
    const SplatTarget target = projectEchoTexel(thread.xy);
    if (target.valid) gNearestDepth[gSlotOffset + target.pixelIndex].max(target.depthKey);
}

[numthreads(16, 16, 1)]
void splatTexel(uint3 thread: SV_DispatchThreadID)
{
    const SplatTarget target = projectEchoTexel(thread.xy);
    if (!target.valid) return;
    const uint element = gSlotOffset + target.pixelIndex;
    // Recomputing the key gives the same bits as in splatDepth, so equality identifies the winning surface.
    if (gNearestDepth[element].load() != target.depthKey) return;
    const uint texelIndex = thread.y * gDimensions.x + thread.x;
    gNearestTexel[element].max(texelIndex + 1);
}
