/**
 * DepthWrite resolve kernel (see DepthWrite.ts and docs/depth-write.md): decodes one depth source per pixel into NDC
 * depth (gDepthNdc) and view depth (gDepthLinear). DepthWrite.ps.slang then copies gDepthNdc into the D32Float target.
 * The conversions mirror DepthConversion.ts; DEPTH_WRITE_SOURCE selects the source at compile time:
 *  - LinearViewDepth: gViewDepth (first channel) is the view depth, passed through; NDC = (m23 - m22 d) / d;
 *  - NdcDepth       : gNdcDepth (first channel) is the NDC depth, passed through; view depth = m23 / (z + m22);
 *  - VBuffer        : the triangle hit in gVBuffer is rebuilt from the scene and projected with the current camera.
 * Background (misses, invalid values, at or beyond the far plane) writes NDC 1 and view depth gBackgroundViewDepth
 * (+inf); NDC depth below 0 is clamped to the near plane.
 */

// Source modes. Values mirror DepthWriteSource in DepthWrite.ts.
#define DEPTH_WRITE_SOURCE_LINEAR_VIEW_DEPTH 0
#define DEPTH_WRITE_SOURCE_NDC_DEPTH 1
#define DEPTH_WRITE_SOURCE_VBUFFER 2

#ifndef DEPTH_WRITE_SOURCE
#error "DepthWrite.cs.slang: DEPTH_WRITE_SOURCE must be defined"
#endif

#if DEPTH_WRITE_SOURCE == DEPTH_WRITE_SOURCE_VBUFFER
#include "Scene/SceneDefines.slangh"
import Scene.Scene;
#endif

/** NDC depth of background pixels: the far plane, GBufferRaster's depth clear value. Mirrors kBackgroundNdcDepth. */
static const float kBackgroundNdcDepth = 1.f;
/** Exponent bits of a float32; all set means infinity or NaN. */
static const uint kFloatExponentMask = 0x7f800000u;

cbuffer DepthWriteCB
{
    uint2 gFrameDim;            ///< Pixels to resolve (the size of every input and output).
    float gDepthScale;          ///< projMat[2][2] = far / (near - far).
    float gDepthOffset;         ///< projMat[2][3] = -far near / (far - near).
    float gNearZ;               ///< Near-plane distance: the view depth of NDC depth 0.
    float gBackgroundViewDepth; ///< +inf; a constant cannot hold it, WGSL rejects non-finite constant expressions.
};

#if DEPTH_WRITE_SOURCE == DEPTH_WRITE_SOURCE_LINEAR_VIEW_DEPTH
Texture2D<float> gViewDepth;
#elif DEPTH_WRITE_SOURCE == DEPTH_WRITE_SOURCE_NDC_DEPTH
Texture2D<float> gNdcDepth;
#else
Texture2D<PackedHitInfo> gVBuffer;
#endif

RWTexture2D<float> gDepthNdc;
RWTexture2D<float> gDepthLinear;

/** One resolved pixel. Mirrors ResolvedDepth in DepthConversion.ts. */
struct ResolvedDepth
{
    float ndcDepth;  ///< NDC depth in [0, 1); 1 on background.
    float viewDepth; ///< View depth in [near, far); +inf on background.
};

/**
 * True for finite values. Tests the exponent bits instead of isinf/isnan or `x != x`: WGSL lets implementations assume
 * that floating-point values are finite and fold those tests away.
 */
bool isFiniteFloat(const float value)
{
    return (asuint(value) & kFloatExponentMask) != kFloatExponentMask;
}

ResolvedDepth makeBackground()
{
    ResolvedDepth resolved;
    resolved.ndcDepth = kBackgroundNdcDepth;
    resolved.viewDepth = gBackgroundViewDepth;
    return resolved;
}

/** Mirrors fitDepthRange() in DepthConversion.ts: background at or beyond the far plane, clamp in front of the near plane. */
ResolvedDepth fitDepthRange(const float ndcDepth, const float viewDepth)
{
    if (!(ndcDepth < kBackgroundNdcDepth)) return makeBackground();
    ResolvedDepth resolved;
    resolved.ndcDepth = ndcDepth;
    resolved.viewDepth = viewDepth;
    if (ndcDepth < 0.f)
    {
        resolved.ndcDepth = 0.f;
        resolved.viewDepth = gNearZ;
    }
    return resolved;
}

#if DEPTH_WRITE_SOURCE == DEPTH_WRITE_SOURCE_LINEAR_VIEW_DEPTH
/** Mirrors resolveViewDepth() in DepthConversion.ts. */
ResolvedDepth resolvePixel(const uint2 pixel)
{
    const float viewDepth = gViewDepth[pixel];
    if (!isFiniteFloat(viewDepth) || !(viewDepth > 0.f)) return makeBackground();
    // clip z / clip w of perspective(): clip z = m22 z_view + m23 with z_view = -d, clip w = d.
    const float ndcDepth = (gDepthOffset - gDepthScale * viewDepth) / viewDepth;
    return fitDepthRange(ndcDepth, viewDepth);
}
#elif DEPTH_WRITE_SOURCE == DEPTH_WRITE_SOURCE_NDC_DEPTH
/** Mirrors resolveNdcDepth() in DepthConversion.ts. */
ResolvedDepth resolvePixel(const uint2 pixel)
{
    const float ndcDepth = gNdcDepth[pixel];
    if (!isFiniteFloat(ndcDepth)) return makeBackground();
    return fitDepthRange(ndcDepth, gDepthOffset / (ndcDepth + gDepthScale));
}
#else
/**
 * Mirrors resolveClipPosition() in DepthConversion.ts after rebuilding the hit position. The position is interpolated
 * from the triangle's world-space vertices at the V-buffer barycentrics and projected with the same view-projection
 * matrix the rasteriser used; only triangle hits carry a position, other hit types are background.
 */
ResolvedDepth resolvePixel(const uint2 pixel)
{
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid() || hit.getType() != HitType::Triangle) return makeBackground();
    const float3 positionW = gScene.getVertexData(hit.getTriangleHit()).posW;
    const float4 clip = mul(gScene.camera.getViewProj(), float4(positionW, 1.f));
    if (!isFiniteFloat(clip.z) || !isFiniteFloat(clip.w) || !(clip.w > 0.f)) return makeBackground();
    return fitDepthRange(clip.z / clip.w, clip.w);
#else
    // A scene without triangle meshes has no triangle hits.
    return makeBackground();
#endif
}
#endif

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const ResolvedDepth resolved = resolvePixel(pixel);
    gDepthNdc[pixel] = resolved.ndcDepth;
    gDepthLinear[pixel] = resolved.viewDepth;
}
