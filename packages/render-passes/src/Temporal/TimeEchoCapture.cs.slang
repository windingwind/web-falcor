/**
 * DepthAwareTimeEcho, capture kernel: stores the visible subject of the current frame in a history slot.
 * rgb = linear HDR subject color, a = its view depth in the capturing camera; a = 0 marks "no subject here".
 */
import RenderPasses.Temporal.EchoProjection;

/** Values of gSubjectSource; mirror EchoSubject in DepthAwareTimeEcho.ts. */
static const uint kSubjectAllGeometry = 0;
static const uint kSubjectMask = 1;

// SubsetRaster subsetMask codes are 0 (no subset), 1 (subset visible) and 2 (subset hidden behind other
// geometry). Only visible subset surfaces are captured, so an echo never shows the occluder's color.
static const float kVisibleSubsetCode = 1.f;
static const float kSubsetCodeTolerance = 0.5f;

cbuffer CB
{
    uint2 gDimensions;
    uint gSubjectSource;
    EchoCamera gCamera;
};

Texture2D<float4> gSource;
Texture2D<float4> gPosition;
Texture2D<float4> gSubjectMask;
RWTexture2D<float4> gEcho;

/** True where this pixel shows the selected subject. */
bool isSubject(uint2 pixel, float4 positionW)
{
    // Background (sky, no geometry) has no depth and is never part of an echo.
    if (positionW.w == 0.f) return false;
    if (gSubjectSource == kSubjectAllGeometry) return true;
    return abs(gSubjectMask[pixel].r - kVisibleSubsetCode) < kSubsetCodeTolerance;
}

[numthreads(16, 16, 1)]
void main(uint3 thread: SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 positionW = gPosition[pixel];
    if (!isSubject(pixel, positionW))
    {
        gEcho[pixel] = float4(0.f);
        return;
    }
    gEcho[pixel] = float4(gSource[pixel].rgb, viewDepth(gCamera, positionW.xyz));
}
