/**
 * PointCloudLayer, step 2 (see PointCloudLayer.ts): draws every evaluated point (PointCloudPoints.cs.slang) as a
 * screen-aligned splat. One instance per point and six vertices per instance (two triangles); the vertex shader reads
 * the point record by instance index, so no vertex buffer is bound.
 *
 * The splat is centred on the projected point and splatPixelSize() pixels wide (mirrored in PointCloudModel.ts):
 *   Pixels: gPixelSize;
 *   World : gWorldSize / (z * gPixelSizePerDepth), capped at gMaxPixelSize, z = view depth of the point.
 * The second form is exactly the projection of a fronto-parallel square of side gWorldSize at depth z. The corners are
 * offset in clip space with z and w untouched, so every fragment of a splat has the depth of its point: the fixed-
 * function depth test (Less, write) keeps the nearest point per pixel, and a tie at equal depth goes to the point drawn
 * first (the lower ID), as the API orders primitives within a draw.
 *
 * Targets: 0 = colour (rgb, alpha 1), 1 = view depth of the point (R32Float), 2 = point ID (R32Uint).
 */

// Mirror PointSizeMode and PointShape in PointCloudModel.ts.
static const uint kSizeModePixels = 0;
static const uint kSizeModeWorld = 1;
static const uint kShapeSquare = 0;
static const uint kShapeDisc = 1;

// PointRecord.flags bit of a drawn point; mirrors PointCloudPoints.cs.slang.
static const uint kPointVisible = 1u;

// Two triangles covering the splat, as corners in [-1, 1]^2; the winding does not matter (no culling).
static const uint kVerticesPerSplat = 6;
static const float2 kSplatCorners[kVerticesPerSplat] = {
    float2(-1.f, -1.f), float2(1.f, -1.f), float2(1.f, 1.f),
    float2(-1.f, -1.f), float2(1.f, 1.f), float2(-1.f, 1.f),
};

/**
 * Clip position of hidden points and of points behind the near plane: z < 0, so the whole splat is clipped away before
 * rasterisation.
 */
static const float4 kCulledPosition = float4(0.f, 0.f, -1.f, 1.f);

/** One evaluated point; mirrors PointRecord in PointCloudPoints.cs.slang. */
struct PointRecord
{
    float3 position;
    uint id;
    float3 color;
    uint flags;
};

cbuffer SplatCB
{
    float4x4 gViewProj;          ///< world -> clip of the scene camera
    float3 gCameraPosition;      ///< world-space eye position
    float gNearPlane;            ///< points nearer than this view depth are not drawn
    float3 gCameraForward;       ///< unit view direction; view depth is measured along it
    uint gSizeMode;              ///< kSizeMode*
    float2 gFrameDim;            ///< output size in pixels
    float gPixelSize;            ///< splat width in pixels (Pixels)
    float gWorldSize;            ///< splat width in world units (World)
    float gPixelSizePerDepth;    ///< 2 tan(fovY / 2) / viewport height
    float gMaxPixelSize;         ///< cap of the World splat width in pixels
    uint gShape;                 ///< kShape*
};

StructuredBuffer<PointRecord> gPoints;

struct SplatVSOut
{
    float2 corner : SPLAT_CORNER;                     ///< position within the splat, [-1, 1]^2
    nointerpolation float3 color : POINT_COLOR;
    nointerpolation float viewDepth : POINT_DEPTH;
    nointerpolation uint id : POINT_ID;
    float4 posH : SV_POSITION;
};

struct SplatPSOut
{
    float4 color : SV_Target0;
    float viewDepth : SV_Target1;
    uint id : SV_Target2;
};

/** Splat width in pixels of a point at view depth `viewDepth`; mirrors splatPixelSize() in PointCloudModel.ts. */
float splatPixelSize(float viewDepth)
{
    if (gSizeMode == kSizeModePixels) return gPixelSize;
    return min(gWorldSize / (viewDepth * gPixelSizePerDepth), gMaxPixelSize);
}

SplatVSOut vsMain(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID)
{
    const PointRecord record = gPoints[instanceId];
    const float2 corner = kSplatCorners[vertexId % kVerticesPerSplat];
    const float viewDepth = dot(record.position - gCameraPosition, gCameraForward);

    SplatVSOut vOut;
    vOut.corner = corner;
    vOut.color = record.color;
    vOut.viewDepth = viewDepth;
    vOut.id = record.id;
    if ((record.flags & kPointVisible) == 0u || viewDepth < gNearPlane)
    {
        vOut.posH = kCulledPosition;
        return vOut;
    }
    float4 posH = mul(gViewProj, float4(record.position, 1.f));
    // Half the width in pixels is pixelSize / 2, and one pixel is 2 / gFrameDim in NDC: the half extent in NDC is
    // pixelSize / gFrameDim, scaled by w to stay constant through the perspective divide.
    posH.xy += corner * (splatPixelSize(viewDepth) / gFrameDim) * posH.w;
    vOut.posH = posH;
    return vOut;
}

SplatPSOut psMain(SplatVSOut vsOut)
{
    if (gShape == kShapeDisc && dot(vsOut.corner, vsOut.corner) > 1.f) discard;
    SplatPSOut pOut;
    pOut.color = float4(vsOut.color, 1.f);
    pOut.viewDepth = vsOut.viewDepth;
    pOut.id = vsOut.id;
    return pOut;
}
