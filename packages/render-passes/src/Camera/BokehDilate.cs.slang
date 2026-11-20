/**
 * ApertureBokeh, dilate kernel: the gather reach of every tile, i.e. the largest CoC radius of any tile whose
 * footprints can reach a pixel of this tile.
 *
 * A tap with CoC radius r only covers pixels closer than r + kCoverageRampHalfWidth (its gauge is at least the
 * Euclidean distance), so a tile T' matters to tile T when the gap between their nearest pixel centres is below
 * tileMax(T') + kCoverageRampHalfWidth. The reach is conservative, so bounding the gather by it never drops a
 * contribution: the result equals a gather over maxCoC everywhere, only cheaper where the frame is in focus.
 */
import RenderPasses.Camera.ApertureFootprint;
import RenderPasses.Camera.BokehTiling;

cbuffer CB
{
    uint2 gTileDim;
    int gTileSearchRadius; ///< Neighbour tiles searched per axis: enough to cover maxCoC.
};

Texture2D<float> gTileMax;
RWTexture2D<float> gTileReach;

/** Distance between the nearest pixel centres of two tiles `tileOffset` tiles apart (0 for the same tile). */
float tileGap(int2 tileOffset)
{
    const float2 gap = max(float2(abs(tileOffset)) * float(kTileSize) - float(kTileSize - 1), 0.f);
    return length(gap);
}

[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const int2 tile = int2(threadId.xy);
    if (any(tile >= int2(gTileDim))) return;
    float reach = 0.f;
    for (int dy = -gTileSearchRadius; dy <= gTileSearchRadius; dy++)
    {
        for (int dx = -gTileSearchRadius; dx <= gTileSearchRadius; dx++)
        {
            const int2 neighbour = tile + int2(dx, dy);
            if (any(neighbour < 0) || any(neighbour >= int2(gTileDim))) continue;
            const float neighbourRadius = gTileMax[uint2(neighbour)];
            if (tileGap(int2(dx, dy)) < neighbourRadius + kCoverageRampHalfWidth) reach = max(reach, neighbourRadius);
        }
    }
    gTileReach[uint2(tile)] = reach;
}
