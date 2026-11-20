/**
 * Tiling shared by the ApertureBokeh kernels. BokehPrepare reduces the largest CoC radius of every tile, BokehDilate
 * turns it into the gather reach of every tile, and BokehGather runs one thread group per tile, so all threads of a
 * group loop over the same offsets.
 */

/** Tile edge in pixels; also the thread-group edge of BokehPrepare and BokehGather. Mirrors kTileSize in ApertureBokeh.ts. */
static const uint kTileSize = 16;
