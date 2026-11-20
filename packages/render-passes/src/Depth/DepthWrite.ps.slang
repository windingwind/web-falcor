/**
 * DepthWrite depth target step (see DepthWrite.ts): a full-screen pixel shader that copies the resolved NDC depth into
 * the D32Float depth target through SV_Depth (WGSL frag_depth). WebGPU cannot bind a depth format as a storage texture
 * or copy a colour texture into one, so a raster pass with depth compare Always and depth write on is the only way to
 * fill a depth buffer from computed values. The value is stored as is: depth32float holds every float32 in [0, 1]
 * exactly and the viewport depth range is [0, 1], so nothing is clamped or rounded.
 */

/** NDC depth per pixel (DepthWrite.cs.slang output), the same size as the depth target. */
Texture2D<float> gNdcDepth;

/**
 * The depth output must be a struct member: the Slang WGSL backend lowers a member with SV_Depth to
 * @builtin(frag_depth), but a function return value with SV_Depth to @location(0), which leaves the depth untouched
 * (seen with the engine's slang-wasm build; a `out float : SV_Depth` parameter emits no entry point at all).
 */
struct DepthOutput
{
    float depth : SV_Depth;
};

DepthOutput main(float4 positionH: SV_Position)
{
    // SV_Position holds the pixel centre (x + 0.5, y + 0.5); truncation gives the pixel index.
    DepthOutput output;
    output.depth = gNdcDepth[uint2(positionH.xy)];
    return output;
}
