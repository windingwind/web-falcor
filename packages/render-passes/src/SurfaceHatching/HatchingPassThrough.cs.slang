/**
 * SurfaceTonalHatching without a scene: there is no surface to hatch, so the colour is copied unchanged and the ink
 * mask is cleared. Kept separate from SurfaceTonalHatching.cs.slang, which needs the scene defines to compile.
 */
cbuffer PassThroughCB
{
    uint2 gFrameDim;
};

Texture2D<float4> gColor;
RWTexture2D<float4> gDestination;
RWTexture2D<float4> gInkMask;

[numthreads(16, 16, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    const uint2 pixel = threadID.xy;
    if (any(pixel >= gFrameDim)) return;
    gDestination[pixel] = gColor[pixel];
    gInkMask[pixel] = float4(0.f);
}
