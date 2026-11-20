/**
 * ApertureBokeh, CoC kernel: the CoC field of the frame for the thin lens in effect.
 *
 * CoC field contract (read by BokehPrepare and BokehGather): an RG32Float texture with
 *     r = signed CoC radius in pixels, unclamped (negative in front of the focal plane, positive behind it),
 *     g = view depth along the camera's forward axis (orders the layers in the gather).
 */
import RenderPasses.Camera.ThinLens;

cbuffer CB
{
    uint2 gFrameDim;
    ThinLens gLens;
};

Texture2D<float4> gPosition;
RWTexture2D<float2> gCocField;

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float depth = viewDepth(gLens, gPosition[pixel]);
    gCocField[pixel] = float2(signedCircleOfConfusion(gLens, gLens.focusPower, depth), depth);
}
