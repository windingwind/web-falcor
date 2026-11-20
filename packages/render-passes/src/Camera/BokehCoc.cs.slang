/**
 * Camera passes, CoC kernel: the CoC field of the frame for the thin lens in effect and a focus field (FocusField.slang).
 * ApertureBokeh runs it with the uniform field; SpatialFocusField with a tilted and/or split field, so a field without
 * tilt or diopter reproduces ApertureBokeh's own CoC bit for bit.
 *
 * CoC field contract (written here or supplied to ApertureBokeh's cocField input; read by BokehPrepare and BokehGather):
 * an RG32Float texture with
 *     r = signed CoC radius in pixels, unclamped (negative in front of the focal plane, positive behind it),
 *     g = view depth along the camera's forward axis (orders the layers in the gather).
 */
import RenderPasses.Camera.FocusField;
import RenderPasses.Camera.ThinLens;

cbuffer CB
{
    uint2 gFrameDim;
    ThinLens gLens;
    FocusField gFocus;
};

Texture2D<float4> gPosition;
RWTexture2D<float2> gCocField;

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    // Device coordinates of the pixel centre: x right, y up (texture rows grow downwards).
    const float2 uv = (float2(pixel) + 0.5f) / float2(gFrameDim);
    const float2 deviceXY = float2(2.f * uv.x - 1.f, 1.f - 2.f * uv.y);
    const float focusPower = focusPowerAt(gFocus, gLens.focusPower, deviceXY);
    const float depth = viewDepth(gLens, gPosition[pixel]);
    gCocField[pixel] = float2(signedCircleOfConfusion(gLens, focusPower, depth), depth);
}
