/**
 * StereoViews, compose kernel: copies the two rendered eyes (layers of one texture array, StereoEye order) into the
 * side-by-side image (left eye in the left half) and, when connected, the per-eye outputs.
 *
 * One thread per side-by-side pixel. The copy is exact for float outputs (an RGBA32Float output holds the eye render
 * bit for bit); unorm outputs are clamped to [0, 1] here, so every backend stores the same values.
 */

static const uint kLeftEye = 0;
static const uint kRightEye = 1;

cbuffer CB
{
    uint2 gEyeDim;     ///< Resolution of one eye; the side-by-side image is (2 * gEyeDim.x) x gEyeDim.y.
    uint gWriteLeft;   ///< 1 when the left output is connected (otherwise a placeholder is bound).
    uint gWriteRight;  ///< 1 when the right output is connected.
    uint gClampToUnit; ///< 1 for unorm outputs.
};

Texture2DArray<float4> gEyes;
RWTexture2D<float4> gSideBySide;
RWTexture2D<float4> gLeft;
RWTexture2D<float4> gRight;

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (pixel.x >= 2 * gEyeDim.x || pixel.y >= gEyeDim.y)
        return;

    const uint eye = pixel.x < gEyeDim.x ? kLeftEye : kRightEye;
    const uint2 eyePixel = uint2(pixel.x - eye * gEyeDim.x, pixel.y);
    float4 color = gEyes[uint3(eyePixel, eye)];
    if (gClampToUnit != 0)
        color = saturate(color);

    gSideBySide[pixel] = color;
    if (eye == kLeftEye && gWriteLeft != 0)
        gLeft[eyePixel] = color;
    if (eye == kRightEye && gWriteRight != 0)
        gRight[eyePixel] = color;
}
