/**
 * DisplayTransform shader (DisplayTransform.ts): out.rgb = transfer(clip(M * in.rgb)), alpha unchanged. M is the linear 3x3 from the
 * input space to the display primaries (ColorSpaces.ts). gClip clamps to [0,1] for SDR displays. gTransfer: 0 none (linear
 * display, or the sRGB-suffixed render target applies the piecewise sRGB OETF in hardware), 1 piecewise sRGB OETF (IEC
 * 61966-2-1; also Display P3's), 2 pure power 1/2.4 (Rec.1886 and Rec.2020 displays, as in Blender's OCIO config).
 * NaN and Inf are not repaired: they pass through the matrix and the clamp's behaviour on them is the hardware's.
 */
Texture2D<float4> gSrc;

cbuffer PerImageCB
{
    float4 gRow0; ///< M row 0 (xyz); w unused
    float4 gRow1;
    float4 gRow2;
    uint gTransfer;
    uint gClip;
    uint2 gPad;
};

float3 srgbOetf(float3 c)
{
    return select(c <= 0.0031308f, c * 12.92f, 1.055f * pow(c, 1.f / 2.4f) - 0.055f);
}

float4 main(float2 texC: TEXCOORD) : SV_TARGET0
{
    uint w, h;
    gSrc.GetDimensions(w, h);
    // texC = (pixel + 0.5) / size for a same-size target (compile() rejects any other size), so the floor is exact.
    const float4 c = gSrc.Load(int3(min(int2(texC * float2(w, h)), int2(w, h) - 1), 0));
    float3 v = float3(dot(gRow0.xyz, c.rgb), dot(gRow1.xyz, c.rgb), dot(gRow2.xyz, c.rgb));
    if (gClip != 0) v = saturate(v);
    if (gTransfer == 1) v = srgbOetf(v);
    else if (gTransfer == 2) v = pow(v, 1.f / 2.4f);
    return float4(v, c.a);
}
