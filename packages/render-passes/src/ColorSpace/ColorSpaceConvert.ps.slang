/**
 * ColorSpaceConvertPass shader (ColorSpaceConvertPass.ts): out.rgb = M * in.rgb, alpha unchanged. M is the linear
 * 3x3 between two RGB colour spaces (ColorSpaces.ts: primaries -> XYZ, Bradford adaptation). Texels are read with
 * Load at the pixel centre (no filtering) and written unmodified otherwise: no clamp, so out-of-gamut values stay negative
 * and NaN or Inf pass through.
 */
Texture2D<float4> gSrc;

cbuffer PerImageCB
{
    float4 gRow0; ///< M row 0 (xyz); w unused
    float4 gRow1;
    float4 gRow2;
};

float4 main(float2 texC: TEXCOORD) : SV_TARGET0
{
    uint w, h;
    gSrc.GetDimensions(w, h);
    // texC = (pixel + 0.5) / size for a same-size target (compile() rejects any other size), so the floor is exact.
    const float4 c = gSrc.Load(int3(min(int2(texC * float2(w, h)), int2(w, h) - 1), 0));
    return float4(dot(gRow0.xyz, c.rgb), dot(gRow1.xyz, c.rgb), dot(gRow2.xyz, c.rgb), c.a);
}
