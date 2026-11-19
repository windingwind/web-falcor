/** TemporalDisocc: per-pixel disocclusion mask for live graphs, RPI definition (rpi/mv.py): 1 = no valid history when
 *  the reprojected position is off-screen, hit/sky differ, |z_reproj - bilinear z_{t-1}(x + mv)| > tol z_reproj, or no history.
 *  z_reproj = depth of this frame's surface point in the previous camera = dot(posW - prevCamPos, prevCamFwd)
 *  The current view depth is computed the same way from the current camera (Falcor's GBuffer linearZ is normalised, not
 *  view depth, so it is not used). dst = (disocc, z_reproj, 0, 1).
 *  State: (view depth, hit) of the previous frame in a ping-pong history pair. */
cbuffer CB
{
    uint2 frameDim;
    uint hasHist;
    float tol;
    float3 prevCamPos;
    float3 prevCamFwd;
    float3 camPos;
    float3 camFwd;
}
Texture2D<float4> posW;
Texture2D<float4> mv;
Texture2D<float4> prevZ;
RWTexture2D<float4> zOut;
RWTexture2D<float4> dst;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    const int2 dim = int2(frameDim);
    if (any(p >= dim)) return;
    float4 pw = posW[p];
    float hit = pw.w > 0.f ? 1.f : 0.f;
    float z = dot(pw.xyz - camPos, camFwd);
    zOut[p] = float4(hit > 0.f ? z : 0.f, hit, 0.f, 1.f);
    float d = 1.f, zr = 0.f;
    if (hasHist != 0)
    {
        float2 m = mv[p].xy;
        float2 uv = (float2(p) + 0.5f) / float2(dim) + m;
        if (all(uv >= 0.f) && all(uv <= 1.f))
        {
            float4 pz = warpBorder(prevZ, p, m, dim);      // bilinear (z, hit)
            if (hit > 0.f)
            {
                zr = dot(pw.xyz - prevCamPos, prevCamFwd);
                d = (pz.y > 0.999f && abs(zr - pz.x) <= tol * zr) ? 0.f : 1.f;
            }
            else d = pz.y < 0.001f ? 0.f : 1.f;
        }
    }
    dst[p] = float4(d, zr, 0.f, 1.f);
}
