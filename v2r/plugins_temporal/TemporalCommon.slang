// ---- TemporalCommon.slang: shared helpers of the V2R temporal plugin passes (prepended to every pass shader) ----
// Conventions follow rpi/passes_temporal.py so that the ports match torch to float32 precision:
//  * motion vectors: previous-frame position - current position, fraction of width/height, y down
//    (= Falcor GBufferRaster `mvec`, = RPI ctx.aov["mv"]);
//  * warp = torch grid_sample(bilinear, padding "border", align_corners=False) of the RPI `warp(img, off)`;
//  * lattice hash = RPI `_hash` (int64 arithmetic, emulated with uint2 since WGSL has no 64-bit ints).

/// Backward warp out(p) = t(p + off * dim), bilinear, border clamp. Mirrors torch's vectorised CPU grid sampler:
/// g = ((p + 0.5) / dim) * 2 - 1 + 2 off;  c = (g + 1) * dim / 2 - 0.5;  c = clamp(c, 0, dim - 1).
float4 warpBorder(Texture2D<float4> t, int2 p, float2 off, int2 dim)
{
    float2 fd = float2(dim);
    float2 g = ((float2(p) + 0.5f) / fd) * 2.f - 1.f;
    g = g + 2.f * off;
    float2 c = (g + 1.f) * (fd * 0.5f) - 0.5f;
    c = min(fd - 1.f, max(c, float2(0.f)));
    float2 c0 = floor(c);
    float2 w = c - c0;          // east / south fraction
    float2 e = 1.f - w;
    int2 i0 = int2(c0);
    bool xin = i0.x + 1 < dim.x, yin = i0.y + 1 < dim.y;
    float4 vnw = t[i0];
    float4 vne = xin ? t[int2(i0.x + 1, i0.y)] : float4(0.f);
    float4 vsw = yin ? t[int2(i0.x, i0.y + 1)] : float4(0.f);
    float4 vse = (xin && yin) ? t[i0 + 1] : float4(0.f);
    float nw = e.y * e.x, ne = e.y * w.x, sw = w.y * e.x, se = w.y * w.x;
    return nw * vnw + ne * vne + sw * vsw + se * vse;
}

/// History reprojection with a motion-vector texture (xy = mv): hist(p + mv(p)).
float4 reproject(Texture2D<float4> hist, Texture2D<float4> mvTex, int2 p, int2 dim)
{
    return warpBorder(hist, p, mvTex[p].xy, dim);
}

// ---- 64-bit helpers (low/high uint pair) ----
uint2 mul32x32(uint a, uint b)
{
    uint a0 = a & 0xFFFFu, a1 = a >> 16, b0 = b & 0xFFFFu, b1 = b >> 16;
    uint p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint mid = (p00 >> 16) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return uint2((p00 & 0xFFFFu) | (mid << 16), p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16));
}
uint2 add64(uint2 a, uint2 b)
{
    uint lo = a.x + b.x;
    return uint2(lo, a.y + b.y + (lo < a.x ? 1u : 0u));
}

/// RPI _hash(ix, iy, seed) -> [0,1) for ix, iy, seed >= 0 (all RPI call sites). Exact.
float latticeHash(int ix, int iy, int seed)
{
    uint2 h = mul32x32(uint(ix), 73856093u);
    h ^= mul32x32(uint(iy), 19349663u);
    h ^= add64(mul32x32(uint(seed), 83492791u), uint2(12345u, 0u));
    h ^= uint2((h.x >> 13) | (h.y << 19), h.y >> 13);            // h ^= h >> 13   (h >= 0)
    uint2 q = mul32x32(h.x, 1274126177u);                         // h *= 1274126177 (mod 2^64)
    q.y += h.y * 1274126177u;
    uint r = q.x ^ ((q.x >> 16) | (q.y << 16));                   // (h ^ (h >> 16)) & 0xFFFFFF needs bits 0..39 only
    return float(r & 0xFFFFFFu) / 16777216.f;
}

/// RPI value_noise at pixel p (lattice spacing cellPx in actual pixels), in [0,1].
float valueNoise(int2 p, float cellPx, int seed)
{
    float u = (float(p.x) + 0.5f) / cellPx, v = (float(p.y) + 0.5f) / cellPx;
    float iu = floor(u), iv = floor(v);
    float fu = u - iu, fv = v - iv;
    fu = fu * fu * (3.f - 2.f * fu);
    fv = fv * fv * (3.f - 2.f * fv);
    int i = int(iu), j = int(iv);
    float a = latticeHash(i, j, seed), b = latticeHash(i + 1, j, seed);
    float c = latticeHash(i, j + 1, seed), d = latticeHash(i + 1, j + 1, seed);
    return (a + (b - a) * fu) * (1.f - fv) + (c + (d - c) * fu) * fv;
}

/// RPI gauss_noise channel: Box-Muller of two lattice hashes with seeds s, s + 1.
float gaussNoise(int2 p, int s)
{
    float u1 = max(latticeHash(p.x, p.y, s), 1e-7f);
    float u2 = latticeHash(p.x, p.y, s + 1);
    return sqrt(-2.f * log(u1)) * cos(6.2831855f * u2);
}

float lumRPI(float3 x) { return 0.2126f * x.r + 0.7152f * x.g + 0.0722f * x.b; }

// ---- workgroup reduction (16x16 = 256 threads) ----
groupshared float gsRed[256];
/// Sums v over the 256 threads of the group; the result is valid in thread 0.
float groupSum(uint li, float v)
{
    gsRed[li] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1)
    {
        if (li < s) gsRed[li] += gsRed[li + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return gsRed[0];
}
