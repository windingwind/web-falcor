"""Generate plugins_npr/<Name>.cs.slang: shared CB header + helper library (torch-matching gauss blur, grid_sample, linspace, lerp,
bilinear upsample, the rpi passes_sg int64 lattice hash / value noise / fbm, outline-style geometric edges) + one per-pass kernel.
Modes 1/2 = separable blur (h/v) of t0 over `dim`; other modes are pass-specific (see the TS stage list). Usage: python3 tools/gen_slang.py"""
import os
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LIB = r'''
Texture2D<float4> t0;
Texture2D<float4> t1;
Texture2D<float4> t2;
Texture2D<float4> t3;
Texture2D<float4> t4;
Texture2D<float4> t5;
RWTexture2D<float4> outT;

static const float INV22 = 0.45454545454545453f;   // python 1/2.2
float lum(float3 x) { return 0.2126f * x.r + 0.7152f * x.g + 0.0722f * x.b; }
float sigm(float z) { return 1.f / (1.f + exp(-z)); }
int2 cl(int2 q, int2 d) { return clamp(q, int2(0), d - 1); }
/** torch.lerp (CPU formula) */
float3 tlerp(float3 a, float3 b, float w) { return abs(w) < 0.5f ? a + w * (b - a) : b - (b - a) * (1.f - w); }
float3 toG(float3 x) { return pow(max(clamp(x, 0.f, 1.f), 1e-6f), INV22); }
float3 fromG(float3 c) { return pow(max(clamp(c, 0.f, 1.f), 1e-6f), 2.2f); }
float softQuant(float t, int L, float soft)
{
    float Lf = float(L);
    float y = clamp(t, 0.f, 1.f) * Lf;
    float k = floor(min(y, Lf - 1e-4f));
    float f = y - k;
    return (k + sigm((f - 0.5f) / soft)) / Lf;
}
/** torch.linspace(-1, 1, n)[i] (CPU kernel: two-sided) */
float linsp(int i, int n)
{
    float step = 2.f / float(n - 1);
    return i < n / 2 ? -1.f + step * float(i) : 1.f - step * float(n - 1 - i);
}
/** rpi gauss_blur, one direction, over t0 (replicate border); sigma already clamped >= 0.3, R = ceil(3 sigma) + 1; normalised kernel */
float4 blur1d(int2 p, int2 dir)
{
    float wsum = 0.f;
    for (int t = -R; t <= R; t++) { float a = float(t) / sigma; wsum += exp(-0.5f * (a * a)); }
    float4 acc = 0.f;
    for (int t = -R; t <= R; t++)
    {
        float a = float(t) / sigma;
        acc += (exp(-0.5f * (a * a)) / wsum) * t0[cl(p + dir * t, int2(dim))];
    }
    return acc;
}
/** F.grid_sample(mode=bilinear, padding_mode=border, align_corners=True) at normalised g */
float4 gridSample(Texture2D<float4> tex, float2 g, int2 d)
{
    float ix = ((g.x + 1.f) / 2.f) * float(d.x - 1);
    float iy = ((g.y + 1.f) / 2.f) * float(d.y - 1);
    ix = min(float(d.x - 1), max(ix, 0.f));
    iy = min(float(d.y - 1), max(iy, 0.f));
    float x0 = floor(ix), y0 = floor(iy), x1 = x0 + 1.f, y1 = y0 + 1.f;
    float nw = (x1 - ix) * (y1 - iy), ne = (ix - x0) * (y1 - iy), sw = (x1 - ix) * (iy - y0), se = (ix - x0) * (iy - y0);
    int2 a = int2(int(x0), int(y0));
    bool bx = a.x + 1 < d.x, by = a.y + 1 < d.y;
    float4 r = nw * tex[a];
    if (bx) r += ne * tex[a + int2(1, 0)];
    if (by) r += sw * tex[a + int2(0, 1)];
    if (bx && by) r += se * tex[a + int2(1, 1)];
    return r;
}
/** F.interpolate(bilinear, align_corners=False) of a sd-sized texture to fd, at output pixel p */
float4 upBil(Texture2D<float4> tex, int2 p, int2 sd, int2 fd)
{
    float2 sc = float2(sd) / float2(fd);
    float2 c = max((float2(p) + 0.5f) * sc - 0.5f, 0.f);
    int2 i0 = int2(c);
    float2 l1 = c - float2(i0), l0 = 1.f - l1;
    int2 o = int2(i0.x < sd.x - 1 ? 1 : 0, i0.y < sd.y - 1 ? 1 : 0);
    return l0.y * (l0.x * tex[i0] + l1.x * tex[i0 + int2(o.x, 0)]) + l1.y * (l0.x * tex[i0 + int2(0, o.y)] + l1.x * tex[i0 + o]);
}
/** 32x32 -> 64 bit multiply (lo, hi) */
uint2 mul64(uint a, uint b)
{
    uint a0 = a & 0xFFFFu, a1 = a >> 16, b0 = b & 0xFFFFu, b1 = b >> 16;
    uint p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint mid = (p00 >> 16) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return uint2((p00 & 0xFFFFu) | (mid << 16), p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16));
}
/** rpi passes_sg._hash01 (int64 arithmetic, exact for non-negative lattice coords): only bits 0..44 of h matter for the 16-bit result */
float hash01(int ix, int iy, int seed)
{
    uint2 h = mul64(uint(ix), 73856093u) ^ mul64(uint(iy), 19349663u) ^ mul64(uint(seed), 83492791u);
    uint l1 = h.x ^ ((h.x >> 13) | (h.y << 19));
    uint l2 = l1 * 1274126177u;
    return float((l2 ^ (l2 >> 16)) & 0xFFFFu) / 65536.f;
}
float vnoise(float X, float Y, float cell, int seed)
{
    float u = X / cell, v = Y / cell;
    float iu = floor(u), iv = floor(v);
    float fu = u - iu, fv = v - iv;
    fu = fu * fu * (3.f - 2.f * fu);
    fv = fv * fv * (3.f - 2.f * fv);
    int a = int(iu), b = int(iv);
    float h00 = hash01(a, b, seed), h10 = hash01(a + 1, b, seed), h01 = hash01(a, b + 1, seed), h11 = hash01(a + 1, b + 1, seed);
    return (h00 + (h10 - h00) * fu) * (1.f - fv) + (h01 + (h11 - h01) * fu) * fv;
}
/** outline-style geometric edge strength (rpi passes_sg._geo_edges): depth in t1.r, normal in t2.rgb, full-res */
float izq(int2 q) { return 1.f / (t1[cl(q, int2(frameDim))].r + 0.02f); }
float3 nrmq(int2 q) { return t2[cl(q, int2(frameDim))].rgb; }
float geoEdge(int2 q)
{
    float c = izq(q);
    float lap = abs(izq(q + int2(0, -1)) + izq(q + int2(-1, 0)) - 4.f * c + izq(q + int2(1, 0)) + izq(q + int2(0, 1))) / c;
    float3 gx = (-nrmq(q + int2(-1, -1)) + nrmq(q + int2(1, -1)) - 2.f * nrmq(q + int2(-1, 0)) + 2.f * nrmq(q + int2(1, 0))
                 - nrmq(q + int2(-1, 1)) + nrmq(q + int2(1, 1))) / 8.f;
    float3 gy = (-nrmq(q + int2(-1, -1)) - 2.f * nrmq(q + int2(0, -1)) - nrmq(q + int2(1, -1))
                 + nrmq(q + int2(-1, 1)) + 2.f * nrmq(q + int2(0, 1)) + nrmq(q + int2(1, 1))) / 8.f;
    float3 mag = sqrt(gx * gx + gy * gy + 1e-12f);
    return max(lap * 4.f, max((mag.x + mag.y + mag.z) / 2.f - 0.1f, 0.f) / scale);
}
/** Sobel (/8, replicate) of lum(to_g(t0)) */
float lumG(int2 q) { return lum(toG(t0[cl(q, int2(frameDim))].rgb)); }
float2 sobelLumG(int2 q)
{
    float gx = (-lumG(q + int2(-1, -1)) + lumG(q + int2(1, -1)) - 2.f * lumG(q + int2(-1, 0)) + 2.f * lumG(q + int2(1, 0))
                - lumG(q + int2(-1, 1)) + lumG(q + int2(1, 1))) / 8.f;
    float gy = (-lumG(q + int2(-1, -1)) - 2.f * lumG(q + int2(0, -1)) - lumG(q + int2(1, -1))
                + lumG(q + int2(-1, 1)) + 2.f * lumG(q + int2(0, 1)) + lumG(q + int2(1, 1))) / 8.f;
    return float2(gx, gy);
}
/** cos of a large float32 argument with Cody-Waite reduction (GPU cos is inaccurate far from 0; torch uses a <=1 ulp cosf) */
float cosAcc(float a)
{
    float k = round(a * 0.15915494309189535f);
    float r = (a - k * 6.28125f) - k * 0.0019353071795864769f;
    return cos(r);
}
'''

MAIN = r'''
[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const int2 p = int2(tid.xy);
    if (any(p >= int2(dim))) return;
    if (mode == 1) { outT[p] = blur1d(p, int2(1, 0)); return; }
    if (mode == 2) { outT[p] = blur1d(p, int2(0, 1)); return; }
    const float3 x = t0[p].rgb;
    const float X = float(p.x) / scale, Y = float(p.y) / scale;   // rpi coords(): reference-px coordinates
__BODY__
}
'''

# per pass: (extra CB fields, kernel body).  `x` = t0 rgb at p (stage input), X/Y = reference-px coords.
K = {
    "Exposure": ("float gain;", "    outT[p] = float4(x * gain, 1.f);"),
    "TonemapAces": ("", """    float3 y = max(x, 0.f) * prescale;
    outT[p] = float4(clamp((y * (2.51f * y + 0.03f)) / (y * (2.43f * y + 0.59f) + 0.14f), 0.f, 1.f), 1.f);"""),
    "TonemapReinhard": ("", """    float3 y = max(x, 0.f) * prescale;
    outT[p] = float4(clamp(y * (1.f + y / (white * white)) / (1.f + y), 0.f, 1.f), 1.f);"""),
    "TonemapFilmic": ("", """    float3 y = max(x, 0.f) * prescale * 2.f;
    outT[p] = float4(clamp(hable3(y) / hable3(float3(white)).x, 0.f, 1.f), 1.f);"""),
    "Curves": ("", """    float3 y = max(x, 0.f);
    y = max(y + lift * (1.f - min(y, 1.f)), 1e-6f);
    outT[p] = float4(gain * pow(y, 1.f / gamma), 1.f);"""),
    "Lut": ("", """    float3 g = clamp(x, 0.f, 1.f) * 2.f - 1.f;
    float3 pos = ((g + 1.f) / 2.f) * 16.f;
    float3 f0 = floor(pos);
    int3 i0 = int3(f0), i1 = min(i0 + 1, 16);
    float3 w1 = pos - f0, w0 = (f0 + 1.f) - pos;
    float3 acc = 0.f;
    for (int c = 0; c < 8; c++)
    {
        int3 b = int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        float w = (b.x != 0 ? w1.x : w0.x) * (b.y != 0 ? w1.y : w0.y) * (b.z != 0 ? w1.z : w0.z);
        int3 i = int3(b.x != 0 ? i1.x : i0.x, b.y != 0 ? i1.y : i0.y, b.z != 0 ? i1.z : i0.z);
        acc += w * lutFn(nameId, float3(i) / 16.f);
    }
    outT[p] = float4(tlerp(x, acc, strength), 1.f);"""),
    "ColorBalance": ("", """    float l = lum(x);
    float3 y = l + saturation * (x - l);
    float3 m = float3(1.f + 0.4f * temperature + 0.15f * tint, 1.f - 0.3f * tint, 1.f - 0.4f * temperature + 0.15f * tint);
    outT[p] = float4(max(y * m, 0.f), 1.f);"""),
    "Fog": ("", """    float f = 1.f - exp(-density * max(t1[p].r - start, 0.f));
    outT[p] = float4(tlerp(x, float3(r, g, b), f), 1.f);"""),
    "Vignette": ("", """    float xx = linsp(p.x, int(frameDim.x)), yy = linsp(p.y, int(frameDim.y));
    float rr = sqrt(xx * xx + yy * yy) / 1.4142135623730951f;
    float t = clamp((rr - radius) / softness, 0.f, 1.f);
    outT[p] = float4(x * (1.f - strength * t * t * (3.f - 2.f * t)), 1.f);"""),
    "ChromaticAberration": ("float kk;", """    float2 base = float2(linsp(p.x, int(frameDim.x)), linsp(p.y, int(frameDim.y)));
    float rr = gridSample(t0, base * (1.f - kk), int2(frameDim)).r;
    float bb = gridSample(t0, base * (1.f + kk), int2(frameDim)).b;
    outT[p] = float4(rr, x.g, bb, 1.f);"""),
    "Blur": ("", ""),
    "Sharpen": ("", """    if (mode == 3)
    {
        float3 bl = blur1d(p, int2(0, 1)).rgb, s = t1[p].rgb;
        outT[p] = float4(max(s + amount * (s - bl), 0.f), 1.f);
    }"""),
    "Dof": ("", """    if (mode == 3)
    {
        float coc = clamp(abs(t4[p].r - focus) * 4.f, 0.f, 1.f) * 3.f;
        float3 o = max(1.f - abs(coc - 0.f), 0.f) * x;
        o += max(1.f - abs(coc - 1.f), 0.f) * t1[p].rgb;
        o += max(1.f - abs(coc - 2.f), 0.f) * t2[p].rgb;
        o += max(1.f - abs(coc - 3.f), 0.f) * t3[p].rgb;
        outT[p] = float4(o, 1.f);
    }"""),
    "Grain": ("", """    if (mode == 0)
    {
        float n;
        if (noiseSourceId == 1) n = t0[p].r;
        else
        {   // static hash Box-Muller N(0,1) (stand-alone use; parity runs feed the torch randn texture instead)
            uint h = pcg(uint(p.x) + 4099u * pcg(uint(p.y) + 1234u)), h2 = pcg(h);
            float u1 = (float(h >> 8) + 1.f) / 16777217.f, u2 = float(h2 >> 8) / 16777216.f;
            n = sqrt(-2.f * log(u1)) * cos(6.283185307179586f * u2);
        }
        outT[p] = float4(n, 0.f, 0.f, 1.f);
    }
    else if (mode == 4)
    {   // per-row sum and sum of squares of the blurred noise
        float s = 0.f, s2 = 0.f;
        for (int i = 0; i < int(frameDim.x); i++) { float v = t0[int2(i, p.y)].r; s += v; s2 += v * v; }
        outT[p] = float4(s, s2, 0.f, 1.f);
    }
    else if (mode == 5)
    {   // unbiased std over all pixels (torch .std())
        float s = 0.f, s2 = 0.f;
        for (int j = 0; j < int(frameDim.y); j++) { float2 v = t0[int2(0, j)].rg; s += v.x; s2 += v.y; }
        float N = float(frameDim.x) * float(frameDim.y);
        outT[p] = float4(sqrt(max((s2 - s * (s / N)) / (N - 1.f), 0.f)), 0.f, 0.f, 1.f);
    }
    else if (mode == 6)
    {
        float n = t1[p].r / max(t2[int2(0, 0)].r, 1e-6f);
        outT[p] = float4(max(x + amount * n, 0.f), 1.f);
    }"""),
    "Blend": ("", """    float3 a = x, b = t1[p].rgb, ac = clamp(a, 0.f, 1.f), bc = clamp(b, 0.f, 1.f), y;
    switch (modeId)
    {
    case 0: y = b; break;
    case 1: y = a * b; break;
    case 2: y = 1.f - (1.f - ac) * (1.f - bc); break;
    case 3: y = float3(ac.x < 0.5f ? 2.f * ac.x * bc.x : 1.f - 2.f * (1.f - ac.x) * (1.f - bc.x),
                       ac.y < 0.5f ? 2.f * ac.y * bc.y : 1.f - 2.f * (1.f - ac.y) * (1.f - bc.y),
                       ac.z < 0.5f ? 2.f * ac.z * bc.z : 1.f - 2.f * (1.f - ac.z) * (1.f - bc.z)); break;
    case 4: y = a + b; break;
    default: y = (1.f - 2.f * bc) * ac * ac + 2.f * bc * ac; break;
    }
    outT[p] = float4(tlerp(a, y, opacity), 1.f);"""),
    "MaskBlend": ("", """    float4 m4 = t2[p];
    float mv;
    switch (maskId)
    {
    case 0: case 1: case 2: mv = 1.f - m4.r; break;        // ao, shadow, depth_near
    case 3: mv = m4.r; break;                               // depth_far
    case 4: mv = 1.f - abs(m4.b); break;                    // fresnel (normal z)
    case 5: mv = clamp(lum(m4.rgb), 0.f, 1.f); break;       // specular
    default: mv = clamp(lum(x), 0.f, 1.f); break;           // luma of a
    }
    float m = sigm((mv - threshold) / softness);
    outT[p] = float4(tlerp(x, t1[p].rgb, m), 1.f);"""),
    "Palette": ("int L;", """    float3 c = toG(x);
    float l = lum(c);
    float q = clamp(softQuant(l, L, softness), 0.f, 1.f);
    float3 cd = float3(dark_r, dark_g, dark_b), cm = float3(mid_r, mid_g, mid_b), cli = float3(light_r, light_g, light_b);
    float3 lo = cd + (cm - cd) * clamp(2.f * q, 0.f, 1.f);
    float3 hi = cm + (cli - cm) * clamp(2.f * q - 1.f, 0.f, 1.f);
    float3 co = clamp((q < 0.5f ? lo : hi) + chroma * (c - l), 0.f, 1.f);
    outT[p] = float4(tlerp(x, fromG(co), strength), 1.f);"""),
    "Gooch": ("", """    float t = clamp(t1[p].r, 0.f, 1.f);
    float3 kc = float3(0.05f, 0.1f, 0.3f + 0.5f * cool) + 0.3f * x;
    float3 kw = float3(0.4f + 0.5f * warm, 0.4f + 0.4f * warm, 0.1f) + 0.3f * x;
    outT[p] = float4(tlerp(x, t * kw + (1.f - t) * kc, strength), 1.f);"""),
    "Hatching": ("float ca; float sa;", """    float t = pow(max(clamp(lum(x), 0.f, 1.f), 1e-6f), INV22);
    float s1 = 0.5f + 0.5f * cosAcc((6.283185307179586f * (X * ca + Y * sa)) / period);
    float s2 = 0.5f + 0.5f * cosAcc((6.283185307179586f * (-X * sa + Y * ca)) / period);
    float ink = max(sigm((s1 - (0.4f + 0.6f * t)) / 0.08f), p_cross * sigm((s2 - (0.6f + 1.f * t)) / 0.08f));
    outT[p] = float4(x * (1.f - strength * ink), 1.f);"""),
    "Halftone": ("float ca; float sa;", """    if (mode == 4) { outT[p] = float4(pow(clamp(lum(x), 1e-6f, 1.f), INV22), 0.f, 0.f, 1.f); return; }
    if (mode == 3)
    {
        float t = blur1d(p, int2(0, 1)).r;
        float3 s = t1[p].rgb;
        float u = (X * ca + Y * sa) / cell, v = (-X * sa + Y * ca) / cell;
        float du = u - floor(u) - 0.5f, dv = v - floor(v) - 0.5f;
        float d = sqrt(du * du + dv * dv + 1e-8f);
        float r = 0.72f * sqrt(max(1.f - t, 0.f) + 1e-6f);
        float ink = sigm((r - d) / 0.06f);
        outT[p] = float4(tlerp(s, float3(1.f - ink), strength), 1.f);
    }"""),
    "Pixelate": ("int k; int2 cells;", """    int2 fd = int2(frameDim), c;
    for (int a = 0; a < 2; a++)
    {   // upsample_nearest index (torch nearest_idx)
        int o = p[a], n = fd[a], m = cells[a];
        c[a] = n == m ? o : (n == 2 * m ? (o >> 1) : min(int(floor(float(o) * (float(m) / float(n)))), m - 1));
    }
    int2 s0 = (c * fd) / cells, s1 = ((c + 1) * fd + cells - 1) / cells;   // adaptive_avg_pool2d bin
    float3 acc = 0.f;
    for (int j = s0.y; j < s1.y; j++) for (int i = s0.x; i < s1.x; i++) acc += t0[int2(i, j)].rgb;
    outT[p] = float4(acc / float((s1.x - s0.x) * (s1.y - s0.y)), 1.f);"""),
    "Dither": ("int k; int L;", """    float b = BAYER[((p.y / k) % 4) * 4 + (p.x / k) % 4] / 16.f + 0.03125f;
    float Lf = float(L);
    float3 q = floor(clamp(x, 0.f, 1.f) * Lf + b) / Lf;
    outT[p] = float4(tlerp(x, q, strength), 1.f);"""),
    "Kuwahara": ("int r;", """    int2 fd = int2(frameDim);
    float3 mc[4];
    float var[4];
    float inv = 1.f / float((r + 1) * (r + 1));
    for (int qd = 0; qd < 4; qd++)
    {
        int2 off = int2((qd & 1) != 0 ? 0 : -r, (qd & 2) != 0 ? 0 : -r);
        float3 s = 0.f; float sl = 0.f, sl2 = 0.f;
        for (int j = 0; j <= r; j++) for (int i = 0; i <= r; i++)
        {
            float3 v = t0[cl(p + off + int2(i, j), fd)].rgb;
            float l = lum(v);
            s += v; sl += l; sl2 += l * l;
        }
        float ml = sl * inv;
        mc[qd] = s * inv; var[qd] = sl2 * inv - ml * ml;
    }
    float zmax = max(max(-var[0], -var[1]), max(-var[2], -var[3])) / 1e-4f;
    float w[4]; float ws = 0.f;
    for (int qd = 0; qd < 4; qd++) { w[qd] = exp(-var[qd] / 1e-4f - zmax); ws += w[qd]; }
    float3 o = 0.f;
    for (int qd = 0; qd < 4; qd++) o += (w[qd] / ws) * mc[qd];
    outT[p] = float4(o, 1.f);"""),
    "Posterise": ("int L;", """    outT[p] = float4(softQuant(x.r, L, softness), softQuant(x.g, L, softness), softQuant(x.b, L, softness), 1.f);"""),
    "Xdog": ("", """    if (mode == 4) { outT[p] = float4(clamp(lum(x), 0.f, 1.f), 0.f, 0.f, 1.f); return; }
    if (mode == 3)
    {
        float d = t1[p].r - t2[p].r;
        float ln = sigm((-d - threshold) / (0.3f * threshold));
        outT[p] = float4(x * (1.f - strength * ln), 1.f);
    }"""),
    "Watercolor": ("int2 hdim; float cP0; float cP1; float cP2; float cG; float cN;", """    if (mode == 4) { outT[p] = float4(toG(x), 1.f); return; }
    if (mode == 5)
    {
        int2 q = 2 * p;
        outT[p] = float4((lum(t0[q].rgb) + lum(t0[q + int2(1, 0)].rgb) + lum(t0[q + int2(0, 1)].rgb) + lum(t0[q + int2(1, 1)].rgb)) / 4.f, 0.f, 0.f, 1.f);
        return;
    }
    if (mode == 6) { outT[p] = float4(clamp(geoEdge(p), 0.f, 1.f), 0.f, 0.f, 1.f); return; }
    if (mode == 7)
    {
        float3 cb = t1[p].rgb;
        float l = lum(cb);
        float ecol = abs(upBil(t2, p, hdim, int2(frameDim)).r - l) * 6.f;
        float E = clamp(ecol + t3[p].r, 0.f, 1.f);
        float fb = vnoise(X, Y, cP0, 11);
        fb = fb + 0.5f * vnoise(X, Y, cP1, 28);
        fb = fb + 0.25f * vnoise(X, Y, cP2, 45);
        float np = (fb / 1.75f) * 0.6f + vnoise(X, Y, cG, 12) * 0.4f;
        float ng = vnoise(X, Y, cN, 13);
        float d = 1.f + (edge * 1.5f) * E + (paper * 0.8f) * (np - 0.5f) + (granulation * 1.f) * (ng - 0.5f) * (1.f - l);
        float3 co = cb * (1.f - (1.f - cb) * (d - 1.f));
        outT[p] = float4(tlerp(x, fromG(co), strength), 1.f);
    }"""),
    "Painterly": ("int2 hdim; int nh; float sig; float sqk;", """    if (mode == 4)
    {   // structure tensor of lum(to_g(x)) + 0.25 * normal-AOV gradients (t1)
        float2 gl = sobelLumG(p);
        int2 fd = int2(frameDim);
        float3 nx = (-t1[cl(p + int2(-1, -1), fd)].rgb + t1[cl(p + int2(1, -1), fd)].rgb - 2.f * t1[cl(p + int2(-1, 0), fd)].rgb
                     + 2.f * t1[cl(p + int2(1, 0), fd)].rgb - t1[cl(p + int2(-1, 1), fd)].rgb + t1[cl(p + int2(1, 1), fd)].rgb) / 8.f;
        float3 ny = (-t1[cl(p + int2(-1, -1), fd)].rgb - 2.f * t1[cl(p + int2(0, -1), fd)].rgb - t1[cl(p + int2(1, -1), fd)].rgb
                     + t1[cl(p + int2(-1, 1), fd)].rgb + 2.f * t1[cl(p + int2(0, 1), fd)].rgb + t1[cl(p + int2(1, 1), fd)].rgb) / 8.f;
        float3 nxx = nx * nx, nxy = nx * ny, nyy = ny * ny;
        outT[p] = float4(gl.x * gl.x + 0.25f * (nxx.x + nxx.y + nxx.z), gl.x * gl.y + 0.25f * (nxy.x + nxy.y + nxy.z),
                         gl.y * gl.y + 0.25f * (nyy.x + nyy.y + nyy.z), 1.f);
        return;
    }
    if (mode == 5) { int2 q = 2 * p; outT[p] = (t0[q] + t0[q + int2(1, 0)] + t0[q + int2(0, 1)] + t0[q + int2(1, 1)]) / 4.f; return; }
    if (mode == 6) { outT[p] = float4(toG(x), vnoise(X, Y, 2.f, 21)); return; }
    if (mode == 7)
    {
        int2 fd = int2(frameDim);
        float3 J = upBil(t1, p, hdim, fd).rgb;
        float E = J.x, Fm = J.y, G = J.z;
        float lam1 = 0.5f * (E + G + sqrt((E - G) * (E - G) + 4.f * (Fm * Fm) + 1e-12f));
        float tx = -Fm, ty = lam1 - G;
        float nr = sqrt(tx * tx + ty * ty + 1e-12f);
        float fl = nr < 1e-6f ? 1.f : 0.f;
        tx = tx / nr * (1.f - fl) + fl; ty = ty / nr * (1.f - fl);
        float2 base = float2(linsp(p.x, fd.x), linsp(p.y, fd.y));
        float2 off = float2(tx * 1.5f * scale * 2.f / float(max(fd.x - 1, 1)), ty * 1.5f * scale * 2.f / float(max(fd.y - 1, 1)));
        float4 acc = 0.f; float ws = 0.f;
        for (int k = -nh; k <= nh; k++)
        {
            float a = float(k) / sig;
            float w = exp(-0.5f * (a * a));
            float4 smp = k == 0 ? t2[p] : gridSample(t2, base + float(k) * off, fd);
            acc += w * smp; ws += w;
        }
        acc /= ws;
        float streak = ((acc.a - 0.5f) * 2.f) * sqk;
        float3 co = acc.rgb * (1.f + (p_texture * 0.2f) * clamp(streak, -1.f, 1.f));
        outT[p] = float4(tlerp(x, fromG(co), strength), 1.f);
    }"""),
    "Sketch": ("int r; int ns;", """    if (mode == 4)
    {   // depth in t1, normal in t2 (geoEdge), colour in t0
        float2 g = sobelLumG(p);
        outT[p] = float4(max(geoEdge(p), sqrt(g.x * g.x + g.y * g.y + 1e-12f) * 2.f / scale), 0.f, 0.f, 1.f);
        return;
    }
    if (mode == 5)
    {   // max_pool2d(k, 1, k//2): out-of-image taps ignored
        float m = -1e30f;
        for (int j = -r; j <= r; j++) for (int i = -r; i <= r; i++)
        {
            int2 q = p + int2(i, j);
            if (all(q >= 0) && all(q < int2(frameDim))) m = max(m, t0[q].r);
        }
        outT[p] = float4(m, 0.f, 0.f, 1.f);
        return;
    }
    if (mode == 6)
    {
        int2 fd = int2(frameDim);
        float2 base = float2(linsp(p.x, fd.x), linsp(p.y, fd.y));
        float keep = 1.f;
        for (int s = 0; s < ns; s++)
        {
            float dx = ((vnoise(X, Y, 24.f, 31 + 7 * s) + 0.5f * vnoise(X, Y, 12.f, 48 + 7 * s)) / 1.5f - 0.5f) * 2.f;
            float dy = ((vnoise(X, Y, 24.f, 32 + 7 * s) + 0.5f * vnoise(X, Y, 12.f, 49 + 7 * s)) / 1.5f - 0.5f) * 2.f;
            float2 off = float2(dx * jitter * scale * 2.f / float(max(fd.x - 1, 1)), dy * jitter * scale * 2.f / float(max(fd.y - 1, 1)));
            float es = gridSample(t1, base + off, fd).r;
            float m = sigm((es - threshold) / (0.15f * threshold));
            float brk = clamp(vnoise(X, Y, 10.f, 33 + 7 * s) - 0.2f, 0.f, 0.3f) / 0.3f;
            keep = keep * (1.f - 0.75f * m * brk);
        }
        float ink = 1.f - keep;
        float3 fill = tlerp(x, float3(0.9f), wash);
        outT[p] = float4(tlerp(x, fill * (1.f - ink), strength), 1.f);
    }"""),
}

EXTRA_FN = {
    "TonemapFilmic": r'''
float3 hable3(float3 x)
{
    const float A = 0.15f, B = 0.50f, C = 0.10f, D = 0.20f, E = 0.02f, F = 0.30f;
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}
''',
    "Lut": r'''
/** rpi passes._lut_fn evaluated at one lattice colour (17^3 LUT bake, D=b, H=g, W=r) */
float3 lutFn(int id, float3 x)
{
    float l = lum(x);
    switch (id)
    {
    case 0: {
        float w = sigm((l - 0.45f) / 0.12f);
        float3 tgt = (1.f - w) * float3(0.f, 0.45f, 0.55f) + w * float3(1.f, 0.6f, 0.3f);
        return clamp(x + 0.35f * (tgt * l * 2.f - x), 0.f, 1.f); }
    case 1: {
        float3 ov = l < 0.5f ? 2.f * x * l : 1.f - 2.f * (1.f - x) * (1.f - l);
        return clamp(0.4f * x + 0.6f * ov, 0.f, 1.f) * 0.5f + 0.5f * clamp(l + 0.4f * (x - l), 0.f, 1.f); }
    case 2:
        return clamp(float3(0.393f * x.r + 0.769f * x.g + 0.189f * x.b, 0.349f * x.r + 0.686f * x.g + 0.168f * x.b,
                            0.272f * x.r + 0.534f * x.g + 0.131f * x.b), 0.f, 1.f);
    case 3:
        return clamp(float3(clamp(x.r * 1.15f - 0.05f, 0.f, 1.f), 1.f / (1.f + exp(-(x.g - 0.5f) * 8.f)), x.b * 0.7f + 0.15f), 0.f, 1.f);
    case 4:
        return float3(clamp(1.2f * (l - 0.5f) + 0.5f, 0.f, 1.f));
    case 5:
        return clamp(x * float3(1.12f, 1.f, 0.82f) + 0.02f, 0.f, 1.f);
    default:
        return clamp(x * float3(0.85f, 0.98f, 1.15f), 0.f, 1.f);
    }
}
''',
    "Dither": "static const float BAYER[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };\n",
    "Grain": "uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }\n",
}

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_ts.py")).read()
ns = {"__name__": "gen_spec", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_ts.py")}
exec(compile(src.split("TEMPLATE = r'''")[0], "gen_ts.py", "exec"), ns)  # SPECS only, no file writes
RENAMED = ("sigma", "cross", "length", "texture", "smooth")
n = 0
for name, rpi, f, d, cats, ins, desc, body in ns["SPECS"]:
    extra, kern = K[name]
    params = "\n".join(f"    int {k}Id;" if k in cats else f"    float {'p_' + k if k in RENAMED else k};" for k in d)
    ex = "\n".join(f"    {e.strip()};" for e in extra.split(";") if e.strip())
    head = (f"/** {name}: port of rpi `{rpi}` ({f}). {desc}. Generated by plugins_npr/tools/gen_slang.py. */\n"
            "cbuffer CB\n{\n    uint2 frameDim;\n    uint2 dim;\n    float scale;\n    int mode;\n    float sigma;\n    int R;\n"
            f"{params}\n{ex + chr(10) if ex else ''}}}\n")
    s = head + LIB + EXTRA_FN.get(name, "") + MAIN.replace("__BODY__", kern)
    open(os.path.join(OUT, f"{name}.cs.slang"), "w").write(s)
    n += 1
print(n, "Slang shaders written")
