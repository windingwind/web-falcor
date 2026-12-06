/** MotionBlur kernels (see MotionBlur.ts): McGuire et al. 2012 reconstruction filter with C4 sky velocity
 *  reprojection and Guertin et al. 2014 tile classification (static / uniform-velocity / mixed).
 *  Velocities are half-extents in pixels: V = gHalfExtentScale * mvec * frameDim, |V| <= gTileSize. */

cbuffer CB
{
    uint2 gFrameDim;
    uint2 gTileDim;
    uint gTileSize;
    float gHalfExtentScale;  // 0.5 * shutter
    uint gSampleCount;
    float gSoftZ;            // soft depth-compare extent, relative to the centre depth
    uint gNoise;
    uint gFrame;
    uint gHasSkyReproj;
    float _pad0;
    float3 gCamPos;
    float _pad1;
    float3 gCamFwd;
    float _pad2;
    float3 gCamU;
    float _pad3;
    float3 gCamV;
    float _pad4;
    float3 gCamW;
    float _pad5;
    float4x4 gPrevViewProj;
}

Texture2D<float4> gColor;
Texture2D<float4> gMvec;
Texture2D<float4> gPosW;
#ifdef USE_VIEW_DEPTH
Texture2D<float> gViewDepth;
#endif
Texture2D<float4> gTileIn;
RWTexture2D<float4> gOut;

bool isBackground(uint2 p)
{
#ifdef USE_VIEW_DEPTH
    return gViewDepth[p].r <= 0.f;
#else
    return gPosW[p].w == 0.f;
#endif
}

float2 skyVelocityUv(uint2 p)
{
    const float2 uv = (float2(p) + 0.5f) / float2(gFrameDim);
    const float2 ndc = float2(uv.x * 2.f - 1.f, 1.f - uv.y * 2.f);
    const float3 dirW = normalize(gCamU * ndc.x + gCamV * ndc.y + gCamW);
    const float4 prevClip = mul(gPrevViewProj, float4(dirW, 0.f));
    if (prevClip.w <= 1e-6f) return float2(0.f);
    const float2 prevNdc = prevClip.xy / prevClip.w;
    const float2 prevUv = float2(0.5f * prevNdc.x + 0.5f, 0.5f - 0.5f * prevNdc.y);
    return prevUv - uv;
}

float2 velocity(uint2 p)
{
    float2 mv = (gHasSkyReproj != 0 && isBackground(p)) ? skyVelocityUv(p) : gMvec[p].xy;
    float2 v = mv * float2(gFrameDim) * gHalfExtentScale;
    const float l = length(v);
    if (l > float(gTileSize)) v *= float(gTileSize) / l;
    return v;
}

[numthreads(8, 8, 1)]
void tileMaxMain(uint3 tid: SV_DispatchThreadID)
{
    const uint2 t = tid.xy;
    if (any(t >= gTileDim)) return;
    float2 best = float2(0.f);
    float bestL = -1.f;
    float2 vLo = float2(1e30f);
    float2 vHi = float2(-1e30f);
    for (uint y = 0; y < gTileSize; y++)
    {
        for (uint x = 0; x < gTileSize; x++)
        {
            const uint2 p = t * gTileSize + uint2(x, y);
            if (any(p >= gFrameDim)) continue;
            const float2 v = velocity(p);
            const float l = dot(v, v);
            if (l > bestL) { bestL = l; best = v; }
            vLo = min(vLo, v);
            vHi = max(vHi, v);
        }
    }
    const float spread = bestL >= 0.f ? length(vHi - vLo) : 0.f;
    gOut[t] = float4(best, spread, 1.f);
}

[numthreads(8, 8, 1)]
void neighborMaxMain(uint3 tid: SV_DispatchThreadID)
{
    const int2 t = int2(tid.xy);
    if (any(t >= int2(gTileDim))) return;
    float2 best = float2(0.f);
    float bestL = -1.f;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            const int2 q = t + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(gTileDim))) continue;
            const float2 v = gTileIn[uint2(q)].xy;
            const float l = dot(v, v);
            if (l > bestL) { bestL = l; best = v; }
        }
    }
    // Conservative global 3x3 neighborhood spread bound: for any pixel p in tile q,
    // |v(p) - best| <= tileSpread(q) + |vMax(q) - best|, so the pairwise diameter across the entire 3x3
    // neighborhood is bounded by 2 * maxDev. Only classify uniform when this upper bound is < 0.5 px.
    float maxDev = 0.f;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            const int2 q = t + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(gTileDim))) continue;
            const float4 tile = gTileIn[uint2(q)];
            maxDev = max(maxDev, tile.z + length(tile.xy - best));
        }
    }
    const bool isUniform = bestL >= 0.f && (2.f * maxDev < 0.5f);
    gOut[uint2(t)] = float4(best, isUniform ? 1.f : 0.f, 1.f);
}

float depthAt(uint2 p)
{
#ifdef USE_VIEW_DEPTH
    const float d = gViewDepth[p].r;
    return d > 0.f ? d : 1e30f;
#else
    const float4 pw = gPosW[p];
    return pw.w != 0.f ? dot(pw.xyz - gCamPos, gCamFwd) : 1e30f;
#endif
}

float softDepthCompare(float za, float zb, float extent) { return saturate(1.f - (za - zb) / extent); }
float cone(float dist, float vLen) { return saturate(1.f - dist / vLen); }
float cylinder(float dist, float vLen) { return 1.f - smoothstep(0.95f * vLen, 1.05f * vLen, dist); }
float ign(float2 p) { return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f)))); }

[numthreads(16, 16, 1)]
void gatherMain(uint3 tid: SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    if (any(pix >= gFrameDim)) return;
    const float4 cX = gColor[pix];
    const float4 tile = gTileIn[min(pix / gTileSize, gTileDim - 1)];
    const float2 vN = tile.xy;
    if (length(vN) <= 0.5f) { gOut[pix] = cX; return; }

    const float j = gNoise != 0 ? ign(float2(pix) + float(gFrame % 64u) * 5.588238f) - 0.5f : 0.f;
    const uint S = gSampleCount;
    const float2 X = float2(pix) + 0.5f;

    // Fast uniform-velocity tile path (C4): constant velocity across the 3x3 neighborhood, no depth/cone weight needed.
    if (tile.z > 0.5f)
    {
        float3 sum = cX.rgb;
        float weight = 1.f;
        for (uint i = 0; i < S; i++)
        {
            if (i == (S - 1) / 2) continue;
            const float t = lerp(-1.f, 1.f, (float(i) + j + 1.f) / float(S + 1));
            const int2 Yi = int2(floor(X + vN * t));
            if (any(Yi < 0) || any(Yi >= int2(gFrameDim))) continue;
            sum += gColor[uint2(Yi)].rgb;
            weight += 1.f;
        }
        gOut[pix] = float4(sum / weight, cX.a);
        return;
    }

    const float2 vX = velocity(pix);
    const float vXLen = max(length(vX), 0.5f);
    const float zX = depthAt(pix);
    const float extent = max(gSoftZ * min(zX, 1e6f), 1e-4f);
    float weight = 1.f / vXLen;
    float3 sum = cX.rgb * weight;
    for (uint i = 0; i < S; i++)
    {
        if (i == (S - 1) / 2) continue;
        const float t = lerp(-1.f, 1.f, (float(i) + j + 1.f) / float(S + 1));
        const float2 Yf = X + vN * t;
        const int2 Yi = int2(floor(Yf));
        if (any(Yi < 0) || any(Yi >= int2(gFrameDim))) continue;
        const uint2 Y = uint2(Yi);
        const float zY = depthAt(Y);
        const float dist = length(vN * t);
        // softDepthCompare(za, zb) = 1 when za is closer (positive view depth): f = Y in front of X, b = Y behind X
        const float f = softDepthCompare(zY, zX, extent);
        const float b = softDepthCompare(zX, zY, extent);
        const float vYLen = max(length(velocity(Y)), 0.5f);
        const float a = f * cone(dist, vYLen) + b * cone(dist, vXLen) + cylinder(dist, vYLen) * cylinder(dist, vXLen) * 2.f;
        weight += a;
        sum += a * gColor[Y].rgb;
    }
    gOut[pix] = float4(sum / weight, cX.a);
}
