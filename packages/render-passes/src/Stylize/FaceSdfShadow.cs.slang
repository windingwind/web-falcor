/**
 * FaceSdfShadow (see FaceSdfShadow.ts): the art-directed face shadow of anime characters from a head-space threshold map.
 *
 * One dispatch per threshold map in use. A face pixel (CharacterStyleMask style: part Face with a head) belongs to the
 * dispatch of its head's map; the dispatch of map slot 0 also writes every pixel that is not a face pixel of another
 * slot, so each pixel is written exactly once per frame:
 *   - face pixel of an active head (posed, with a key light): map coordinates from the head-planar projection of posW
 *     (or from texC), mirrored when the light comes from the character's right; coverage = 1 - a smoothstep band around
 *     the head's light threshold; dst = color * lerp(1, shadow colour, strength * coverage);
 *   - every other pixel: dst = color, faceShadow = 0.
 * faceShadow: r = coverage (1 = shadow), g = threshold map value, b = light threshold, a = 1 on evaluated face pixels.
 * Map coordinate conventions are documented in FaceShadowMap.ts.
 */

/** Mirrors CharacterPart.Face in CharacterStyleBindings.ts (the style output stores the part in r). */
static const uint kCharacterPartFace = 2;

/** Values mirror the FaceShadowMapping enum in FaceSdfShadow.ts. */
static const uint kMappingHeadPlanar = 0;
static const uint kMappingTextureCoordinates = 1;

/** 48 bytes; mirrors packHeadRecords() in FaceSdfShadow.ts. */
struct FaceShadowHead
{
    float4 uRow;       ///< u = dot(uRow, float4(posW, 1)).
    float4 vRow;       ///< v = dot(vRow, float4(posW, 1)).
    float threshold;   ///< Light threshold t in [0, 1] for this frame.
    uint mirrored;     ///< 1 when the light comes from the character's right: sample at u -> 1 - u.
    uint mapSlot;      ///< Threshold map dispatch the head's pixels belong to.
    uint active;       ///< 0 without a node pose or key light this frame: the head's pixels pass through.
};

cbuffer CB
{
    uint2 gFrameDim;
    uint gHeadCount;
    uint gMapSlot;          ///< Slot of the map bound in this dispatch.
    uint gMapping;          ///< kMapping*.
    float gSoftness;        ///< Total width of the anti-aliasing band, in threshold units.
    float gStrength;
    float3 gShadowColor;    ///< Linear multiplier of shadowed face pixels.
};

Texture2D<float4> gColor;
Texture2D<float4> gStyle;
Texture2D<float4> gPosW;
Texture2D<float4> gTexC;
Texture2D<float4> gThresholdMap;   ///< Threshold in r.
StructuredBuffer<FaceShadowHead> gHeads;

RWTexture2D<float4> gDst;
RWTexture2D<float4> gFaceShadow;

/** Bilinear lookup with clamp-to-edge; done by hand so the CPU mirror (sampleFaceShadowMap) reproduces it exactly. */
float sampleThresholdMap(float2 uv)
{
    uint width, height;
    gThresholdMap.GetDimensions(width, height);
    const float2 size = float2(width, height);
    const float2 position = uv * size - 0.5f;
    const float2 origin = floor(position);
    const float2 fraction = position - origin;
    const int2 maximum = int2(width, height) - 1;
    const int2 texel0 = clamp(int2(origin), int2(0), maximum);
    const int2 texel1 = clamp(int2(origin) + 1, int2(0), maximum);
    const float top = lerp(gThresholdMap[uint2(texel0.x, texel0.y)].r, gThresholdMap[uint2(texel1.x, texel0.y)].r, fraction.x);
    const float bottom = lerp(gThresholdMap[uint2(texel0.x, texel1.y)].r, gThresholdMap[uint2(texel1.x, texel1.y)].r, fraction.x);
    return lerp(top, bottom, fraction.y);
}

/** Mirrors faceShadowCoverage in FaceShadowMap.ts: lit when the map value exceeds the threshold. */
float shadowCoverage(float mapValue, float threshold)
{
    if (gSoftness <= 0.f) return mapValue > threshold ? 0.f : 1.f;
    return 1.f - smoothstep(threshold - 0.5f * gSoftness, threshold + 0.5f * gSoftness, mapValue);
}

/** Head index of a face pixel, or -1 for every other pixel (style b stores head index + 1). */
int faceHeadIndex(float4 style)
{
    if (style.a == 0.f || uint(style.r + 0.5f) != kCharacterPartFace) return -1;
    const int head = int(style.b + 0.5f) - 1;
    return head >= 0 && uint(head) < gHeadCount ? head : -1;
}

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint2 pixel = tid.xy;
    if (any(pixel >= gFrameDim)) return;

    const float4 color = gColor[pixel];
    const int headIndex = faceHeadIndex(gStyle[pixel]);
    const float4 position = gPosW[pixel];
    FaceShadowHead head;
    bool evaluate = false;
    if (headIndex >= 0 && position.w != 0.f)
    {
        head = gHeads[headIndex];
        // Pixels of another slot's head are written by that slot's dispatch.
        if (head.mapSlot != gMapSlot) return;
        evaluate = head.active != 0;
    }
    else if (gMapSlot != 0)
    {
        return;
    }

    if (!evaluate)
    {
        gDst[pixel] = color;
        gFaceShadow[pixel] = float4(0.f);
        return;
    }

    float2 uv = gMapping == kMappingTextureCoordinates ? gTexC[pixel].xy
                                                         : float2(dot(head.uRow, float4(position.xyz, 1.f)), dot(head.vRow, float4(position.xyz, 1.f)));
    if (head.mirrored != 0) uv.x = 1.f - uv.x;
    const float mapValue = sampleThresholdMap(uv);
    const float coverage = shadowCoverage(mapValue, head.threshold);
    const float weight = gStrength * coverage;
    // A zero weight keeps the colour bit for bit (lit pixels and strength 0).
    gDst[pixel] = weight == 0.f ? color : float4(color.rgb * lerp(float3(1.f), gShadowColor, weight), color.a);
    gFaceShadow[pixel] = float4(coverage, mapValue, head.threshold, 1.f);
}
