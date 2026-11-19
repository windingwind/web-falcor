/**
 * DepthAwareTimeEcho, composite kernel: blends up to kMaxEchoes past copies of the subject over the live frame.
 *
 * Per pixel, every echo sample that lies in front of the live surface (by more than gDepthBias) is kept; the kept
 * samples are sorted far to near and blended over the live color with their opacity, so an older copy standing in
 * front of a newer one correctly covers it and nothing shows through live geometry nearer than the echo.
 * Screen reprojection reads each echo at the same pixel; world reprojection reads the splat buffers written by
 * TimeEchoSplat.cs.slang and closes one-pixel cracks left by magnified splats.
 */
import RenderPasses.Temporal.EchoProjection;

// Eight slots plus the frame inputs stay within WebGPU's guaranteed 16 sampled textures per shader stage.
static const uint kMaxEchoes = 8;
static const uint kOpacityVectors = kMaxEchoes / 4;

/** Values of gReprojection; mirror EchoReprojection in DepthAwareTimeEcho.ts. */
static const uint kReprojectScreen = 0;
static const uint kReprojectWorld = 1;

// Rec. 709 luminance weights, used to tint echoes at constant brightness.
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);
// Live pixels without geometry (sky) are infinitely far away, so any echo in front of the camera covers them.
static const float kNoGeometryDepth = 3.4e38f;

cbuffer CB
{
    uint2 gDimensions;
    uint gEchoCount;    ///< Bound echo slots this frame, newest first.
    uint gReprojection;
    float gDepthBias;   ///< Metres an echo must lie in front of the live surface to show.
    float gTintStrength;
    float3 gTint;
    float4 gEchoOpacity[kOpacityVectors]; ///< Opacity per slot, four slots per vector.
    EchoCamera gCamera;
};

Texture2D<float4> gSource;
Texture2D<float4> gPosition;
// WGSL has no arrays of separately bound textures, so the history slots are bound one by one.
Texture2D<float4> gEcho0;
Texture2D<float4> gEcho1;
Texture2D<float4> gEcho2;
Texture2D<float4> gEcho3;
Texture2D<float4> gEcho4;
Texture2D<float4> gEcho5;
Texture2D<float4> gEcho6;
Texture2D<float4> gEcho7;
StructuredBuffer<uint> gNearestDepth;
StructuredBuffer<uint> gNearestTexel;
RWTexture2D<float4> gDestination;

/** One echo's contribution at a pixel. */
struct EchoSample
{
    float3 color;
    float depth;
    float opacity;
};

/** Captured value of history slot `slot` at `texel`: rgb = color, a = capture view depth (0 = empty). */
float4 loadEcho(uint slot, uint2 texel)
{
    switch (slot)
    {
    case 0: return gEcho0[texel];
    case 1: return gEcho1[texel];
    case 2: return gEcho2[texel];
    case 3: return gEcho3[texel];
    case 4: return gEcho4[texel];
    case 5: return gEcho5[texel];
    case 6: return gEcho6[texel];
    default: return gEcho7[texel];
    }
}

float echoOpacity(uint slot)
{
    return gEchoOpacity[slot / 4][slot % 4];
}

/** Inverse of the depth key written by TimeEchoSplat (larger key = nearer, 0 = empty). */
float depthFromKey(uint key)
{
    return asfloat(~key);
}

/** Splat winner of `slot` at `pixel`: the texel index + 1 (0 = none); depth in the current view via `key`. */
uint splatWinner(uint slot, int2 pixel, out uint key)
{
    const uint element = slot * gDimensions.x * gDimensions.y + uint(pixel.y) * gDimensions.x + uint(pixel.x);
    key = gNearestDepth[element];
    return gNearestTexel[element];
}

/**
 * The splat winner at `pixel`, or for an empty pixel whose two opposite neighbours (left/right or up/down) were
 * both hit, the nearer neighbour. Forward splats leave such one-pixel cracks when an echo is magnified (the camera
 * moved closer); requiring hits on both sides closes cracks without dilating silhouettes.
 */
uint splatWinnerWithCrackFill(uint slot, int2 pixel, out uint key)
{
    const uint own = splatWinner(slot, pixel, key);
    if (own != 0) return own;
    const int2 axes[2] = { int2(1, 0), int2(0, 1) };
    for (uint axis = 0; axis < 2; axis++)
    {
        const int2 before = pixel - axes[axis];
        const int2 after = pixel + axes[axis];
        if (any(before < 0) || any(after >= int2(gDimensions))) continue;
        uint keyBefore, keyAfter;
        const uint texelBefore = splatWinner(slot, before, keyBefore);
        const uint texelAfter = splatWinner(slot, after, keyAfter);
        if (texelBefore == 0 || texelAfter == 0) continue;
        key = max(keyBefore, keyAfter);
        return keyBefore >= keyAfter ? texelBefore : texelAfter;
    }
    key = 0;
    return 0;
}

/** Reads slot `slot` at `pixel`; returns false when the echo has no subject there. */
bool fetchEcho(uint slot, int2 pixel, out EchoSample sample)
{
    sample.opacity = echoOpacity(slot);
    if (gReprojection == kReprojectScreen)
    {
        const float4 echo = loadEcho(slot, uint2(pixel));
        sample.color = echo.rgb;
        sample.depth = echo.a;
        return echo.a > 0.f;
    }
    uint key;
    const uint winner = splatWinnerWithCrackFill(slot, pixel, key);
    if (winner == 0) return false;
    const uint texelIndex = winner - 1;
    const uint2 texel = uint2(texelIndex % gDimensions.x, texelIndex / gDimensions.x);
    sample.color = loadEcho(slot, texel).rgb;
    sample.depth = depthFromKey(key);
    return true;
}

/** Tint at constant luminance: strength 0 keeps the captured color, 1 gives a monochrome copy in gTint. */
float3 tintEcho(float3 color)
{
    const float3 monochrome = dot(color, kLuminanceWeights) * gTint;
    return lerp(color, monochrome, gTintStrength);
}

[numthreads(16, 16, 1)]
void main(uint3 thread: SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 source = gSource[pixel];
    const float4 positionW = gPosition[pixel];
    const float liveDepth = positionW.w != 0.f ? viewDepth(gCamera, positionW.xyz) : kNoGeometryDepth;

    // Gather the echoes in front of the live surface, kept sorted from far to near (insertion sort; at most 8).
    EchoSample visible[kMaxEchoes];
    uint visibleCount = 0;
    for (uint slot = 0; slot < gEchoCount; slot++)
    {
        EchoSample sample;
        if (!fetchEcho(slot, int2(pixel), sample)) continue;
        if (sample.opacity <= 0.f || sample.depth + gDepthBias >= liveDepth) continue;
        uint insertAt = visibleCount;
        while (insertAt > 0 && visible[insertAt - 1].depth < sample.depth)
        {
            visible[insertAt] = visible[insertAt - 1];
            insertAt--;
        }
        visible[insertAt] = sample;
        visibleCount++;
    }

    float3 color = source.rgb;
    for (uint index = 0; index < visibleCount; index++)
    {
        color = lerp(color, tintEcho(visible[index].color), visible[index].opacity);
    }
    gDestination[pixel] = float4(color, source.a);
}
