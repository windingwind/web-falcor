/**
 * HairHighlights (see HairHighlights.ts): a two-lobe Kajiya-Kay strand highlight added to hair pixels.
 *
 * Per hair pixel, with N the shading normal, L the unit direction towards the light, V towards the camera and
 * H = normalize(L + V):
 *  1. strand axis S: the G-buffer tangent T, Gram-Schmidt orthogonalised against N, or the bitangent cross(N, T) * w
 *     (w = tangent handedness) when the material's hair strand axis is Bitangent;
 *  2. per lobe, the shifted strand S' = normalize(S + (lobeShift + materialShift) * N) and the strand term
 *     sin(S', H)^exponent = sqrt(1 - dot(S', H)^2)^exponent (Kajiya and Kay 1989); it is 1 where S' is orthogonal to H,
 *     so the band runs across the strands and moves towards +S for positive shifts (Scheuermann, GDC 2004);
 *  3. Painted band mode thresholds each strand term into a flat band with a smoothstep edge;
 *  4. highlight = strength * terminator(N.L) * (primaryColor * primary + secondaryColor * secondary * sparkle),
 *     where primaryColor and secondaryColor already hold the light radiance, the intensities and the tint, and sparkle
 *     is the seeded strand noise across the strands (texture-coordinate space, so it sticks to the surface).
 * dst = color + highlight on hair pixels (CharacterStyleMask hair alpha 1) with geometry and a valid tangent; every
 * other pixel, and every pixel when strength is 0, is copied unchanged.
 */

/** Values mirror the HairBandMode enum in HairHighlightSettings.ts. */
static const uint kBandModeContinuous = 0;
static const uint kBandModePainted = 1;

/**
 * CharacterStyleMask writes the HairStrandAxis value (CharacterStyleBindings.ts: Tangent 0, Bitangent 1) to hair.r as a
 * float; 0.5 separates the two.
 */
static const float kStrandAxisBitangentThreshold = 0.5f;

// The highlight fades in over the first 0.2 of N.L (about 11.5 degrees past the terminator), so the band does not end
// in a hard edge where the light grazes the surface and continues smoothly as the light or the surface turns.
static const float kTerminatorWidth = 0.2f;
// Below this squared length a vector is treated as degenerate (no strand direction, or L and V opposite).
static const float kDegenerateLengthSquared = 1e-12f;
// 2^-24: maps the top 24 bits of a hash to [0, 1) exactly in float32.
static const float kHashToUnit = 1.f / 16777216.f;

cbuffer CB
{
    uint2 gFrameDim;
    float gStrength;          ///< 0 = identity (checked before anything else).
    uint gBandMode;           ///< kBandMode*.
    float3 gCameraPosition;   ///< World-space camera position.
    float gPrimaryShift;
    float3 gLightDirection;   ///< Unit, towards the light.
    float gSecondaryShift;
    float3 gPrimaryColor;     ///< Light radiance * primary intensity.
    float gPrimaryExponent;
    float3 gSecondaryColor;   ///< Light radiance * secondary intensity * secondary tint.
    float gSecondaryExponent;
    float gBandThreshold;
    float gBandSoftness;
    float gSparkle;           ///< 0 = no strand noise.
    float gSparkleFrequency;  ///< Noise cells per texture-coordinate unit.
    uint gSeed;
    uint gHasTexC;            ///< 0: texC unconnected, the sparkle is off.
};

Texture2D<float4> gColor;
Texture2D<float4> gNormW;
Texture2D<float4> gTangentW;
Texture2D<float4> gPosW;
Texture2D<float4> gHair;
Texture2D<float2> gTexC;
RWTexture2D<float4> gDst;

/** "lowbias32" integer hash (Chris Wellons, hash-prospector, public domain): full avalanche in two multiplies. */
uint hashUint(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

/** Noise value in [0, 1) of an integer cell for the seed. */
float cellNoise(int cell, uint seed)
{
    return float(hashUint(uint(cell) + hashUint(seed)) >> 8) * kHashToUnit;
}

/**
 * Smooth 1D value noise across the strands: cells interpolated with a smoothstep, so it is continuous everywhere and the
 * sparkle never pops when the surface moves under the pixel.
 */
float strandNoise(float coordinate)
{
    const float scaled = coordinate * gSparkleFrequency;
    const float cellFloor = floor(scaled);
    const float fraction = scaled - cellFloor;
    const int cell = int(cellFloor);
    const float weight = fraction * fraction * (3.f - 2.f * fraction);
    return lerp(cellNoise(cell, gSeed), cellNoise(cell + 1, gSeed), weight);
}

/** Kajiya-Kay strand term of the strand axis shifted by `shift` normals: sin(S', H)^exponent. */
float strandTerm(float3 strand, float3 normal, float shift, float3 halfVector, float exponent)
{
    const float3 shifted = normalize(strand + shift * normal);
    const float cosine = dot(shifted, halfVector);
    const float sine = sqrt(max(1.f - cosine * cosine, 0.f));
    return pow(sine, exponent);
}

/** Painted mode: a flat band where the strand term exceeds the threshold, with a smoothstep edge of the softness. */
float paintBand(float term)
{
    if (gBandMode != kBandModePainted) return term;
    if (gBandSoftness <= 0.f) return term >= gBandThreshold ? 1.f : 0.f;
    const float halfSoftness = 0.5f * gBandSoftness;
    return smoothstep(gBandThreshold - halfSoftness, gBandThreshold + halfSoftness, term);
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;

    const float4 color = gColor[pixel];
    const float4 hair = gHair[pixel];
    const float4 position = gPosW[pixel];
    const float4 tangent = gTangentW[pixel];
    // Falcor marks a missing tangent with handedness 0 (GBufferRaster keeps the sign, preserving zero).
    if (gStrength == 0.f || hair.a == 0.f || position.w == 0.f || tangent.w == 0.f)
    {
        gDst[pixel] = color;
        return;
    }

    const float3 normal = normalize(gNormW[pixel].xyz);
    const float3 tangentInPlane = tangent.xyz - dot(tangent.xyz, normal) * normal;
    const float3 halfVectorSum = gLightDirection + normalize(gCameraPosition - position.xyz);
    if (dot(tangentInPlane, tangentInPlane) < kDegenerateLengthSquared || dot(halfVectorSum, halfVectorSum) < kDegenerateLengthSquared)
    {
        gDst[pixel] = color;
        return;
    }

    const float3 orthogonalTangent = normalize(tangentInPlane);
    const bool alongBitangent = hair.r > kStrandAxisBitangentThreshold;
    const float3 strand = alongBitangent ? cross(normal, orthogonalTangent) * tangent.w : orthogonalTangent;
    const float3 halfVector = normalize(halfVectorSum);
    const float materialShift = hair.g;

    const float primary = paintBand(strandTerm(strand, normal, gPrimaryShift + materialShift, halfVector, gPrimaryExponent));
    float secondary = paintBand(strandTerm(strand, normal, gSecondaryShift + materialShift, halfVector, gSecondaryExponent));
    if (gHasTexC != 0 && gSparkle > 0.f)
    {
        // The strands run along the strand axis, so the noise varies with the other texture coordinate.
        const float2 texC = gTexC[pixel];
        const float acrossStrands = alongBitangent ? texC.x : texC.y;
        secondary *= 1.f - gSparkle * strandNoise(acrossStrands);
    }

    const float terminator = smoothstep(0.f, kTerminatorWidth, dot(normal, gLightDirection));
    const float3 highlight = gStrength * terminator * (gPrimaryColor * primary + gSecondaryColor * secondary);
    gDst[pixel] = float4(color.rgb + highlight, color.a);
}
