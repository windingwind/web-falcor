/**
 * AnimeSky kernel (see AnimeSky.ts; AnimeSkyModel.ts documents the model and evaluateAnimeSky() is the CPU reference of
 * this shader): a painted zenith-horizon gradient and sun glow over the incoming sky, and art-directed cumulus on a sky
 * plane with crisp billowed silhouettes, lit and shadow tones, a lit rim and a silver lining, all following the sun.
 * Up axis +y. Geometry pixels (posW.w != 0) pass `color` through unchanged.
 */

cbuffer CB
{
    uint2 gFrameDim;
    uint gHasColor;
    uint gHasPosition;

    // Camera rays: d = normalize(gCameraForward + ndc.x * gCameraRight - ndc.y * gCameraUp).
    float3 gCameraRight;    ///< Right * tan(fovY / 2) * aspect.
    float3 gCameraUp;       ///< Up * tan(fovY / 2).
    float3 gCameraForward;

    float3 gSun;            ///< Unit vector towards the sun.
    float2 gSunPlane;       ///< Sun direction projected into the sky plane (xz), normalised; 0 when the sun is at the zenith.

    // Density field.
    uint gSalt;             ///< seed * kSeedStride.
    uint gOctaves;
    float gCoverage;
    float gScale;
    float gCurvature;
    float gBillowScale;
    float gBillowStrength;
    float gSoftHalfWidth;   ///< (1 - edgeSharpness) * kSoftEdgeHalfWidth, in density units.
    float gHorizonFade;
    float2 gWindOffset;     ///< wind * time.

    // Tones.
    float3 gLitColour;
    float gToneOffset;
    float3 gShadowColour;
    float gLitBias;
    float3 gRimColour;
    float gToneSoftness;
    float gRimWidth;
    float gSilverLining;

    // Background.
    float3 gZenithColour;
    float gGradientAmount;
    float3 gHorizonColour;
    float gGradientExponent;
    float3 gSunGlowColour;
    float gSunGlow;
    float gSunGlowExponent;
};

Texture2D<float4> gColor;
Texture2D<float4> gPosW;
RWTexture2D<float4> gDst;

// Seed stride and salt offsets: the mass octaves use salts kMassSalt + 0..7 and the billows kPuffSalt, so the hashed
// lattices never coincide for one seed; the odd stride spreads neighbouring seeds apart.
static const uint kSeedStride = 131u;
static const uint kMassSalt = 0u;
static const uint kPuffSalt = 64u;
// fBm: lacunarity slightly off 2 and a 36.87-degree rotation per octave (cos 0.8, sin 0.6) keep the lattices of
// successive octaves from lining up into visible grid artefacts.
static const float kLacunarity = 2.02f;
static const float kOctaveCos = 0.8f;
static const float kOctaveSin = 0.6f;
// Billow radii vary in [0.6, 1] cells: at most 1 keeps the 3 x 3 cell search exact, at least 0.6 lets neighbouring
// billows overlap so the silhouette is a chain of scallops rather than separate discs.
static const float kPuffMinimumRadius = 0.6f;
// Density half-width of the softest edge (edgeSharpness 0): about the softness of Clouds2D's default edge.
static const float kSoftEdgeHalfWidth = 0.1f;
// Forward-difference step of the density gradient in sky-plane units: 1/60 of the smallest billow at billowScale 8,
// large against float32 rounding of uv (about 1e-7 * |uv|).
static const float kGradientStep = 2e-3f;
// Keeps divisions by gradient lengths finite on flat parts of the field.
static const float kMinimumGradient = 1e-6f;
// Below this length the sun is at the zenith and has no direction in the sky plane.
static const float kMinimumSunPlaneLength = 1e-4f;
// Rims fade in as the edge normal turns towards the sun, reaching full strength at cos = 0.3 (about 73 degrees off
// the sun), so they taper along the silhouette as a painter's rim does instead of ending abruptly.
static const float kRimFacingRamp = 0.3f;
// Silver lining: cos^8 of the angle to the sun (half strength about 24 degrees off the sun), over three rim widths.
static const float kSilverExponent = 8.f;
static const float kSilverWidthInRims = 3.f;

/** pcg3d (Jarzynski and Olano 2020, "Hash Functions for GPU Rendering"). */
uint3 pcg3d(uint3 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

/** The top 24 bits of a hash as a float in [0, 1) (exact in float32). */
float unitFloat(uint hash)
{
    return float(hash >> 8u) * (1.f / 16777216.f);
}

uint3 latticeHash(int2 cell, uint salt)
{
    return pcg3d(uint3(uint(cell.x), uint(cell.y), salt));
}

/** 2D value noise in [0, 1) with smoothstep interpolation between lattice values. */
float valueNoise(float2 p, uint salt)
{
    const float2 cellCorner = floor(p);
    const int2 cell = int2(cellCorner);
    const float2 f = p - cellCorner;
    const float2 w = f * f * (3.f - 2.f * f);
    const float v00 = unitFloat(latticeHash(cell, salt).x);
    const float v10 = unitFloat(latticeHash(cell + int2(1, 0), salt).x);
    const float v01 = unitFloat(latticeHash(cell + int2(0, 1), salt).x);
    const float v11 = unitFloat(latticeHash(cell + int2(1, 1), salt).x);
    return lerp(lerp(v00, v10, w.x), lerp(v01, v11, w.x), w.y);
}

/** Fractal sum of value noise, each octave rotated and scaled by kLacunarity, normalised to [0, 1). */
float fbm(float2 p, uint octaves, uint salt)
{
    float sum = 0.f;
    float amplitude = 0.5f;
    float total = 0.f;
    for (uint octave = 0; octave < octaves; octave++)
    {
        sum += amplitude * valueNoise(p, salt + octave);
        total += amplitude;
        p = kLacunarity * float2(kOctaveCos * p.x - kOctaveSin * p.y, kOctaveSin * p.x + kOctaveCos * p.y);
        amplitude *= 0.5f;
    }
    return sum / total;
}

/** Largest cone bump 1 - distance / radius over the jittered points of the 3 x 3 neighbouring cells, in [0, 1]. */
float puffs(float2 p, uint salt)
{
    const float2 cellCorner = floor(p);
    const int2 cell = int2(cellCorner);
    float best = 0.f;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            const uint3 hash = latticeHash(cell + int2(dx, dy), salt);
            const float2 puffCenter = cellCorner + float2(dx, dy) + float2(unitFloat(hash.x), unitFloat(hash.y));
            const float radius = kPuffMinimumRadius + (1.f - kPuffMinimumRadius) * unitFloat(hash.z);
            best = max(best, 1.f - length(p - puffCenter) / radius);
        }
    }
    return best;
}

/** Cloud density F at sky-plane uv: masses plus billows, in [0, 1). */
float density(float2 uv)
{
    const float mass = fbm(uv, gOctaves, gSalt + kMassSalt);
    const float billows = puffs(uv * gBillowScale, gSalt + kPuffSalt);
    return (mass + gBillowStrength * billows) / (1.f + gBillowStrength);
}

/** Unit view direction through the point (x, y) of the frame; pixel (i, j) has its centre at (i, j). */
float3 skyPixelDirection(float2 position)
{
    const float2 ndc = (position + 0.5f) / float2(gFrameDim) * 2.f - 1.f;
    return normalize(gCameraForward + ndc.x * gCameraRight - ndc.y * gCameraUp);
}

/** Sky-plane point of a view direction before wind (the horizon is pushed to a finite distance by the curvature). */
float2 skyPlanePoint(float3 direction)
{
    return direction.xz * (gScale / (max(direction.y, 0.f) + gCurvature));
}

/** The painted gradient and sun glow over the incoming colour. */
float3 shadeBackground(float3 source, float3 direction, float sunCosine)
{
    float3 background = source;
    // Branches rather than blends with weight 0, so zero settings leave the input bit for bit.
    if (gGradientAmount > 0.f)
    {
        const float t = pow(saturate(direction.y), gGradientExponent);
        background = lerp(background, lerp(gHorizonColour, gZenithColour, t), gGradientAmount);
    }
    if (gSunGlow > 0.f) background += gSunGlow * pow(sunCosine, gSunGlowExponent) * gSunGlowColour;
    return background;
}

/** Cloud colour (rgb) and opacity (a) seen along `direction`; a = 0 where there is no cloud. */
float4 shadeCloud(float2 pixel, float3 direction, float sunCosine)
{
    // The pixel footprint on the sky plane: how far uv moves to the next pixel right and down.
    const float2 plane = skyPlanePoint(direction);
    const float2 footprintX = skyPlanePoint(skyPixelDirection(pixel + float2(1.f, 0.f))) - plane;
    const float2 footprintY = skyPlanePoint(skyPixelDirection(pixel + float2(0.f, 1.f))) - plane;
    const float2 uv = plane - gWindOffset;

    const float field = density(uv);
    const float2 gradient = float2(density(uv + float2(kGradientStep, 0.f)) - field, density(uv + float2(0.f, kGradientStep)) - field)
        / kGradientStep;
    // Density change per screen pixel: the anti-aliasing width of a hard silhouette.
    const float perPixel = max(length(float2(dot(gradient, footprintX), dot(gradient, footprintY))), kMinimumGradient);
    const float threshold = 1.f - gCoverage;
    const float inside = field - threshold;
    const float halfWidth = gSoftHalfWidth + 0.5f * perPixel;
    const float alpha = saturate(inside / (2.f * halfWidth) + 0.5f) * smoothstep(0.f, gHorizonFade, direction.y);
    if (alpha <= 0.f) return float4(0.f);

    // Lit or shadow side: does density fall towards the sun (the sun-facing flank of a cloud or billow)?
    const float2 toneStep = gSunPlane * gToneOffset;
    const float shade = density(uv - toneStep) - density(uv + toneStep);
    const float litFraction = saturate((shade + gLitBias) / (2.f * gToneSoftness) + 0.5f);

    float rimMask = 0.f;
    float silver = 0.f;
    if (gRimWidth > 0.f)
    {
        // Distance to the silhouette in uv is inside / |grad F|, so a band rimWidth wide holds rimWidth * |grad F| of density.
        const float gradientLength = max(length(gradient), kMinimumGradient);
        const float facing = -dot(gradient, gSunPlane) / gradientLength;
        const float rimDensity = gRimWidth * gradientLength;
        const float rimBand = saturate((rimDensity - inside) / perPixel + 0.5f);
        rimMask = rimBand * saturate(facing / kRimFacingRamp);
        const float silverBand = saturate(1.f - inside / (kSilverWidthInRims * rimDensity));
        silver = gSilverLining * pow(sunCosine, kSilverExponent) * silverBand;
    }
    const float3 base = lerp(gShadowColour, gLitColour, litFraction);
    const float3 cloud = lerp(base, gRimColour, rimMask) + silver * gRimColour;
    return float4(cloud, alpha);
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gHasColor != 0 ? gColor[pixel] : float4(0.f, 0.f, 0.f, 1.f);
    const bool geometry = gHasPosition != 0 && gPosW[pixel].w != 0.f;
    if (geometry)
    {
        gDst[pixel] = source;
        return;
    }
    const float3 direction = skyPixelDirection(float2(pixel));
    const float sunCosine = max(dot(direction, gSun), 0.f);
    float3 result = shadeBackground(source.rgb, direction, sunCosine);
    if (gCoverage > 0.f && direction.y > 0.f)
    {
        const float4 cloud = shadeCloud(float2(pixel), direction, sunCosine);
        if (cloud.a > 0.f) result = result * (1.f - cloud.a) + cloud.rgb * cloud.a;
    }
    gDst[pixel] = float4(result, source.a);
}
