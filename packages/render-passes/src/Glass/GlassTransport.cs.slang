#if GLASS_EMPTY
#include "RenderPasses/Glass/GlassWaveRecords.slangh"
cbuffer CB { uint gRoughRays; };
RWStructuredBuffer<uint4> gReceiverHits;
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    gReceiverHits[hitPixelAddress(id.y * kTileWidth + id.x, gRoughRays)] = uint4(0u);
}
#else
#include "Scene/SceneDefines.slangh"

import Scene.Shading;
#include "RenderPasses/RasterLighting/SkyEnvironment.slangh"
import Utils.Math.MathHelpers;
import WebFalcor.SeededNoise;


#define is_valid(name) (is_valid_##name != 0)

// Mirror GlassBackgroundSource, GlassReflectionSource, GlassThicknessModel and OffscreenFallback in GlassRefraction.ts.
static const uint kBackgroundRayTraced = 0;
static const uint kBackgroundScreenSpace = 1;
static const uint kReflectionRayTraced = 0;
static const uint kReflectionEnvMap = 1;
static const uint kThicknessFromMaterial = 0;
static const uint kThicknessThin = 1;
static const uint kThicknessSlab = 2;
static const uint kOffscreenClamp = 0;
static const uint kOffscreenEnvMap = 1;

// Roughness blur kernel, mirrors kBlurTapRadius / kBlurTapSpacing in GlassOptics.ts (5 x 5 taps over +-1.5 sigma).
static const int kBlurTapRadius = 2;
static const float kBlurTapSpacing = 0.75f;
// Smallest cosine used for the view angle: keeps the slab path length finite at exactly grazing incidence.
static const float kMinCosine = 1e-4f;
// Interfaces a ray may meet inside a glass body: one exit for spheres and lenses, a few total internal reflections in
// blocks. A ray still inside after that many is treated as trapped (it transmits nothing), as light that would leave
// only after many reflections carries little.
static const uint kMaxBodySegments = 4;
// Outcome of tracing through a glass body (traceGlassBody).
static const uint kBodyExit = 0;      ///< The ray left the body through a back face.
static const uint kBodyOpaque = 1;    ///< The ray met an opaque surface inside the body.
static const uint kBodyOpen = 2;      ///< No back face: an open sheet; the slab model takes over.
static const uint kBodyTrapped = 3;   ///< Still inside after kMaxBodySegments interfaces.
// H09 seed of the per-pixel turn of the rough-glass cone (a fixed constant: the pattern does not change over time).
static const uint kConeRotationSeed = 0x91a55u;

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;
#endif

cbuffer CB
{
    uint2 gTileOrigin;
    uint2 gFrameDim;
    uint gBackgroundSource;   ///< kBackground* above.
    uint gReflectionSource;   ///< kReflection* above.
    uint gRoughRays;          ///< Rays per rough glass pixel and traced direction (1 = one sharp ray).
    uint gThicknessModel;     ///< kThickness* above.
    float gThickness;         ///< Slab thickness and absorption path scale, in scene units.
    float gBackgroundDistance;///< Distance behind the surface assumed for the background without background positions.
    float gRoughnessBlur;     ///< Blur standard deviation in pixels at roughness 1.
    uint gOffscreen;          ///< kOffscreen* above.
    uint gBlendFrame;         ///< Frame clock of the stochastic BLEND pass-through (GLASS_BLEND_STOCHASTIC).
    float gStrength;          ///< Multiplies the transmission weight; 0 = bypass.
    uint gEnvReflection;      ///< 1 = reflect the env map when no reflection input is bound.
    float gEnvLodScale;       ///< Env map lod = roughness * scale (as DeferredLighting).
};

#include "RenderPasses/Glass/GlassWaveRecords.slangh"
RWStructuredBuffer<uint4> gReceiverHits;
// Private to this pixel invocation. Cone traversal visits its slots in order.
static uint gWavePixel;
static uint gWavePath;
static uint gWaveRay;
static uint2 gWaveCounts;

uint beginReceiver()
{
    gWaveCounts[gWavePath] = gWaveRay + 1u;
    return hitAddress(gWavePixel, gRoughRays, gWavePath * gRoughRays + gWaveRay);
}

#if TRACE_SCENE
#include "RenderPasses/Glass/GlassFilteredRays.slangh"

float3 recordHit(TriangleHit hit, float3 direction)
{
    const uint addr = beginReceiver();
    gReceiverHits[addr] = uint4(hit.instanceID.index, hit.primitiveIndex, asuint(hit.barycentrics));
    gReceiverHits[addr+1u] = uint4(asuint(direction), 1u);
    return float3(0.f);
}
/** Radiance arriving at `origin` from `direction` past every glass surface; see the file comment. */
float3 glassSceneRadiance(const float3 origin, const float3 direction, const float missRoughness, const bool envOnMiss,
                          const float envLodScale, out float3 hitPosW, out bool hit)
{
    TriangleHit triangleHit;
    float hitT;
    hit = traceOpaqueRay(Ray(origin, direction, 0.f, FLT_MAX), triangleHit, hitT);
    hitPosW = origin + direction * hitT;
    if (hit) return recordHit(triangleHit, direction);
    float3 miss = float3(0.f);
#if USE_ENV_MAP
    if (envOnMiss) miss = sampleSkyGlossy(direction, missRoughness, envLodScale);
#endif
    gReceiverHits[beginReceiver()+1u] = uint4(asuint(miss), 0u);
    return miss;
}

/**
 * One ray of the rough-glass cone: direction + alpha * (x t + y b), normalised, where (x, y) is point `ray` of a Vogel
 * spiral over the unit disc turned by `rotation` and (t, b) an orthonormal basis of the direction (branchless
 * construction of Duff et al., "Building an Orthonormal Basis, Revisited", JCGT 6(1), 2017). A single ray, or alpha 0,
 * is the direction itself.
 */
#include "RenderPasses/Glass/GlassConeDirections.slangh"

#endif

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gColor;
Texture2D<float4> gBackground;
Texture2D<float4> gBackgroundPosW;  // optional
Texture2D<float4> gReflection;      // optional

/** The material data of a glass pixel. */
struct GlassSurface
{
    float3 posW;
    float3 normal;          ///< Shading normal (normal-mapped), facing the viewer.
    float3 faceNormal;      ///< Geometric normal, facing the viewer.
    float3 viewDir;         ///< Unit direction from the surface to the camera.
    float eta;              ///< n_incident / n_transmitted at this interface.
    float weight;           ///< specularTransmission * strength, in (0, 1].
    float roughness;
    bool thin;
    bool body;              ///< Material model without the thin-surface flag: traced through its own back faces.
    float3 transmissionColor;
    float3 emission;
    float3 absorption;      ///< Volume absorption coefficient per scene unit.
    float dispersion;       ///< KHR_materials_dispersion (20 / Abbe number); 0 = off.
};

StructuredBuffer<uint4> gSurfaces;
bool readFrontInterface(uint pixel, inout GlassSurface glass, out float thickness)
{
    const uint addr = pixel*7u;
    const uint4 front = gSurfaces[addr];
    thickness = asfloat(gSurfaces[addr+4u].w);
    if ((front.w & 1u) == 0u) return false;
    glass.posW = asfloat(front.xyz);
    glass.thin = (front.w & 2u) != 0u;
    glass.body = (front.w & 4u) != 0u;
    glass.normal = asfloat(gSurfaces[addr+1u].xyz);
    glass.eta = asfloat(gSurfaces[addr+1u].w);
    glass.faceNormal = asfloat(gSurfaces[addr+2u].xyz);
    glass.weight = asfloat(gSurfaces[addr+2u].w);
    glass.viewDir = asfloat(gSurfaces[addr+3u].xyz);
    glass.roughness = asfloat(gSurfaces[addr+3u].w);
    glass.transmissionColor = asfloat(gSurfaces[addr+4u].xyz);
    glass.emission = asfloat(gSurfaces[addr+5u].xyz);
    glass.dispersion = asfloat(gSurfaces[addr+5u].w);
    glass.absorption = asfloat(gSurfaces[addr+6u].xyz);
    return true;
}
/**
 * Refraction at the interface (GlassOptics.refractDirection); false under total internal reflection. eta exactly 1
 * passes the ray through with cosTransmitted = cosIncident, the very same value, so the slab shift is exactly zero.
 */
#include "RenderPasses/Glass/GlassRefractionDirection.slangh"

/** Exact unpolarised Fresnel reflectance (GlassOptics.fresnelDielectric). */
float fresnelDielectric(const float cosIncident, const float eta)
{
    if (eta == 1.f) return 0.f;
    const float sinTransmittedSquared = eta * eta * (1.f - cosIncident * cosIncident);
    if (sinTransmittedSquared >= 1.f) return 1.f;
    const float cosTransmitted = sqrt(1.f - sinTransmittedSquared);
    const float senkrecht = (eta * cosIncident - cosTransmitted) / (eta * cosIncident + cosTransmitted);
    const float parallel = (eta * cosTransmitted - cosIncident) / (eta * cosTransmitted + cosIncident);
    return 0.5f * (senkrecht * senkrecht + parallel * parallel);
}

/** Continuous pixel position of a world point (pixel x covers [x, x + 1)); false behind the camera. */
bool projectToPixel(const float3 posW, out float2 pixel)
{
    const float4 clip = mul(gScene.camera.getViewProj(), float4(posW, 1.f));
    pixel = float2(0.f);
    if (!(clip.w > 0.f)) return false;
    const float2 ndc = clip.xy / clip.w;
    pixel = float2(0.5f + 0.5f * ndc.x, 0.5f - 0.5f * ndc.y) * float2(gFrameDim);
    return true;
}

/** Continuous pixel position of the point at infinity along a direction; false behind the camera. */
bool projectDirectionToPixel(const float3 direction, out float2 pixel)
{
    const float4 clip = mul(gScene.camera.getViewProj(), float4(direction, 0.f));
    pixel = float2(0.f);
    if (!(clip.w > 0.f)) return false;
    const float2 ndc = clip.xy / clip.w;
    pixel = float2(0.5f + 0.5f * ndc.x, 0.5f - 0.5f * ndc.y) * float2(gFrameDim);
    return true;
}

#if TRACE_SCENE
/** Turn of the rough-glass cone at a pixel: a stateless H09 hash, so neighbouring pixels sample different directions. */


/**
 * Follows the refracted ray through a glass body. Each segment finds the closest triangle of any material: an opaque
 * one ends the walk (kBodyOpaque, returned in opaqueHit); a transmissive one is the body's back face, where the ray
 * refracts out (kBodyExit; position and direction of the outgoing ray) or, under total internal reflection, reflects
 * and goes on. pathLength sums the segments inside (Beer-Lambert). The interfaces use the interpolated vertex normal
 * and the inverse of the entry's index ratio (the far side of the same body).
 */
#include "RenderPasses/Glass/GlassBodyTraversal.slangh"
#endif

/**
 * RayTraced background: the radiance the refracted ray brings back, and in pathLength the distance it travels inside
 * the glass (for Beer-Lambert). A glass body is traced through its back faces (traceGlassBody). Slab glass, and a
 * body without a back face, trace the segment through the slab along the refracted direction (an opaque surface
 * inside the slab's thickness is seen there), then the ray that leaves the back face parallel to the view ray; thin
 * glass traces the view ray from the surface. `samplePosition` becomes the projection of the opaque hit, or of the ray
 * direction on a miss (the pixel centre behind the camera); it is not clamped to the frame.
 */
float3 tracedBackground(const uint2 pixel, const GlassSurface glass, const float3 incident, const float3 transmitted,
                        const float slabLength, const bool displaces, const float entryFresnel, out float pathLength,
                        out float exitTransmittance, inout float2 samplePosition)
{
    float3 hitPosW = glass.posW;
    bool hit = false;
    float3 radiance = float3(0.f);
    pathLength = slabLength;
    exitTransmittance = 1.f;
    // A parallel-sided slab sends the ray on along the view direction (GlassOptics.slabLateralShift).
    float3 exitDirection = incident;
#if TRACE_SCENE
    float3 exitPoint = glass.posW;
    bool useSlab = displaces;
    if (glass.body)
    {
        TriangleHit opaqueHit;
        float bodyLength;
        const uint outcome = traceGlassBody(glass.posW, glass.faceNormal, glass.eta, transmitted, exitPoint, exitDirection, bodyLength, exitTransmittance, opaqueHit);
        useSlab = outcome == kBodyOpen;
        if (outcome == kBodyOpaque)
        {
            hit = true;
            hitPosW = exitPoint;
            radiance = recordHit(opaqueHit, exitDirection);
        }
        else if (outcome == kBodyTrapped)
        {
            pathLength = bodyLength;
            return float3(0.f);
        }
        if (!useSlab) pathLength = bodyLength;
        else
        {
            exitPoint = glass.posW;
            exitDirection = incident;
            exitTransmittance = 1.f - entryFresnel;
        }
    }
    if (useSlab)
    {
        TriangleHit insideHit;
        float insideT;
        if (traceOpaqueRay(Ray(glass.posW, transmitted, 0.f, slabLength), insideHit, insideT))
        {
            hit = true;
            hitPosW = glass.posW + transmitted * insideT;
            radiance = recordHit(insideHit, transmitted);
            exitTransmittance = 1.f;
        }
        else
        {
            exitTransmittance = 1.f - entryFresnel;
        }
        exitPoint = glass.posW + transmitted * slabLength;
    }
    // The sky seen through glass is the env map, as in the frame around the glass.
    if (!hit) radiance = tracedRadiance(pixel, exitPoint, exitDirection, glass, true, hitPosW, hit);
#endif
    float2 projected;
    const bool inFront = hit ? projectToPixel(hitPosW, projected) : projectDirectionToPixel(exitDirection, projected);
    if (inFront) samplePosition = projected;
    return radiance;
}

float3 loadBackground(int2 texel)
{
    return gBackground[clamp(texel, int2(0), int2(gFrameDim) - 1)].rgb;
}

/**
 * Bilinear background value at a continuous pixel position, clamped to the frame edge. Taps of zero weight are
 * skipped, so a position exactly on a pixel centre returns that pixel bit for bit.
 */
float3 sampleBackgroundBilinear(const float2 position)
{
    const float2 texelSpace = position - 0.5f;
    const float2 corner = floor(texelSpace);
    const float2 f = texelSpace - corner;
    const int2 texel = int2(corner);
    const float weights[4] = { (1.f - f.x) * (1.f - f.y), f.x * (1.f - f.y), (1.f - f.x) * f.y, f.x * f.y };
    const int2 offsets[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };
    float3 sum = float3(0.f);
    for (uint i = 0; i < 4; i++)
    {
        if (weights[i] > 0.f) sum += weights[i] * loadBackground(texel + offsets[i]);
    }
    return sum;
}

/** Background around a position, blurred by a Gaussian of standard deviation sigma pixels (GlassOptics.roughnessBlurTaps). */
float3 sampleBackgroundBlurred(const float2 position, const float sigma)
{
    if (!(sigma > 0.f)) return sampleBackgroundBilinear(position);
    float3 sum = float3(0.f);
    float total = 0.f;
    for (int y = -kBlurTapRadius; y <= kBlurTapRadius; y++)
    {
        for (int x = -kBlurTapRadius; x <= kBlurTapRadius; x++)
        {
            const float weight = exp(-0.5f * kBlurTapSpacing * kBlurTapSpacing * float(x * x + y * y));
            sum += weight * sampleBackgroundBilinear(position + float2(x, y) * (kBlurTapSpacing * sigma));
            total += weight;
        }
    }
    return sum / total;
}

/**
 * Mean scene radiance of the rough-glass cone around `direction` (one ray for smooth glass or gRoughRays 1), turned per
 * pixel; rays that miss bring the env map, or black without envOnMiss. The first cone ray's opaque hit is returned in
 * hitPosW (hit false on a miss).
 */
float3 tracedRadiance(const uint2 pixel, const float3 origin, const float3 direction, const GlassSurface glass, const bool envOnMiss,
                      out float3 hitPosW, out bool hit)
{
#if TRACE_SCENE
    const float alpha = glass.roughness * glass.roughness;
    const uint rayCount = alpha > 0.f ? gRoughRays : 1;
    const float rotation = rayCount > 1 ? coneRotation(pixel) : 0.f;
#ifdef ENV_PREFILTERED_INPUT
    const float envRoughness = rayCount > 1 ? 0.f : glass.roughness;
#else
    const float envRoughness = glass.roughness;
#endif
    const float3 first = coneRayDirection(direction, alpha, 0, rayCount, rotation);
    gWaveRay = 0u;
    float3 sum = glassSceneRadiance(origin, first, envRoughness, envOnMiss, gEnvLodScale, hitPosW, hit);
    for (uint ray = 1; ray < rayCount; ray++)
    {
        float3 position;
        bool rayHit;
        const float3 rayDirection = coneRayDirection(direction, alpha, ray, rayCount, rotation);
        gWaveRay = ray;
        sum += glassSceneRadiance(origin, rayDirection, envRoughness, envOnMiss, gEnvLodScale, position, rayHit);
    }
    return rayCount == 1 ? sum : sum / float(rayCount);
#else
    hitPosW = origin;
    hit = false;
    return float3(0.f);
#endif
}

/** Radiance arriving from the mirror direction: the reflection input, else the traced mirror ray, else the env map, else black. */
float3 reflectedRadiance(const uint2 pixel, const GlassSurface glass)
{
    if (is_valid(gReflection)) return gReflection[pixel].rgb;
    const float3 mirror = reflect(-glass.viewDir, glass.normal);
    if (gReflectionSource == kReflectionRayTraced)
    {
        float3 hitPosW;
        bool hit;
        // Without envReflection a reflected sky stays black, as in EnvMap mode.
        return tracedRadiance(pixel, glass.posW, mirror, glass, gEnvReflection != 0, hitPosW, hit);
    }
#if USE_ENV_MAP
    if (gEnvReflection != 0)
    {
        return sampleSkyGlossy(mirror, glass.roughness, gEnvLodScale);
    }
#endif
    return float3(0.f);
}

/**
 * Where the background is seen through the glass, in pixels. The background point B is the background position at
 * this pixel or, without one, gBackgroundDistance behind the surface along the view ray; a background miss (sky) is
 * infinitely far, where a parallel displacement does not move the image. The displaced ray meets the plane through B
 * parallel to the surface at B + shift.
 */
float2 refractedSamplePosition(const uint2 pixel, const GlassSurface glass, const float3 incident, const float3 shift, out bool onScreen)
{
    const float2 center = float2(pixel) + 0.5f;
    onScreen = true;
    if (all(shift == 0.f)) return center;
    float3 background = glass.posW + incident * gBackgroundDistance;
    if (is_valid(gBackgroundPosW))
    {
        const float4 position = gBackgroundPosW[pixel];
        if (position.w == 0.f) return center;
        background = position.xyz;
    }
    float2 original, displaced;
    if (!projectToPixel(background, original) || !projectToPixel(background + shift, displaced))
    {
        onScreen = false;
        return center;
    }
    const float2 position = center + (displaced - original);
    onScreen = all(position >= 0.f) && all(position <= float2(gFrameDim));
    return position;
}

/** ScreenSpace background: the background image at the displaced ray's pixel, or the env map off-screen (EnvMap). */
float3 screenSpaceBackground(const uint2 pixel, const GlassSurface glass, const float3 incident, const float3 shift,
                             out float2 samplePosition)
{
    bool onScreen;
    samplePosition = refractedSamplePosition(pixel, glass, incident, shift, onScreen);
#if USE_ENV_MAP
    if (!onScreen && gOffscreen == kOffscreenEnvMap) return sampleSkyGlossy(incident, glass.roughness, gEnvLodScale);
#endif
    samplePosition = clamp(samplePosition, float2(0.5f), float2(gFrameDim) - 0.5f);
    return sampleBackgroundBlurred(samplePosition, glass.roughness * gRoughnessBlur);
}


[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex)
{
    const uint2 pixel = gTileOrigin + dispatchThreadId.xy;
    gWavePixel = dispatchThreadId.y * kTileWidth + dispatchThreadId.x;
    gWaveRay = gWavePath = 0u;
    gWaveCounts = uint2(0u);
    const uint record = hitPixelAddress(gWavePixel, gRoughRays);
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif
    if (any(pixel >= gFrameDim)) return;

    GlassSurface glass = {};
    float thickness;
    if (!readFrontInterface(gWavePixel,glass,thickness))
    {
        gReceiverHits[record] = uint4(0u);
        return;
    }

    const float3 incident = -glass.viewDir;
    const float cosIncident = max(dot(glass.normal, glass.viewDir), kMinCosine);

#ifdef SCENE_HAS_DISPERSION
    if (glass.dispersion > 0.f && !glass.thin)
    {
        const float baseIor = glass.eta < 1.f ? 1.f / max(glass.eta, 1e-4f) : glass.eta;
        const float halfSpread = max(baseIor - 1.f, 0.f) * 0.025f * glass.dispersion;
        const float3 iorRgb = float3(max(baseIor - halfSpread, 1.f), max(baseIor, 1.f), max(baseIor, 1.f) + halfSpread);
        const float3 etas = glass.eta < 1.f ? (float3(1.f) / iorRgb) : iorRgb;
        float3 entryFresnel = float3(1.f);
        float3 transmittance = float3(0.f);
        float3 background = float3(0.f);
        float2 samplePosition = float2(pixel) + 0.5f;
        [unroll]
        for (int ch = 0; ch < 3; ++ch)
        {
            const float etaC = etas[ch];
            const float fresnelC = fresnelDielectric(cosIncident, etaC);
            entryFresnel[ch] = fresnelC;
            float3 transC;
            float cosTransC;
            if (!refractDirection(incident, glass.normal, cosIncident, etaC, transC, cosTransC))
            {
                entryFresnel[ch] = 1.f;
                continue;
            }
            cosTransC = max(cosTransC, kMinCosine);
            const bool dispC = etaC != 1.f;
            const float slabLenC = thickness / cosTransC;
            float pathLenC = slabLenC;
            float exitTransC = dispC ? (1.f - fresnelC) : 1.f;
            float2 posC = float2(pixel) + 0.5f;
            float3 bgC = float3(0.f);
            if (gBackgroundSource == kBackgroundRayTraced)
            {
#if TRACE_SCENE
                float3 exitPointC = glass.posW;
                float3 exitDirC = incident;
                bool hitC = false;
                float3 hitPosC = glass.posW;
                TriangleHit hitTriC;
                hitTriC.instanceID.index = 0u;
                hitTriC.primitiveIndex = 0u;
                hitTriC.barycentrics = float2(0.f);
                bool useSlabC = dispC;
                if (glass.body)
                {
                    TriangleHit opaqueHitC;
                    float bodyLenC;
                    const uint outcomeC = traceGlassBody(glass.posW, glass.faceNormal, etaC, transC, exitPointC, exitDirC, bodyLenC, exitTransC, opaqueHitC);
                    useSlabC = outcomeC == kBodyOpen;
                    if (outcomeC == kBodyOpaque)
                    {
                        hitC = true;
                        hitPosC = exitPointC;
                        hitTriC = opaqueHitC;
                    }
                    else if (outcomeC == kBodyTrapped)
                    {
                        continue;
                    }
                    if (!useSlabC) pathLenC = bodyLenC;
                    else
                    {
                        exitPointC = glass.posW;
                        exitDirC = incident;
                        exitTransC = 1.f - fresnelC;
                    }
                }
                if (useSlabC)
                {
                    TriangleHit insideHitC;
                    float insideTC;
                    if (traceOpaqueRay(Ray(glass.posW, transC, 0.f, slabLenC), insideHitC, insideTC))
                    {
                        hitC = true;
                        hitPosC = glass.posW + transC * insideTC;
                        hitTriC = insideHitC;
                        exitTransC = 1.f;
                    }
                    exitPointC = glass.posW + transC * slabLenC;
                }
                if (!hitC)
                {
                    TriangleHit outHitC;
                    float outTC;
                    if (traceOpaqueRay(Ray(exitPointC, exitDirC, 0.f, FLT_MAX), outHitC, outTC))
                    {
                        hitC = true;
                        hitPosC = exitPointC + exitDirC * outTC;
                        hitTriC = outHitC;
                    }
                }
                if (hitC)
                {
                    float2 projC;
                    if (projectToPixel(hitPosC, projC)) posC = projC;
                    const VertexData hv = gScene.getVertexData(hitTriC);
                    const uint hMatId = gScene.getMaterialID(hitTriC.instanceID);
                    const ShadingData hSd = gScene.materials.prepareShadingData(hv, hMatId, -exitDirC);
                    let hLod = ExplicitLodTextureSampler(0.f);
                    let hMi = gScene.materials.getMaterialInstance(hSd, hLod);
                    const BSDFProperties hProps = hMi.getProperties(hSd);
                    bgC = hProps.emission;
#if USE_ENV_MAP
                    bgC += hProps.diffuseReflectionAlbedo * sampleSkyGlossy(hProps.guideNormal, 1.f, gEnvLodScale);
#endif
                }
                else
                {
#if USE_ENV_MAP
                    bgC = sampleSkyGlossy(exitDirC, glass.roughness, gEnvLodScale);
#endif
                }
#endif
            }
            else
            {
                const float3 shiftC = dispC ? thickness * (transC / cosTransC - incident / cosIncident) : float3(0.f);
                bgC = screenSpaceBackground(pixel, glass, incident, shiftC, posC);
            }
            if (ch == 1) samplePosition = posC;
            background[ch] = bgC[ch];
            transmittance[ch] = glass.transmissionColor[ch] * exp(-glass.absorption[ch] * pathLenC) * exitTransC;
        }
        gWavePath = 1u;
        gWaveRay = 0u;
        const float3 reflected = reflectedRadiance(pixel, glass);
        gReceiverHits[record] = uint4(1u, gWaveCounts, 0u);
        gReceiverHits[record+1u] = asuint(float4(samplePosition, glass.weight, entryFresnel.r));
        gReceiverHits[record+2u] = asuint(float4(transmittance, glass.roughness * gRoughnessBlur));
        gReceiverHits[record+3u] = asuint(float4(glass.emission, entryFresnel.g));
        gReceiverHits[record+4u] = asuint(float4(background, entryFresnel.b));
        gReceiverHits[record+5u] = asuint(float4(reflected, 0.f));
        return;
    }
#endif

    float3 transmitted;
    float cosTransmitted;
    const bool refracts = refractDirection(incident, glass.normal, cosIncident, glass.eta, transmitted, cosTransmitted);

    const float fresnel = fresnelDielectric(cosIncident, glass.eta);

    // transmission = transmittance * background; the blur dispatch recombines the two for rough glass.
    float3 transmittance = float3(0.f);
    float3 background = float3(0.f);
    float2 samplePosition = float2(pixel) + 0.5f;
    if (refracts)
    {
        cosTransmitted = max(cosTransmitted, kMinCosine);
        // Slab: the ray leaves the back face along its original direction, displaced (GlassOptics.slabLateralShift).
        // An index-matched slab displaces nothing; it is excluded explicitly because the compiler may contract the
        // difference below into an FMA, which leaves a one-ulp residual instead of an exact zero.
        const bool displaces = !glass.thin && glass.eta != 1.f;
        const float slabLength = thickness / cosTransmitted;
        float pathLength = slabLength;
        float exitTransmittance = 1.f;
        if (gBackgroundSource == kBackgroundRayTraced)
        {
            background = tracedBackground(pixel, glass, incident, transmitted, slabLength, displaces, fresnel, pathLength, exitTransmittance, samplePosition);
        }
        else
        {
            const float3 shift = displaces ? thickness * (transmitted / cosTransmitted - incident / cosIncident) : float3(0.f);
            background = screenSpaceBackground(pixel, glass, incident, shift, samplePosition);
            exitTransmittance = displaces ? (1.f - fresnel) : 1.f;
        }
        transmittance = glass.transmissionColor * exp(-glass.absorption * pathLength) * exitTransmittance;
    }

    gWavePath = 1u;
    gWaveRay = 0u;
    const float3 reflected = reflectedRadiance(pixel, glass);
    gReceiverHits[record] = uint4(1u, gWaveCounts, 0u);
    gReceiverHits[record+1u] = asuint(float4(samplePosition, glass.weight, fresnel));
    gReceiverHits[record+2u] = asuint(float4(transmittance, glass.roughness * gRoughnessBlur));
    gReceiverHits[record+3u] = asuint(float4(glass.emission, fresnel));
    gReceiverHits[record+4u] = asuint(float4(background, fresnel));
    gReceiverHits[record+5u] = asuint(float4(reflected, 0.f));
}
#endif
