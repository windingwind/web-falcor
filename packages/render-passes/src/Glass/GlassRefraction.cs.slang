/**
 * GlassRefraction: see-through composite for transmissive surfaces (GlassRefraction.ts documents the inputs and
 * properties; GlassOptics.ts is the CPU reference of every formula here; GlassSceneRadiance.slangh traces and shades).
 *
 * Per pixel: the V-buffer hit is rebuilt into the scene's ShadingData (as DeferredLighting does). A pixel is glass when
 * its material is a StandardMaterial with specularTransmission > 0; every other pixel (and every pixel at strength 0)
 * copies `color` unchanged. For glass:
 *  1. refract the view ray at the shading normal with Snell's law (eta = outside IoR / material IoR when entering);
 *  2. displace it through a parallel-sided slab of `thickness` (Slab model) or not at all (Thin model);
 *  3. background, RayTraced: trace the slab segment and then the displaced ray past every glass surface and shade the
 *     first opaque hit (a cone of gRoughRays rays for rough glass). ScreenSpace: find where the displaced ray meets a
 *     plane through the background point parallel to the surface and sample the background at that point's pixel,
 *     blurred by a Gaussian whose width scales with material roughness;
 *  4. reflection: the `reflection` input, else the traced mirror ray (RayTraced), else the env map or black (EnvMap);
 *     mix reflection and transmission with the exact dielectric Fresnel reflectance, tint the transmission with the
 *     material's transmission colour and Beer-Lambert absorption along the path through the glass;
 *  5. blend the result over `color` by the transmission weight (specularTransmission * strength).
 *
 * Host defines:
 *  TRACE_SCENE               1 = a background or reflection ray is traced (GlassSceneRadiance.slangh is included)
 *  USE_ANALYTIC_LIGHTS, USE_ENV_LIGHT  lighting of traced hits (GlassSceneRadiance.slangh)
 *  is_valid_gBackgroundPosW  1 = background positions are bound (else the background lies gBackgroundDistance behind)
 *  is_valid_gReflection      1 = reflected radiance is bound (else the env map, or black)
 *  is_valid_gTransmission, is_valid_gRefractedPixel  optional outputs
 *  USE_ENV_MAP               1 = the scene has an env map (reflection fallback, EnvMap off-screen fallback)
 */
#include "Scene/SceneDefines.slangh"

import Scene.Shading;
import Utils.Math.MathHelpers;
#if TRACE_SCENE
#include "RenderPasses/Glass/GlassSceneRadiance.slangh"
#endif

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

cbuffer CB
{
    uint2 gFrameDim;
    uint gBackgroundSource;   ///< kBackground* above.
    uint gReflectionSource;   ///< kReflection* above.
    uint gRoughRays;          ///< Rays per rough glass pixel and traced direction (1 = one sharp ray).
    uint gThicknessModel;     ///< kThickness* above.
    float gThickness;         ///< Slab thickness and absorption path scale, in scene units.
    float gBackgroundDistance;///< Distance behind the surface assumed for the background without background positions.
    float gRoughnessBlur;     ///< Blur standard deviation in pixels at roughness 1.
    uint gOffscreen;          ///< kOffscreen* above.
    float gStrength;          ///< Multiplies the transmission weight; 0 = bypass.
    uint gEnvReflection;      ///< 1 = reflect the env map when no reflection input is bound.
    float gEnvLodScale;       ///< Env map lod = roughness * scale (as DeferredLighting).
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gColor;
Texture2D<float4> gBackground;
Texture2D<float4> gBackgroundPosW;  // optional
Texture2D<float4> gReflection;      // optional

RWTexture2D<float4> gOutput;
RWTexture2D<float> gTransmission;   // optional: transmission weight (0 = untouched pixel)
RWTexture2D<float2> gRefractedPixel;// optional: position in pixels of what the glass shows (pixel centres at + 0.5)

/** The material data of a glass pixel. */
struct GlassSurface
{
    float3 posW;
    float3 normal;          ///< Shading normal (normal-mapped), facing the viewer.
    float3 viewDir;         ///< Unit direction from the surface to the camera.
    float eta;              ///< n_incident / n_transmitted at this interface.
    float weight;           ///< specularTransmission * strength, in (0, 1].
    float roughness;
    bool thin;
    float3 transmissionColor;
    float3 absorption;      ///< Volume absorption coefficient per scene unit.
};

/** Rebuilds the hit's surface into `glass`; false when the pixel is not glass (miss, non-triangle, non-standard or opaque). */
bool loadGlassSurface(const HitInfo hit, inout GlassSurface glass)
{
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() != HitType::Triangle) return false;
    const TriangleHit triangleHit = hit.getTriangleHit();
    const uint materialID = gScene.getMaterialID(triangleHit.instanceID);
    const MaterialHeader header = gScene.materials.getMaterialHeader(materialID);
    if (header.getMaterialType() != MaterialType::Standard) return false;
    const BasicMaterialData data = gScene.materials.getBasicMaterialData(materialID);
    const float weight = float(data.specularTransmission) * gStrength;
    if (!(weight > 0.f)) return false;

    const VertexData v = gScene.getVertexData(triangleHit);
    const float3 viewDir = normalize(gScene.camera.getPosition() - v.posW);
    const ShadingData sd = gScene.materials.prepareShadingData(v, materialID, viewDir);
    let lod = ExplicitLodTextureSampler(0.f);
    let mi = gScene.materials.getMaterialInstance(sd, lod);
    const BSDFProperties properties = mi.getProperties(sd);

    // Glass is double-sided: from behind, the interface is seen from inside the medium.
    const float ior = float(header.getIoR());
    glass.eta = sd.frontFacing ? sd.IoR / ior : ior / sd.IoR;
    glass.posW = sd.posW;
    glass.viewDir = viewDir;
    glass.normal = dot(properties.guideNormal, viewDir) >= 0.f ? properties.guideNormal : -properties.guideNormal;
    glass.weight = min(weight, 1.f);
    glass.roughness = properties.roughness;
    glass.thin = gThicknessModel == kThicknessThin || (gThicknessModel == kThicknessFromMaterial && header.isThinSurface());
    SamplerState s = gScene.materials.getTextureSampler(header.getDefaultTextureSamplerID());
    glass.transmissionColor = gScene.materials.sampleTexture(data.texTransmission, s, sd.uv, float4(float3(data.transmission), 0.f), lod).rgb;
    glass.absorption = float3(data.volumeAbsorption);
    return true;
#else
    return false;
#endif
}

/**
 * Refraction at the interface (GlassOptics.refractDirection); false under total internal reflection. eta exactly 1
 * passes the ray through with cosTransmitted = cosIncident, the very same value, so the slab shift is exactly zero.
 */
bool refractDirection(const float3 incident, const float3 normal, const float cosIncident, const float eta, out float3 transmitted,
                      out float cosTransmitted)
{
    transmitted = incident;
    cosTransmitted = cosIncident;
    if (eta == 1.f) return true;
    const float sinTransmittedSquared = eta * eta * (1.f - cosIncident * cosIncident);
    if (sinTransmittedSquared > 1.f) return false;
    cosTransmitted = sqrt(1.f - sinTransmittedSquared);
    transmitted = eta * incident + (eta * cosIncident - cosTransmitted) * normal;
    return true;
}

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

/**
 * RayTraced background: the radiance the refracted ray brings back. Slab glass first traces the segment through the
 * slab along the refracted direction (an opaque surface inside the slab's thickness is seen there), then the ray that
 * leaves the back face parallel to the view ray; thin glass traces the view ray from the surface. `samplePosition`
 * becomes the projection of the central ray's opaque hit, or of its direction on a miss (the pixel centre behind the
 * camera); it is not clamped to the frame.
 */
float3 tracedBackground(const GlassSurface glass, const float3 incident, const float3 transmitted,
                        const float insideLength, const bool displaces, inout float2 samplePosition)
{
    float3 hitPosW = glass.posW;
    bool hit = false;
    float3 radiance = float3(0.f);
    // A parallel-sided slab sends the ray on along the view direction (GlassOptics.slabLateralShift).
    const float3 exitDirection = incident;
#if TRACE_SCENE
    float3 exitPoint = glass.posW;
    if (displaces)
    {
        TriangleHit insideHit;
        float insideT;
        if (traceOpaqueRay(Ray(glass.posW, transmitted, 0.f, insideLength), insideHit, insideT))
        {
            hit = true;
            hitPosW = glass.posW + transmitted * insideT;
            radiance = shadeOpaqueHit(insideHit, transmitted, gEnvLodScale);
        }
        exitPoint = glass.posW + transmitted * insideLength;
    }
    // The sky seen through glass is the env map, as in the frame around the glass.
    if (!hit) radiance = tracedRadiance(exitPoint, exitDirection, glass, true, hitPosW, hit);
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
 * Mean scene radiance of the rough-glass cone around `direction` (one ray for smooth glass or gRoughRays 1); rays that
 * miss bring the env map, or black without envOnMiss. The central ray's first opaque hit is returned in hitPosW (hit
 * false on a miss).
 */
float3 tracedRadiance(const float3 origin, const float3 direction, const GlassSurface glass, const bool envOnMiss, out float3 hitPosW,
                      out bool hit)
{
#if TRACE_SCENE
    const float alpha = glass.roughness * glass.roughness;
    const uint rayCount = alpha > 0.f ? gRoughRays : 1;
    const float envLod = glass.roughness * gEnvLodScale;
    const float3 central = coneRayDirection(direction, alpha, 0, rayCount);
    float3 sum = glassSceneRadiance(origin, central, envLod, gEnvLodScale, envOnMiss, hitPosW, hit);
    for (uint ray = 1; ray < rayCount; ray++)
    {
        float3 position;
        bool rayHit;
        const float3 rayDirection = coneRayDirection(direction, alpha, ray, rayCount);
        sum += glassSceneRadiance(origin, rayDirection, envLod, gEnvLodScale, envOnMiss, position, rayHit);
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
        return tracedRadiance(glass.posW, mirror, glass, gEnvReflection != 0, hitPosW, hit);
    }
#if USE_ENV_MAP
    if (gEnvReflection != 0)
    {
        return gScene.envMap.eval(mirror, glass.roughness * gEnvLodScale);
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
    if (!onScreen && gOffscreen == kOffscreenEnvMap) return gScene.envMap.eval(incident, glass.roughness * gEnvLodScale);
#endif
    samplePosition = clamp(samplePosition, float2(0.5f), float2(gFrameDim) - 0.5f);
    return sampleBackgroundBlurred(samplePosition, glass.roughness * gRoughnessBlur);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;

    const float4 color = gColor[pixel];
    GlassSurface glass = {};
    if (!loadGlassSurface(HitInfo(gVBuffer[pixel]), glass))
    {
        gOutput[pixel] = color;
        if (is_valid(gTransmission)) gTransmission[pixel] = 0.f;
        if (is_valid(gRefractedPixel)) gRefractedPixel[pixel] = float2(pixel) + 0.5f;
        return;
    }

    const float3 incident = -glass.viewDir;
    const float cosIncident = max(dot(glass.normal, glass.viewDir), kMinCosine);
    float3 transmitted;
    float cosTransmitted;
    const bool refracts = refractDirection(incident, glass.normal, cosIncident, glass.eta, transmitted, cosTransmitted);

    float3 transmission = float3(0.f);
    float2 samplePosition = float2(pixel) + 0.5f;
    if (refracts)
    {
        cosTransmitted = max(cosTransmitted, kMinCosine);
        // Slab: the ray leaves the back face along its original direction, displaced (GlassOptics.slabLateralShift).
        // An index-matched slab displaces nothing; it is excluded explicitly because the compiler may contract the
        // difference below into an FMA, which leaves a one-ulp residual instead of an exact zero.
        const bool displaces = !glass.thin && glass.eta != 1.f;
        const float insideLength = gThickness / cosTransmitted;
        float3 background;
        if (gBackgroundSource == kBackgroundRayTraced)
        {
            background = tracedBackground(glass, incident, transmitted, insideLength, displaces, samplePosition);
        }
        else
        {
            const float3 shift = displaces ? gThickness * (transmitted / cosTransmitted - incident / cosIncident) : float3(0.f);
            background = screenSpaceBackground(pixel, glass, incident, shift, samplePosition);
        }
        const float3 absorption = exp(-glass.absorption * (gThickness / cosTransmitted));
        transmission = glass.transmissionColor * absorption * background;
    }

    const float fresnel = fresnelDielectric(cosIncident, glass.eta);
    const float3 glassRadiance = fresnel * reflectedRadiance(pixel, glass) + (1.f - fresnel) * transmission;
    gOutput[pixel] = float4(color.rgb * (1.f - glass.weight) + glassRadiance * glass.weight, color.a);
    if (is_valid(gTransmission)) gTransmission[pixel] = glass.weight;
    if (is_valid(gRefractedPixel)) gRefractedPixel[pixel] = samplePosition;
}
