/**
 * PlaceableVolume, march kernel: per pixel, ray-march the placed field (VolumeField layout: r = density,
 * g = temperature) between the camera and the scene surface and composite over the input colour:
 *     dst.rgb = color.rgb * T + L,   dst.a = color.a,
 * with T the transmittance through the volume and L the radiance it adds. Along the segment inside the unit cube
 * (clipped to [0, surface distance]) gSteps midpoint samples each contribute
 *     sigma_t = density * gSigmaScale (extinction per metre), sigma_s = sigma_t * gAlbedo,
 *     S = sigma_s * (HG(cos) * lightRadiance * shadowTransmittance + gAmbient) + E(temperature),
 * integrated over the step with Beer-Lambert transmittance as L += T * S * (1 - exp(-sigma_t dt)) / sigma_t (the
 * energy-conserving per-step form; S * dt where sigma_t is 0) and T *= exp(-sigma_t dt). E is the fire ramp kFireRamp
 * (mirrors VolumeField.ts) times gEmissionStrength, only when gEmissive. The light is either directional
 * (gLightVector = direction of travel, gLightRadiance = irradiance) or a point (gLightVector = position,
 * gLightRadiance / distance^2); shadowTransmittance marches gShadowSteps samples towards the light inside the cube
 * (1 with gShadowSteps = 0). The scene does not shadow the volume and the volume does not shadow the scene.
 * Where nothing is added (T = 1, L = 0) the input colour is written unchanged, bit for bit.
 * Original implementation (clean-room); single scattering and HG phase follow the standard textbook formulation
 * (Pharr, Jakob and Humphreys, Physically Based Rendering, 4th ed., ch. 11).
 */

#ifndef VIS_MODE
#define VIS_MODE 0
#endif

#if VIS_MODE != 0
#include "Scene/SceneDefines.slangh"
import Scene.Shading;
#include "RenderPasses/RasterLighting/Visibility.slangh"
#endif

#if PHYSICS_GRID
import Rendering.Lights.LightHelpers;
import Scene.Lights.LightData;
#include "RenderPasses/Physics/SmokeFireGrid.slangh"
#endif

cbuffer CB
{
    uint2 gFrameDim;
    uint gSteps;
    uint gShadowSteps;
    float3 gCameraPos;
    uint gBypass;
    float4 gInvViewProj[4];
    float4 gWorldToField[3];
    uint3 gFieldDim;
    uint gEmissive;
    float3 gAlbedo;
    float gSigmaScale;
    float3 gLightRadiance;
    float gAnisotropy;
    float3 gLightVector;
    uint gLightType;
    float3 gAmbient;
    float gEmissionStrength;
    uint gMultiScatterOctaves;
    uint gJitter;
    uint gSeed;
    uint gShadowMapLightIndex; ///< Scene light index owning the bound CSM (0xffffffff = none).
#if PHYSICS_GRID
    uint gPhysicsCellCount;
    uint gVolumeLightCount;
    uint gUseFine;
    uint gUseThermal;
    float4 gBlackbody[17]; // Planck spectrum projected to RGB, 700–2300 K.
#endif
};

Texture2D<float4> gColor;
Texture2D<float4> gPosition;
#if PHYSICS_GRID
StructuredBuffer<SmokeCell> gPhysicsCells;
StructuredBuffer<SmokeDomain> gPhysicsDomain;
StructuredBuffer<LightData> gVolumeLights;
StructuredBuffer<float4> gFineMedium;
#else
Texture3D<float4> gField;
#endif
RWTexture2D<float4> gOutput;

// Mirrors VolumeLightType in PlaceableVolume.ts.
static const uint kLightPoint = 1u;
#if PHYSICS_GRID
static const uint kLightScene = 2u;
#endif

static const float kInvFourPi = 0.07957747154594767f;
// A ray direction component this small is treated as parallel to the slab (its inverse is +-kHuge).
static const float kParallelEpsilon = 1e-12f;
static const float kHuge = 1e30f;
// Below this extinction (per metre) a step is integrated as optically thin (S * dt), avoiding 0 / 0.
static const float kThinExtinction = 1e-6f;
// Keeps the point light's inverse-square falloff finite at the light's position.
static const float kMinimumLightDistanceSquared = 1e-6f;

// Fire ramp keys: normalised temperature (x) and radiance per metre (yzw); mirrors kFireRamp in VolumeField.ts.
static const uint kFireRampKeys = 5u;
static const float4 kFireRamp[kFireRampKeys] = {
    float4(0.f, 0.f, 0.f, 0.f),
    float4(0.25f, 0.08f, 0.005f, 0.f),
    float4(0.5f, 0.6f, 0.12f, 0.01f),
    float4(0.75f, 1.6f, 0.75f, 0.15f),
    float4(1.f, 3.f, 2.4f, 1.4f),
};

/** World point or direction (w = 0) into the field's unit cube. */
float3 toField(float3 v, float w)
{
#if PHYSICS_GRID
    const SmokeDomain domain = gPhysicsDomain[0];
    const float3 extents = float3(domain.dims.xyz) * domain.lowAndSpacing.w;
    return (v - domain.lowAndSpacing.xyz * w) / extents;
#else
    const float4 h = float4(v, w);
    return float3(dot(gWorldToField[0], h), dot(gWorldToField[1], h), dot(gWorldToField[2], h));
#endif
}

/** Entry and exit ray parameters of the unit cube for a field-space ray (empty when x >= y). */
float2 intersectUnitCube(float3 origin, float3 direction)
{
    float3 inverseDirection;
    [unroll]
    for (uint axis = 0u; axis < 3u; axis++)
    {
        const float d = direction[axis];
        inverseDirection[axis] = abs(d) > kParallelEpsilon ? 1.f / d : (d < 0.f ? -kHuge : kHuge);
    }
    const float3 t0 = -origin * inverseDirection;
    const float3 t1 = (1.f - origin) * inverseDirection;
    const float3 tMin = min(t0, t1);
    const float3 tMax = max(t0, t1);
    return float2(max(max(tMin.x, tMin.y), tMin.z), min(min(tMax.x, tMax.y), tMax.z));
}

#if PHYSICS_GRID
typedef float3 VolumeSample; // Density, temperature (K above ambient), heat release.
#else
typedef float2 VolumeSample; // Density and normalised temperature.
#endif

/** Trilinear field sample between voxel centres, clamped at the faces (eight loads, no sampler state). */
VolumeSample sampleField(float3 local)
{
#if PHYSICS_GRID
    const int3 dims = int3(gPhysicsDomain[0].dims.xyz) * (gUseFine != 0u ? 2 : 1);
#else
    const int3 dims = int3(gFieldDim);
#endif
    const int3 last = dims - 1;
    const float3 position = local * float3(dims) - 0.5f;
    const float3 lattice = floor(position);
    const float3 fraction = position - lattice;
    const int3 base = int3(lattice);
    VolumeSample corners[8];
    for (uint corner = 0u; corner < 8u; corner++)
    {
        const int3 offset = int3(int(corner & 1u), int((corner >> 1u) & 1u), int((corner >> 2u) & 1u));
        const int3 coordinate = clamp(base + offset, int3(0), last);
#if PHYSICS_GRID
        const uint index = smokeIndex(coordinate, dims);
        if (gUseFine != 0u) corners[corner] = gFineMedium[index].xyw;
        else corners[corner] = gPhysicsCells[index].medium.xyw;
#else
        corners[corner] = gField.Load(int4(coordinate, 0)).xy;
#endif
    }
    const VolumeSample x00 = lerp(corners[0], corners[1], fraction.x);
    const VolumeSample x10 = lerp(corners[2], corners[3], fraction.x);
    const VolumeSample x01 = lerp(corners[4], corners[5], fraction.x);
    const VolumeSample x11 = lerp(corners[6], corners[7], fraction.x);
    return lerp(lerp(x00, x10, fraction.y), lerp(x01, x11, fraction.y), fraction.z);
}

float3 fireEmission(float temperature)
{
    const float t = saturate(temperature);
    for (uint key = 1u; key < kFireRampKeys; key++)
    {
        if (t <= kFireRamp[key].x || key == kFireRampKeys - 1u)
        {
            const float4 lower = kFireRamp[key - 1u];
            const float4 upper = kFireRamp[key];
            return lerp(lower.yzw, upper.yzw, (t - lower.x) / (upper.x - lower.x));
        }
    }
    return kFireRamp[kFireRampKeys - 1u].yzw;
}

#if PHYSICS_GRID
float3 thermalEmission(float temperatureRise)
{
    const float kelvin = 293.15f + temperatureRise;
    if (kelvin < 700.f) return 0.f;
    const float entry = clamp((kelvin - 700.f) * 0.01f, 0.f, 16.f);
    const uint below = min(uint(entry), 15u);
    return lerp(gBlackbody[below].xyz, gBlackbody[below + 1u].xyz, entry - float(below));
}
#endif

/** Henyey-Greenstein phase function; cosTheta between the light's travel direction and the scattered direction. */
float henyeyGreenstein(float cosTheta, float g)
{
    const float denominator = 1.f + g * g - 2.f * g * cosTheta;
    return kInvFourPi * (1.f - g * g) / (denominator * sqrt(denominator));
}

/** Deterministic spatial interleaved gradient noise (Jimenez 2014) in [0, 1) for anti-banding march jitter. */
float interleavedGradientNoise(uint2 pixel, uint seed)
{
    const float2 p = float2(pixel) + float2(float(seed & 1023u) * 5.588238f, float((seed >> 10u) & 1023u) * 3.171573f);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

/** Self-shadowing optical depth from a point inside the volume towards the light, up to the cube's face or the point light. */
float shadowOpticalDepth(float3 position, float3 towardsLight, float lightDistance)
{
    if (gShadowSteps == 0u) return 0.f;
    const float3 origin = toField(position, 1.f);
    const float3 direction = toField(towardsLight, 0.f);
    const float segmentLength = min(intersectUnitCube(origin, direction).y, lightDistance);
    if (!(segmentLength > 0.f)) return 0.f;
    const float dt = segmentLength / float(gShadowSteps);
    float opticalDepth = 0.f;
    for (uint step = 0u; step < gShadowSteps; step++)
    {
        opticalDepth += sampleField(origin + (float(step) + 0.5f) * dt * direction).x;
#if PHYSICS_GRID
        if (gUseFine != 0u && opticalDepth * gSigmaScale * dt > 18.f) return 18.f;
#endif
    }
    return opticalDepth * gSigmaScale * dt;
}

/** Wrenninge (2013) / Hillaire (2015) multi-scattering octave sum over HG phase and self-shadowing optical depth:
    sum_{n=0}^{N-1} (a * albedoScale)^n * HG(cosTheta, g * c^n) * exp(-b^n * opticalDepth), a = b = c = 0.5.
    Reduces identically to henyeyGreenstein(cosTheta, g) * exp(-opticalDepth) when octaves == 1.
*/
float multiScatterFactor(float cosTheta, float g, float albedoScale, float opticalDepth, uint octaves)
{
    const uint nOct = clamp(octaves, 1u, 4u);
    float sum = henyeyGreenstein(cosTheta, g) * exp(-opticalDepth);
    float atten = 1.f;
    float ext = 1.f;
    float ecc = g;
    const float a = 0.5f * saturate(albedoScale);
    for (uint n = 1u; n < nOct; n++)
    {
        atten *= a;
        ext *= 0.5f;
        ecc *= 0.5f;
        sum += atten * henyeyGreenstein(cosTheta, ecc) * exp(-ext * opticalDepth);
    }
    return sum;
}

float sceneVisibility(float3 position, float3 towardsLight, float lightDistance, bool matchesShadowMap)
{
#if VIS_MODE == 1
#ifdef USE_CSM_BUFFER
    const int csmOwner = asint(gVisCascadeData[0].x);
    const uint csmCount = asuint(gVisCascadeData[0].y);
    if (csmCount == 0u || csmOwner < 0 || uint(csmOwner) != gShadowMapLightIndex) return 1.f;
    return matchesShadowMap ? visibility(position, float3(0.f), towardsLight, lightDistance) : 1.f;
#else
    return matchesShadowMap ? visibility(position, float3(0.f), towardsLight, lightDistance) : 1.f;
#endif
#elif VIS_MODE == 2
    return visibility(position, float3(0.f), towardsLight, lightDistance);
#else
    return 1.f;
#endif
}

#if PHYSICS_GRID
float3 scatterSceneLight(float3 position, float3 direction, LightData desc, uint lightIndex)
{
    const float albedoScale = max(gAlbedo.x, max(gAlbedo.y, gAlbedo.z));
#if VIS_MODE == 1 && defined(USE_CSM_BUFFER)
    const int csmOwner = asint(gVisCascadeData[0].x);
    const uint csmCount = asuint(gVisCascadeData[0].y);
    const bool ownsShadowMap = csmCount > 0u && csmOwner >= 0 && lightIndex == uint(csmOwner);
#else
    const bool ownsShadowMap = lightIndex == gShadowMapLightIndex;
#endif
    AnalyticLightSample light;
    if (evalLightApproximate(position, desc, light) ||
        (desc.type == LightType::Distant && sampleDirectionalLight(position, desc, light)))
    {
        const float tau = desc.shadowDisabled != 0u ? 0.f : shadowOpticalDepth(position, light.dir, light.distance);
        const float vis = desc.shadowDisabled != 0u ? 1.f : sceneVisibility(position, light.dir, light.distance, ownsShadowMap);
        return light.Li * vis * multiScatterFactor(dot(light.dir, direction), gAnisotropy, albedoScale, tau, gMultiScatterOctaves);
    }

    // Four fixed samples keep area lights independent of presentation order and frame history.
    float3 result = 0.f;
    for (uint i = 0u; i < 4u; ++i)
    {
        const float2 uv = (float2(i & 1u, i >> 1u) + 0.5f) * 0.5f;
        bool valid = false;
        switch (desc.type)
        {
        case LightType::Rect:
            valid = sampleRectAreaLight(position, desc, uv, light);
            break;
        case LightType::Disc:
            valid = sampleDiscAreaLight(position, desc, uv, light);
            break;
        case LightType::Sphere:
            valid = sampleSphereAreaLight(position, desc, uv, light);
            break;
        }
        if (valid)
        {
            const float tau = desc.shadowDisabled != 0u ? 0.f : shadowOpticalDepth(position, light.dir, light.distance);
            const float vis = desc.shadowDisabled != 0u ? 1.f : sceneVisibility(position, light.dir, light.distance, ownsShadowMap);
            result += light.Li * vis * multiScatterFactor(dot(light.dir, direction), gAnisotropy, albedoScale, tau, gMultiScatterOctaves);
        }
    }
    return 0.25f * result;
}
#endif

/** Camera ray direction through the centre of `pixel` (unprojected from the near plane). */
float3 pixelRay(uint2 pixel)
{
    const float2 ndc = float2((float(pixel.x) + 0.5f) / float(gFrameDim.x) * 2.f - 1.f, 1.f - (float(pixel.y) + 0.5f) / float(gFrameDim.y) * 2.f);
    const float4 clip = float4(ndc, 0.f, 1.f);
    const float4 world = float4(dot(gInvViewProj[0], clip), dot(gInvViewProj[1], clip), dot(gInvViewProj[2], clip), dot(gInvViewProj[3], clip));
    return normalize(world.xyz / world.w - gCameraPos);
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 color = gColor[pixel];
    if (gBypass != 0u)
    {
        gOutput[pixel] = color;
        return;
    }

#if PHYSICS_GRID
    const SmokeDomain domain = gPhysicsDomain[0];
    const uint3 dims = domain.dims.xyz;
    if (any(dims < 4u) || any(dims > 64u) ||
        dims.x * dims.y * dims.z != gPhysicsCellCount || !(domain.lowAndSpacing.w > 0.f))
    {
        gOutput[pixel] = color;
        return;
    }
#endif
    // The ray ends at the scene surface (posW.w != 0) or runs to infinity on background pixels.
    const float4 surface = gPosition[pixel];
    const bool hasSurface = surface.w != 0.f;
    const float3 toSurface = surface.xyz - gCameraPos;
    const float3 direction = hasSurface ? normalize(toSurface) : pixelRay(pixel);
    const float surfaceDistance = hasSurface ? length(toSurface) : kHuge;

    const float3 fieldOrigin = toField(gCameraPos, 1.f);
    const float3 fieldDirection = toField(direction, 0.f);
    const float2 span = intersectUnitCube(fieldOrigin, fieldDirection);
    const float tNear = max(span.x, 0.f);
    const float tFar = min(span.y, surfaceDistance);
    if (!(tNear < tFar))
    {
        gOutput[pixel] = color;
        return;
    }

    const float dt = (tFar - tNear) / float(gSteps);
    const float stepOffset = gJitter != 0u ? interleavedGradientNoise(pixel, gSeed) : 0.5f;
    const float albedoScale = max(gAlbedo.x, max(gAlbedo.y, gAlbedo.z));
    float transmittance = 1.f;
    float3 radiance = float3(0.f);
    for (uint step = 0u; step < gSteps; step++)
    {
        const float t = tNear + (float(step) + stepOffset) * dt;
        const VolumeSample voxel = sampleField(fieldOrigin + t * fieldDirection);
        const float extinction = voxel.x * gSigmaScale;
#if PHYSICS_GRID
        float3 source = 0.f;
        if (gEmissive != 0u && voxel.z > 0.f)
        {
            const float temperature = saturate(0.45f + voxel.y / 650.f);
            // The coarse gas temperature is diluted by entrained air. The burning fraction
            // approximates the hotter unresolved flame sheet without writing heat into the simulation.
            const float hotFraction = smoothstep(700.f, 875.f, 293.15f + voxel.y);
            const float flameHeat = 1120.f * hotFraction * smoothstep(0.025f, 0.35f, voxel.z);
            const float3 emission = gUseThermal != 0u
                ? thermalEmission(max(voxel.y, flameHeat))
                : fireEmission(temperature);
            source = emission * voxel.z * gEmissionStrength;
        }
#else
        float3 source = gEmissive != 0u ? fireEmission(voxel.y) * gEmissionStrength : float3(0.f);
#endif
        if (extinction > 0.f)
        {
            const float3 position = gCameraPos + t * direction;
#if PHYSICS_GRID
            if (gLightType == kLightScene)
            {
                float3 inScattered = gAmbient;
                for (uint id = 0; id < gVolumeLightCount; ++id)
                    inScattered += scatterSceneLight(position, direction, gVolumeLights[id], id);
                source += extinction * gAlbedo * inScattered;
            }
            else
#endif
            {
                float3 towardsLight;
                float lightDistance;
                float3 incident;
                if (gLightType == kLightPoint)
                {
                    const float3 toLight = gLightVector - position;
                    const float distanceSquared = max(dot(toLight, toLight), kMinimumLightDistanceSquared);
                    lightDistance = sqrt(distanceSquared);
                    towardsLight = toLight / lightDistance;
                    incident = gLightRadiance / distanceSquared;
                }
                else
                {
                    towardsLight = -normalize(gLightVector);
                    lightDistance = kHuge;
                    incident = gLightRadiance;
                }
                // cos between the light's travel direction (-towardsLight) and the scattered one (-direction).
                const float tau = shadowOpticalDepth(position, towardsLight, lightDistance);
                const float vis = sceneVisibility(position, towardsLight, lightDistance, gShadowMapLightIndex != 0xffffffffu);
                const float scatter = multiScatterFactor(dot(towardsLight, direction), gAnisotropy, albedoScale, tau, gMultiScatterOctaves);
                const float3 inScattered = scatter * vis * incident + gAmbient;
                source += extinction * gAlbedo * inScattered;
            }
        }
        const float stepTransmittance = exp(-extinction * dt);
        const float3 weight = extinction > kThinExtinction ? float3((1.f - stepTransmittance) / extinction) : float3(dt);
        radiance += transmittance * source * weight;
        transmittance *= stepTransmittance;
#if PHYSICS_GRID
        if (gUseFine != 0u && transmittance < 0.0005f) break;
#endif
    }

    if (transmittance == 1.f && all(radiance == 0.f))
    {
        gOutput[pixel] = color;
        return;
    }
    gOutput[pixel] = float4(color.rgb * transmittance + radiance, color.a);
}
