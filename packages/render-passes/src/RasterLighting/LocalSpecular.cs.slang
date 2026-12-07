/**
 * LocalSpecular (A385 / D143 Option 1): stochastic BVH local specular for blocked broad GGX rays as its own
 * parameterised render-graph node (following Lumen / HDRP RTR), composing with SkyVisibility, DeferredLighting,
 * and the separate optional SSR node.
 *
 * Three entry points:
 *  - trace     : traces `gRaysPerPixel` stratified GGX VNDF rays per pixel within `[gMinRoughness, gMaxRoughness]`
 *                against the scene BVH; shades blocked hits with direct lighting + emissive + optional secondary bounce
 *                (`BOUNCE_SHADING`, optionally falling back to `SkyVisibility.skyBounce` for enclosed multi-bounce cavities).
 *                Outputs `.rgb = GGX-weighted blocked local radiance`, `.a = blocked ray fraction`.
 *  - resolve   : optional edge-aware bilateral spatial filter over `[-gResolveRadius, gResolveRadius]^2` weighted by
 *                normal and linear-depth similarity; preserves open sky and out-of-range roughness bitwise.
 *  - composite : optional post-lighting composition with `DeferredLighting.color` and `SSR.reflection` (confidence-blended:
 *                `ssr.rgb + (1 - ssr.a) * localSpecContrib`, since `SSR.reflection.rgb` is premultiplied by confidence).
 */
#ifdef EMPTY_SCENE_COMPOSITE
cbuffer CB
{
    uint2 gFrameDim;
    uint2 _pad0;
};
#if COLOR_INPUT
Texture2D<float4> gColor;
#endif
#if SSR_INPUT
Texture2D<float4> gSSR;
#endif
#if WRITE_DST
RWTexture2D<float4> gDst;
#endif
#if WRITE_REFLECTION
RWTexture2D<float4> gReflectionOut;
#endif

[numthreads(16, 16, 1)]
void compositeEmpty(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
#if SSR_INPUT
    const float4 ssr = gSSR[pixel];
    const float3 blended = ssr.rgb;
    const float cov = saturate(ssr.a);
#else
    const float3 blended = float3(0.f);
    const float cov = 0.f;
#endif
#if WRITE_REFLECTION
    gReflectionOut[pixel] = float4(blended, cov);
#endif
#if WRITE_DST
#if COLOR_INPUT
    const float4 c = gColor[pixel];
    gDst[pixel] = float4(c.rgb + blended, c.a);
#else
    gDst[pixel] = float4(blended, cov);
#endif
#endif
}
#else
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import WebFalcor.Scene.BoundedRayOrigin;
#include "RenderPasses/RasterLighting/SkyEnvironment.slangh"
import Scene.RaytracingInline;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;
import Scene.Material.ShadingUtils;
import Rendering.Materials.TexLODHelpers;

#define is_valid(name) (is_valid_##name != 0)

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
static int2 gClipPixel;
#endif

cbuffer CB
{
    uint2 gFrameDim;
    uint gRaysPerPixel;
    uint gSeed;
    float gMinRoughness;
    float gMaxRoughness;
    int gResolveRadius;
    float gEnvSpecLodScale;
    float3 gCamPos;
    uint _pad0;
};

Texture2D<uint4> gVBuffer;
Texture2D<float4> gViewW;
#if SKY_BOUNCE_INPUT
Texture2D<float4> gSkyBounce;
#endif
Texture2D<float4> gTraced;
Texture2D<float4> gGuide;
Texture2D<float4> gResolved;
#if COLOR_INPUT
Texture2D<float4> gColor;
#endif
#if SSR_INPUT
Texture2D<float4> gSSR;
#endif

RWTexture2D<float4> gTraceOut;
RWTexture2D<float4> gGuideOut;
RWTexture2D<float4> gLocalSpecOut;
#if WRITE_DST
RWTexture2D<float4> gDst;
#endif
#if WRITE_REFLECTION
RWTexture2D<float4> gReflectionOut;
#endif

#define GLASS_LIGHTING_ONLY
#include "RenderPasses/RasterLighting/SampledSkyGGX.slangh"

float computePrimaryRayConeLod(const uint2 pixel, const HitInfo hit, const ShadingData sd, const float3 rayDir)
{
    if (sd.mtl.getAlphaMode() == AlphaMode::Mask) return -64.f;
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangleHit = hit.getTriangleHit();
        const VertexData v = gScene.getVertexDataRayCones(triangleHit.instanceID, triangleHit.primitiveIndex, triangleHit.getBarycentricWeights());
        const Ray ray0 = gScene.camera.computeRayPinhole(pixel, gFrameDim);
        const Ray ray1 = gScene.camera.computeRayPinhole(pixel + uint2(0, 1), gFrameDim);
        const float spreadAngle = asin(min(length(cross(ray0.dir, ray1.dir)), 1.f));
        const float width = distance(ray0.origin, sd.posW) * spreadAngle;
        const float cosine = max(abs(dot(rayDir, sd.faceN)), 1e-4f);
        const float lambda = v.coneTexLODValue + log2(max(width, 1e-12f) / cosine);
        return isfinite(lambda) ? clamp(lambda, -64.f, 64.f) : -64.f;
    }
#endif
    return -64.f;
}

ShadingData loadShadingData(const HitInfo hit, const float3 rayDir)
{
    VertexData v = {};
    uint materialID = {};
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_TRIANGLE_MESH)
    if (hit.getType() == HitType::Triangle)
    {
        const TriangleHit triangleHit = hit.getTriangleHit();
        v = gScene.getVertexData(triangleHit);
        materialID = gScene.getMaterialID(triangleHit.instanceID);
    }
#endif
    return gScene.materials.prepareShadingData(v, materialID, -rayDir);
}

float3 shadeLocalSpecularHit(const TriangleHit hit, const float3 incoming, const uint2 pixel, const uint rayIdx, const float3 skyBounceHint)
{
    const uint materialID = gScene.getMaterialID(hit.instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(gScene.getVertexData(hit), materialID, -incoming);
    if (sd.mtl.getActiveLobes() != 0u)
    {
        const bool flip = dot(sd.frame.N, sd.V) < 0.f;
        if (!sd.frontFacing) sd.mtl.setDoubleSided(flip);
        else if (flip) sd.frame.N = -sd.frame.N;
    }
    let mi = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f));
    float3 result = float3(0.f);
#if USE_EMISSIVE
    result += mi.getProperties(sd).emission;
#endif
    if (sd.mtl.getActiveLobes() == 0u) return result;
    SampleGenerator sg = SampleGenerator(pixel, gSeed * 37u + rayIdx + 1u);
    const float3 faceN = sd.getOrientedFaceNormal();
#if USE_ANALYTIC_LIGHTS
    for (uint i = 0u; i < gScene.getLightCount(); ++i)
    {
        const LightData light = gScene.getLight(i);
        AnalyticLightSample ls;
        if (!skySecondaryLightSample(sd.posW, light, sampleNext2D(sg), ls)) continue;
        const float3 side = dot(faceN, ls.dir) >= 0.f ? faceN : -faceN;
        SkyHitFilter filter;
        uint instance, primitive;
        float2 barycentrics;
        float t;
        if (light.shadowDisabled == 0u && traverseBvhFiltered(
            Ray(computeRayOrigin(sd.posW, side), ls.dir, 0.f, ls.distance), true, filter,
            instance, primitive, barycentrics, t, defaultFrameMotionTime())) continue;
        result += mi.eval(sd, ls.dir, sg) * ls.Li;
    }
#endif
#if BOUNCE_SHADING
    BSDFSample bs;
    if (mi.sample(sd, sg, bs, true) && bs.pdf > 0.f)
    {
        const float3 side = bs.isLobe(LobeType::Transmission) ? -faceN : faceN;
        if (dot(side, bs.wo) > 0.f)
        {
            bool blocked;
            TriangleHit blocker;
            float3 throughput;
            const float3 transmittance = skyPathTransmittance(computeRayOrigin(sd.posW, side), bs.wo, blocked, blocker, throughput);
#if USE_ENV_LIGHT
            result += bs.weight * transmittance * sampleSkyDirection(bs.wo);
#endif
#if SKY_BOUNCE_INPUT
            if (blocked && any(throughput > float3(0.f)))
                result += bs.weight * throughput * skyBounceHint;
#endif
        }
    }
#endif
    return result;
}

[numthreads(16, 16, 1)]
void trace(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
#ifdef INSTANCE_CLIP
    gClipPixel = int2(pixel);
#endif
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid())
    {
        gTraceOut[pixel] = float4(0.f);
        gGuideOut[pixel] = float4(0.f);
        return;
    }

    const float3 rayDir = is_valid(gViewW) ? -gViewW[pixel].xyz : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
    const ShadingData sd = loadShadingData(hit, rayDir);
    let lod = ExplicitRayConesLodTextureSampler(computePrimaryRayConeLod(pixel, hit, sd, rayDir));
    uint hints = 0u;
#if ADJUST_VBUFFER_SHADING_NORMALS
    hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
    let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
    const BSDFProperties props = mi.getProperties(sd);
#if ADJUST_VBUFFER_SHADING_NORMALS
    const float3 specN = ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, props.guideNormal);
#else
    const float3 specN = props.guideNormal;
#endif
    const float linearDepth = length(sd.posW - gCamPos);
    gGuideOut[pixel] = float4(specN, linearDepth);

    const float roughness = props.roughness;
    if (sd.mtl.getActiveLobes() == 0u || roughness < gMinRoughness || roughness > gMaxRoughness || dot(specN, sd.V) <= 0.f)
    {
        gTraceOut[pixel] = float4(0.f);
        return;
    }

    float lobeMetallic = 0.f;
    float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
    if (!gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0))
    {
        lobeMetallic = 1.f;
        lobeDielectricF0 = float3(0.f);
    }
    const float F90 = gScene.materials.getSpecularF90(sd.materialID, sd.uv, sd.uv1, lod);
    const SkyLobeFrame frame = skyBaseFrame(sd, specN, roughness, lod);
    const float3 V = float3(dot(sd.V, frame.T), dot(sd.V, frame.B), dot(sd.V, frame.N));
    if (V.z <= 0.f)
    {
        gTraceOut[pixel] = float4(0.f);
        return;
    }

#if SKY_BOUNCE_INPUT
    const float3 skyBounceHint = max(gSkyBounce[pixel].rgb, float3(0.f));
#else
    const float3 skyBounceHint = float3(0.f);
#endif

    const float3 faceN = sd.getOrientedFaceNormal();
    const float3 origin = computeRayOrigin(sd.posW, faceN);
    const uint count = max(gRaysPerPixel, 1u);
    const float2 shift = skySampleShift(pixel, gSeed, 0u, 1u, 0u, 0u);

    float3 radNum = float3(0.f);
    float3 radDen = float3(0.f);
    uint blockedCount = 0u;
    for (uint i = 0u; i < count; ++i)
    {
        float3 weight;
        const float3 L = skyGGXDirectionPrincipled(V, frame.alpha, skySamplePoint(i, count, shift),
                                                   lobeMetallic, props.specularReflectance, lobeDielectricF0, F90, weight);
        if (L.z <= 0.f) continue;
        const float3 direction = L.x * frame.T + L.y * frame.B + L.z * frame.N;
        if (dot(direction, faceN) <= 0.f) continue;

        bool found;
        TriangleHit localHit;
        float3 throughput;
        skyPathTransmittance(origin, direction, found, localHit, throughput);
        if (found && any(throughput > float3(0.f)))
        {
            blockedCount++;
            const float3 hitL = shadeLocalSpecularHit(localHit, direction, pixel, i, skyBounceHint);
            const float3 w = weight * throughput;
            radNum += w * hitL;
            radDen += w;
        }
    }

    float3 localRad = float3(0.f);
    for (uint c = 0u; c < 3u; ++c)
    {
        if (radDen[c] > 1e-6f && isfinite(radNum[c]))
            localRad[c] = max(radNum[c] / radDen[c], 0.f);
    }
    const float blockedFrac = float(blockedCount) / float(count);
    gTraceOut[pixel] = float4(localRad, blockedFrac);
}

[numthreads(16, 16, 1)]
void resolve(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 p = dispatchThreadId.xy;
    if (any(p >= gFrameDim)) return;
    const float4 center = gTraced[p];
    const float4 g0 = gGuide[p];
    const float d0 = g0.w;
    if (gResolveRadius <= 0 || d0 <= 0.f || center.a <= 0.f)
    {
        gLocalSpecOut[p] = center;
        return;
    }
    const float3 n0 = g0.xyz;
    float3 sumL = float3(0.f);
    float sumA = 0.f;
    float sumW = 0.f;
    float sumG = 0.f;
    for (int dy = -gResolveRadius; dy <= gResolveRadius; ++dy)
    {
        for (int dx = -gResolveRadius; dx <= gResolveRadius; ++dx)
        {
            const int2 q = int2(p) + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(gFrameDim))) continue;
            const float4 gq = gGuide[q];
            if (gq.w <= 0.f) continue;
            const float nSim = pow(max(dot(n0, gq.xyz), 0.f), 16.f);
            const float dSim = exp(-abs(gq.w - d0) / max(0.02f * d0, 1e-4f));
            const float g = nSim * dSim;
            const float4 tq = gTraced[q];
            sumG += g;
            sumA += g * tq.a;
            if (tq.a > 0.f)
            {
                const float w = g * tq.a;
                sumW += w;
                sumL += w * tq.rgb;
            }
        }
    }
    const float outA = sumG > 0.f ? sumA / sumG : center.a;
    const float3 outL = sumW > 0.f ? sumL / sumW : center.rgb;
    gLocalSpecOut[p] = float4(outL, outA);
}

[numthreads(16, 16, 1)]
void composite(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 loc = gResolved[pixel];
    float3 specBvh = float3(0.f);
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (hit.isValid() && loc.a > 0.f)
    {
        const float3 rayDir = is_valid(gViewW) ? -gViewW[pixel].xyz : gScene.camera.computeRayPinhole(pixel, gFrameDim).dir;
        const ShadingData sd = loadShadingData(hit, rayDir);
        let lod = ExplicitRayConesLodTextureSampler(computePrimaryRayConeLod(pixel, hit, sd, rayDir));
        uint hints = 0u;
#if ADJUST_VBUFFER_SHADING_NORMALS
        hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
        let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
        const BSDFProperties props = mi.getProperties(sd);
        const float w = smoothstep(0.01f, 0.09f, props.roughness * props.roughness);
        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
        if (!gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0))
        {
            lobeMetallic = 1.f;
            lobeDielectricF0 = float3(0.f);
        }
        const PrincipledEnergy energy = gScene.materials.bsdfEnergy(
            lobeMetallic,
            lobeBase,
            lobeDielectricF0,
            props.roughness,
#if ADJUST_VBUFFER_SHADING_NORMALS
            dot(ensureValidSpecularReflection(sd.getOrientedFaceNormal(), sd.V, props.guideNormal), sd.V));
#else
            dot(props.guideNormal, sd.V));
#endif
        specBvh = w * loc.a * energy.specularAlbedo * energy.multiscatter * loc.rgb;
    }
#if SSR_INPUT
    const float4 ssr = gSSR[pixel];
    const float conf = saturate(ssr.a);
    const float3 blended = ssr.rgb + (1.f - conf) * specBvh;
    const float cov = saturate(conf + (1.f - conf) * loc.a);
#else
    const float3 blended = specBvh;
    const float cov = loc.a;
#endif
#if WRITE_REFLECTION
    gReflectionOut[pixel] = float4(blended, cov);
#endif
#if WRITE_DST
#if COLOR_INPUT
    const float4 c = gColor[pixel];
    gDst[pixel] = float4(c.rgb + blended, c.a);
#else
    gDst[pixel] = float4(blended, cov);
#endif
#endif
}
#endif
