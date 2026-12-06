/**
 * WebFalcor forward alpha-blended pass (render-fix step 11, I10 BLEND; A189 winding, two-sided & skyLighting).
 * Rasterizes glTF alphaMode BLEND meshes back-to-front over the lit opaque/glass scene (`color` -> `dst`),
 * depth-tested (LessEqual, no depth write) against `depth`, with hardware straight-alpha blending
 * (`dst = alpha * src + (1 - alpha) * dst`, matching Cycles' Mix(Transparent, Principled, alpha)).
 * Uses non-indexed vertex pulling (`gScene.getFaceNormalW`) so geometric back faces get exact winding-oriented
 * face normals (`sd.frontFacing == false`, enabling `flipShadingNormal` on double-sided BLEND surfaces), and
 * exposes `psBack` / `psFront` entry points so each BLEND draw composites back faces before front faces.
 * `SKY_LIGHTING_MODE` is selected explicitly by `ForwardAlphaBlend.skyLighting` (0 = Off, 1 = SH, 2 = SkyVisibility).
 */
#include "Scene/VertexAttrib.slangh"
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"
#include "RenderPasses/RasterLighting/EnvSpecOcclusion.slangh"

import Scene.Raster;
import Scene.Shading;
import WebFalcor.Scene.BoundedRayOrigin;
import WebFalcor.Scene.ShadowTerminator;

#ifndef SHADOW_TERMINATOR_GEOMETRY_OFFSET
#define SHADOW_TERMINATOR_GEOMETRY_OFFSET 0.1
#endif
#ifndef SHADOW_TERMINATOR_SHADING_OFFSET
#define SHADOW_TERMINATOR_SHADING_OFFSET 0.0
#endif
import Scene.Material.ShadingUtils;
import Rendering.Lights.LightHelpers;
import Rendering.Materials.TexLODHelpers;
#ifdef FORWARD_TRANSMISSION
import Rendering.Materials.Fresnel;
#endif
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY || ENV_SPEC_OCCLUSION
import Scene.RaytracingInline;
#endif

cbuffer PerFrameCB
{
    float3 gCamForward;
    float gEnvSpecLodScale;
    float gDepthBias;
    float gNormalBias;
    int gPcfRadius;
    float gEnvSpecOcclusionMaxRoughness;
    uint gEnvSpecOcclusionFade;
    uint3 _pad0;
#ifdef FORWARD_TRANSMISSION
    float gSlabThickness;
    uint gOpaqueMipCount;
#endif
};

#if SKY_LIGHTING_MODE == 2
Texture2D<float4> gSkyIndirect;
#elif SKY_LIGHTING_MODE == 1
StructuredBuffer<float4> gEnvSH;
#endif
#if SHADOW_MODE == 1
Texture2D<float> gShadowMap;
StructuredBuffer<float4> gCascadeData;
#endif

#ifdef FORWARD_TRANSMISSION
Texture2D<float4> gOpaqueRadiance;

/** Bilinear color-pyramid sampling that also supports unfilterable RGBA32Float views. */
float3 sampleOpaqueMip(float2 uv, uint mip)
{
    uint width, height, levels;
    gOpaqueRadiance.GetDimensions(mip, width, height, levels);
    const int2 last = int2(width, height) - 1;
    const float2 texel = uv * float2(width, height) - 0.5f;
    const int2 base = int2(floor(texel));
    const float2 f = frac(texel);
    const float3 a = gOpaqueRadiance.Load(int3(clamp(base, int2(0), last), mip)).rgb;
    const float3 b = gOpaqueRadiance.Load(int3(clamp(base + int2(1, 0), int2(0), last), mip)).rgb;
    const float3 c = gOpaqueRadiance.Load(int3(clamp(base + int2(0, 1), int2(0), last), mip)).rgb;
    const float3 d = gOpaqueRadiance.Load(int3(clamp(base + int2(1, 1), int2(0), last), mip)).rgb;
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float3 sampleOpaqueRadiance(const float2 uv, const float lod)
{
    const uint low = uint(lod);
    const uint high = min(low + 1u, gOpaqueMipCount - 1u);
    return lerp(sampleOpaqueMip(uv, low), sampleOpaqueMip(uv, high), frac(lod));
}

float3 evalForwardTransmission<L : ITextureSampler>(
    const ShadingData sd, const BSDFProperties props, L lod, const GeometryInstanceID instanceID,
    const float metallic, const float3 dielectricF0, inout float3 forwardSpecularAlbedo)
{
    const BasicMaterialData data = gScene.materials.getBasicMaterialData(sd.materialID);
    let s = gScene.materials.getTextureSampler(sd.mtl.getDefaultTextureSamplerID());
    const float weight = saturate(gScene.materials.getSpecularTransmission(data, s, sd.uv, sd.uv1, lod) * (1.f - metallic));
    if (weight <= 0.f) return float3(0.f);

    const float3 normal = faceforward(props.guideNormal, -sd.V, props.guideNormal);
    const bool thin = sd.mtl.isThinSurface();
    const float ior = max(float(sd.mtl.getIoR()), 1e-4f);
    const float eta = thin || sd.frontFacing ? 1.f / ior : ior;
    const float NoV = saturate(dot(props.guideNormal, sd.V));
    const float maxF0 = max(dielectricF0.r, max(dielectricF0.g, dielectricF0.b));
    const float3 dielectricAlbedo = maxF0 > 0.f
        ? lerp(dielectricF0, float3(1.f), gScene.materials.bsdfDielectricS(props.roughness, NoV, maxF0))
        : float3(0.f);
    const float3 direction = thin ? -sd.V : refract(-sd.V, normal, eta);
    const bool tir = all(direction == 0.f);
    float3 reflection = dielectricAlbedo;
    if (tir) reflection = float3(1.f);
    else if (props.roughness == 0.f)
        reflection = float3(evalFresnelDielectric(eta, saturate(dot(normal, sd.V))));
    if (thin) reflection = 2.f * reflection / (1.f + reflection);

    // Replace the transmitting fraction of the base dielectric lobe. The sky
    // lighting block evaluates reflected radiance with its normal visibility.
    forwardSpecularAlbedo = saturate(forwardSpecularAlbedo + weight * (reflection - dielectricAlbedo));
    if (tir) return float3(0.f);

    float3 displacement = float3(0.f);
    if (!thin)
    {
        float authoredThickness;
        if (gScene.materials.getVolumeThickness(data, s, sd.uv, sd.uv1, lod, authoredThickness))
        {
            // glTF thickness is in object units. The Khronos sample renderer scales its refracted
            // displacement by the instance transform's column lengths for nonuniform scaling.
            const float3x3 world = (float3x3)gScene.getWorldMatrix(instanceID);
            const float3 scale = float3(length(mul(world, float3(1.f, 0.f, 0.f))),
                                        length(mul(world, float3(0.f, 1.f, 0.f))),
                                        length(mul(world, float3(0.f, 0.f, 1.f))));
            displacement = direction * authoredThickness * scale;
        }
        else
        {
            const float distance = gSlabThickness / max(abs(dot(direction, normal)), 0.01f);
            displacement = distance * direction;
        }
    }
    const float3 exit = sd.posW + displacement;
    const float4 clip = mul(gScene.camera.getViewProj(), float4(exit, 1.f));
    float3 radiance = float3(0.f);
#if FORWARD_HAS_ENV
    radiance = gScene.envMap.eval(direction, props.roughness * gEnvSpecLodScale);
#endif
    if (clip.w > 0.f)
    {
        const float2 uv = clip.xy / clip.w * float2(0.5f, -0.5f) + 0.5f;
        if (all(uv >= 0.f) && all(uv <= 1.f))
            radiance = sampleOpaqueRadiance(uv, props.roughness * float(gOpaqueMipCount - 1u));
    }
    const float3 tint = gScene.materials.getTransmissionColor(data, s, sd.uv, sd.uv1, lod);
    return weight * (1.f - reflection) * radiance * tint * exp(-float3(data.volumeAbsorption) * length(displacement));
}
#endif

struct PullVSIn
{
    uint vertexID : SV_VertexID;
    uint instanceID : DRAW_ID;
};

struct PullVSOut
{
    float3 normalW : NORMAL;
    float4 tangentW : TANGENT;
    float2 texC : TEXCRD;
#if SCENE_HAS_UV1
    float2 texC1 : TEXCRD1;
#endif
    float3 posW : POSW;
    nointerpolation uint instanceIdx : INSTANCE_IDX;
    nointerpolation uint materialID : MATERIAL_ID;
    nointerpolation uint triangleIndex : TRI_INDEX;
    float2 barycentrics : TRI_BARYCENTRICS;
    float4 posH : SV_POSITION;
};

PullVSOut vsMain(PullVSIn vsIn)
{
    PullVSOut vsOut;
    GeometryInstanceID instanceID;
    instanceID.index = vsIn.instanceID;

    const uint triangleIndex = vsIn.vertexID / 3u;
    const uint corner = vsIn.vertexID % 3u;
    const GeometryInstanceData instance = gScene.getGeometryInstance(instanceID);
    const uint3 localIndices = gScene.getLocalIndices(
        instance.ibOffset,
        triangleIndex,
        instance.flags & uint(GeometryInstanceFlags::Use16BitIndices)
    );
    const StaticVertexData v = gScene.getVertex(instance.vbOffset + localIndices[corner]);

    const float4x4 worldMat = gScene.getWorldMatrix(instanceID);
    const float3 posW = mul(worldMat, float4(v.position, 1.f)).xyz;
    vsOut.posW = posW;
    vsOut.posH = mul(gScene.camera.getViewProj(), float4(posW, 1.f));
    vsOut.instanceIdx = vsIn.instanceID;
    vsOut.materialID = gScene.getMaterialID(instanceID);
    vsOut.texC = v.texCrd;
#if SCENE_HAS_UV1
    vsOut.texC1 = gScene.getTexCrd1(instance.vbOffset + localIndices[corner], v.texCrd);
#endif
    vsOut.normalW = mul(gScene.getInverseTransposeWorldMatrix(instanceID), v.normal);
    vsOut.tangentW = float4(mul((float3x3)worldMat, v.tangent.xyz), v.tangent.w);
    vsOut.triangleIndex = triangleIndex;
    vsOut.barycentrics = float2(corner == 1u ? 1.f : 0.f, corner == 2u ? 1.f : 0.f);
    return vsOut;
}

#if SHADOW_MODE == 1
int csmLightIndex() { return asint(gCascadeData[0].x); }
uint csmCascadeCount() { return asuint(gCascadeData[0].y); }
uint csmCascadeSize() { return asuint(gCascadeData[0].z); }
float4 csmSplits() { return gCascadeData[1]; }
float4 csmTexelWorld() { return gCascadeData[2]; }
float4 csmDepthScale() { return gCascadeData[3]; }
float csmBlend() { return gCascadeData[0].w; }
float4x4 csmViewProj(uint c)
{
    const uint base = 4u + c * 4u;
    return float4x4(gCascadeData[base], gCascadeData[base + 1u], gCascadeData[base + 2u], gCascadeData[base + 3u]);
}

float shadowCompare(uint cascade, int2 t, float z)
{
    const uint size = csmCascadeSize();
    t = clamp(t, int2(0), int2(int(size) - 1));
    const float d = gShadowMap.Load(int3(int(cascade * size) + t.x, t.y, 0));
    return z <= d ? 1.f : 0.f;
}

/// Visibility of one cascade `c` (1 = lit). `inside` reports whether the point lies inside that cascade's map; outside it
/// (or for a non-finite input) the point counts as lit, as before.
float sampleShadowMapCascade(uint c, float3 posW, float3 faceN, float3 L, out bool inside)
{
    inside = false;
    const float3 n = dot(faceN, L) >= 0.f ? faceN : -faceN;
    const float3 p = posW + n * (gNormalBias * csmTexelWorld()[c]);
    const float4 q = mul(csmViewProj(c), float4(p, 1.f));
    if (!isAllFinite(q)) return 1.f;
    const float2 uv = float2(q.x * 0.5f + 0.5f, 0.5f - q.y * 0.5f);
    if (any(uv < 0.f) || any(uv > 1.f) || q.z > 1.f) return 1.f;
    inside = true;
    const float z = q.z - gDepthBias * csmDepthScale()[c];
    const float2 tc = uv * float(csmCascadeSize()) - 0.5f;
    const int2 t0 = int2(floor(tc));
    const float2 f = tc - float2(t0);
    float sum = 0.f;
    for (int dy = -gPcfRadius; dy <= gPcfRadius; dy++)
    {
        for (int dx = -gPcfRadius; dx <= gPcfRadius; dx++)
        {
            const int2 t = t0 + int2(dx, dy);
            const float s00 = shadowCompare(c, t, z);
            const float s10 = shadowCompare(c, t + int2(1, 0), z);
            const float s01 = shadowCompare(c, t + int2(0, 1), z);
            const float s11 = shadowCompare(c, t + int2(1, 1), z);
            sum += lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
        }
    }
    const float k = float(2 * gPcfRadius + 1);
    return sum / (k * k);
}

float sampleShadowMap(float3 posW, float3 faceN, float3 L)
{
    const uint count = csmCascadeCount();
    if (count == 0u) return 1.f;
    const float viewZ = dot(posW - gScene.camera.getPosition(), gCamForward);
    const float4 splits = csmSplits();
    uint c = 0;
    while (c + 1 < count && viewZ > splits[c]) c++;
    bool inside;
    float v = sampleShadowMapCascade(c, posW, faceN, L, inside);
    // Cascade blending (CascadedShadowMap.blendFraction): inside the last `blend` fraction of the cascade's far depth, mix
    // with the next cascade so the seam has no step. Only where the next cascade covers the point.
    const float blend = csmBlend();
    if (blend > 0.f && c + 1 < count && splits[c] > 0.f)
    {
        const float t = saturate((viewZ - splits[c] * (1.f - blend)) / (splits[c] * blend));
        if (t > 0.f)
        {
            bool insideNext;
            const float vNext = sampleShadowMapCascade(c + 1, posW, faceN, L, insideNext);
            if (insideNext) v = lerp(v, vNext, t);
        }
    }
    return v;
}
#endif

#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY || ENV_SPEC_OCCLUSION
float traceBlendShadow(const float3 origin, const float3 dir, const float distance, const bool blendOnly)
{
    float transmittance = 1.f;
    float3 rayOrigin = origin;
    float remaining = distance;
    AlphaTestHitFilter filter = { true };
    for (uint layer = 0u; layer < 8u; ++layer)
    {
        if (remaining <= 0.f) return transmittance;
        uint instance, primitive;
        float2 barycentrics;
        float hitT;
        if (!traverseBvhFiltered(Ray(rayOrigin, dir, 0.f, remaining), false, filter,
                                 instance, primitive, barycentrics, hitT)) return transmittance;
        TriangleHit hit;
        hit.instanceID.index = instance;
        hit.primitiveIndex = primitive;
        hit.barycentrics = barycentrics;
        const uint materialID = gScene.getMaterialID(hit.instanceID);
        const MaterialHeader header = gScene.materials.getMaterialHeader(materialID);
        if (!header.isAlphaBlend()) return blendOnly ? transmittance : 0.f;
        StaticVertexData vertices[3];
        const VertexData vertex = gScene.getVertexData(hit, vertices);
        const float alpha = gScene.materials.getBaseColorAlpha(vertex, materialID, ExplicitLodTextureSampler(0.f));
        transmittance *= (1.f - alpha);
        if (transmittance <= 1e-5f) return 0.f;
        const float3 next = offsetBoundedRayOrigin(vertex.posW, vertex.faceNormalW, dir,
            trianglePositionErrorFromVertices(hit, vertices[0].position, vertices[1].position, vertices[2].position));
        remaining -= dot(next - rayOrigin, dir);
        rayOrigin = next;
        if (remaining <= 0.f) return transmittance;
    }
    return 0.f;
}
#endif

#if ENV_SPEC_OCCLUSION
#if SKY_LIGHTING_MODE == 2
/** SkyVisibility mode: blends exact mirror ray (sharp lobes) into Lagarde sky-cone AO from `gSkyIndirect.a` (broad lobes). */
float envReflectionVisibility(const ShadingData sd, const float3 direction, const float NoV, const float roughness, const float skyVis, const float3 positionError)
{
    const float weight = envSpecOcclusionWeight(roughness, gEnvSpecOcclusionMaxRoughness, gEnvSpecOcclusionFade != 0u);
    if (!(weight > 0.f)) return 1.f;
    const float alpha = roughness * roughness;
    const float t = smoothstep(0.01f, 0.09f, alpha);
    float occluded = 0.f;
    if (t > 0.f)
    {
        const float lagarde = saturate(pow(NoV + skyVis, exp2(-16.f * alpha - 1.f)) - 1.f + skyVis);
        occluded += t * lagarde;
    }
    if (t < 1.f)
    {
        const float3 origin = offsetTriangleRayOrigin(sd, direction, positionError);
        const float mirrorOpen = traceBlendShadow(origin, direction, FLT_MAX, false);
        occluded += (1.f - t) * mirrorOpen;
    }
    return lerp(1.f, occluded, weight);
}
#else
/** SH mode: single mirror-ray occlusion weighted by `envSpecOcclusionWeight`, matching DeferredLighting's non-SkyVis path. */
float envReflectionVisibility(const ShadingData sd, const float3 direction, const float roughness, const float3 positionError)
{
    const float weight = envSpecOcclusionWeight(roughness, gEnvSpecOcclusionMaxRoughness, gEnvSpecOcclusionFade != 0u);
    if (!(weight > 0.f)) return 1.f;
    const float3 origin = offsetTriangleRayOrigin(sd, direction, positionError);
    const float open = traceBlendShadow(origin, direction, FLT_MAX, false);
    return lerp(1.f, open, weight);
}
#endif
#endif

float evalVisibility(const ShadingData sd, const AnalyticLightSample ls, uint lightIndex, const float3 positionError, const HitInfo hit)
{
#if SHADOW_MODE == 1
    if (int(lightIndex) == csmLightIndex())
    {
        float vis = sampleShadowMap(sd.posW, sd.faceN, ls.dir);
#if RT_LIGHT_VISIBILITY
        if (vis > 0.f)
        {
            const Ray ray = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, positionError);
            vis *= traceBlendShadow(ray.origin, ray.dir, ray.tMax, true);
        }
#endif
        return vis;
    }
#endif
#if SHADOW_MODE == 2 || RT_LIGHT_VISIBILITY
    const Ray shadow = boundedAnalyticShadowRay(sd.posW, sd.faceN, ls.dir, ls.distance, positionError);
    const Ray ray = applyShadowTerminatorGeometry(shadow, hit, sd, SHADOW_TERMINATOR_GEOMETRY_OFFSET, ls.distance == FLT_MAX);
    return traceBlendShadow(ray.origin, ray.dir, ray.tMax, false);
#else
    return 1.f;
#endif
}

void evalLambertGGX(const BSDFProperties p, const float3 N, const float3 V, const float3 L, const float f90, out float3 diff, out float3 spec)
{
    diff = float3(0.f);
    spec = float3(0.f);
    const float NoL = dot(N, L);
    const float NoV = dot(N, V);
    if (NoL <= kMinCosTheta || NoV <= kMinCosTheta) return;
    diff = p.diffuseReflectionAlbedo * (M_1_PI * NoL);
    if (p.roughness <= 0.f) return;
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));
    const float a = max(p.roughness * p.roughness, 0.0064f);
    const float a2 = a * a;
    const float dd = NoH * NoH * (a2 - 1.f) + 1.f;
    const float D = a2 / (M_PI * dd * dd);
    const float vis = 0.5f / (NoL * sqrt(NoV * NoV * (1.f - a2) + a2) + NoV * sqrt(NoL * NoL * (1.f - a2) + a2));
    const float3 F = p.specularReflectance + (f90 - p.specularReflectance) * pow(1.f - VoH, 5.f);
    spec = F * (D * vis * NoL);
}

void evalLambertGGXAnisotropic(const BSDFProperties p, const float3 N, const float3 T, const float3 B, const float3 V, const float3 L, const float f90, const float2 alphas, out float3 diff, out float3 spec)
{
    diff = float3(0.f);
    spec = float3(0.f);
    const float NoL = dot(N, L);
    const float NoV = dot(N, V);
    if (NoL <= kMinCosTheta || NoV <= kMinCosTheta) return;
    diff = p.diffuseReflectionAlbedo * (M_1_PI * NoL);
    if (p.roughness <= 0.f) return;
    const float3 H = normalize(V + L);
    const float at = alphas.x, ab = alphas.y;
    const float ToH = dot(T, H), BoH = dot(B, H), NoH = saturate(dot(N, H));
    const float d = ToH * ToH / (at * at) + BoH * BoH / (ab * ab) + NoH * NoH;
    const float D = 1.f / (M_PI * at * ab * d * d);
    const float vis = 0.5f / (NoL * length(float3(at * dot(T, V), ab * dot(B, V), NoV)) + NoV * length(float3(at * dot(T, L), ab * dot(B, L), NoL)));
    const float VoH = saturate(dot(V, H));
    const float3 F = p.specularReflectance + (f90 - p.specularReflectance) * pow(1.f - VoH, 5.f);
    spec = F * (D * vis * NoL);
}

float evalCoatGGX(const float3 N, const float3 V, const float3 L, const float roughness)
{
    const float NoL = dot(N, L);
    const float NoV = dot(N, V);
    if (NoL <= kMinCosTheta || NoV <= kMinCosTheta) return 0.f;
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));
    const float a = max(roughness * roughness, 0.0064f);
    const float a2 = a * a;
    const float dd = NoH * NoH * (a2 - 1.f) + 1.f;
    const float D = a2 / (M_PI * dd * dd);
    const float vis = 0.5f / (NoL * sqrt(NoV * NoV * (1.f - a2) + a2) + NoV * sqrt(NoL * NoL * (1.f - a2) + a2));
    const float F = gScene.materials.bsdfCoatFresnel(VoH);
    return F * D * vis * NoL;
}

#if SKY_LIGHTING_MODE == 1
float3 shIrradiance(float3 n)
{
    const float A0 = M_PI, A1 = 2.f * M_PI / 3.f, A2 = M_PI / 4.f;
    float3 E = A0 * 0.282095f * gEnvSH[0].rgb;
    E += A1 * 0.488603f * (n.y * gEnvSH[1].rgb + n.z * gEnvSH[2].rgb + n.x * gEnvSH[3].rgb);
    E += A2 * (1.092548f * (n.x * n.y * gEnvSH[4].rgb + n.y * n.z * gEnvSH[5].rgb + n.x * n.z * gEnvSH[7].rgb)
               + 0.315392f * (3.f * n.z * n.z - 1.f) * gEnvSH[6].rgb + 0.546274f * (n.x * n.x - n.y * n.y) * gEnvSH[8].rgb);
    return max(E, float3(0.f));
}
#endif

/** Shared pixel shading; faceMode: 0 = all faces, 1 = geometric back faces (!sd.frontFacing), 2 = geometric front faces (sd.frontFacing). */
float4 shadeAlphaBlend(const PullVSOut pIn, const float2 texCdx, const float2 texCdy, const uint faceMode)
{
    GeometryInstanceID instanceID;
    instanceID.index = pIn.instanceIdx;
    VertexData v;
    v.posW = pIn.posW;
    v.texC = pIn.texC;
#if SCENE_HAS_UV1
    v.texC1 = pIn.texC1;
#endif
    v.normalW = normalize(pIn.normalW);
    v.faceNormalW = gScene.getFaceNormalW(instanceID, pIn.triangleIndex, pIn.normalW);
    v.tangentW.xyz = normalize(pIn.tangentW.xyz);
    v.tangentW.w = sign(pIn.tangentW.w);

    const float3 viewDir = normalize(gScene.camera.getPosition() - v.posW);
    const ShadingData sd = gScene.materials.prepareShadingData(v, pIn.materialID, viewDir);
    TriangleHit hit;
    hit.instanceID = instanceID;
    hit.primitiveIndex = pIn.triangleIndex;
    hit.barycentrics = pIn.barycentrics;
    const float3 positionError = trianglePositionError(HitInfo(hit));
    if (faceMode == 1u && sd.frontFacing) discard;
    if (faceMode == 2u && !sd.frontFacing) discard;

    let lod = ExplicitGradientTextureSampler(texCdx, texCdy);
#ifdef FORWARD_TRANSMISSION
    if (!sd.mtl.isAlphaBlend() && gScene.materials.alphaTest(v, pIn.materialID, lod)) discard;
    const float alpha = sd.mtl.isAlphaBlend() ? saturate(gScene.materials.getBaseColorAlpha(v, pIn.materialID, lod)) : 1.f;
#else
    const float alpha = gScene.materials.getBaseColorAlpha(v, pIn.materialID, lod);
#endif
    if (alpha <= 1e-5f) discard;

    uint hints = 0u;
#if ADJUST_SHADING_NORMALS
    hints |= (uint)MaterialInstanceHints::AdjustShadingNormal;
#endif
    let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
    BSDFProperties props = mi.getProperties(sd);
    {
        float3 plainAlbedo;
        if (gScene.materials.getPrincipledDiffuseAlbedo(sd.materialID, sd.uv, sd.uv1, lod, plainAlbedo)) props.diffuseReflectionAlbedo = plainAlbedo;
    }

    float3 diffuse = float3(0.f);
    float3 specular = float3(0.f);
    float3 other = props.emission;

    if (sd.mtl.getActiveLobes() != 0)
    {
        const float3 geometricN = (!sd.frontFacing && sd.mtl.isDoubleSided()) ? -sd.frame.N : sd.frame.N;
        const float3 shadingN = props.guideNormal;
        const float specularF90 = gScene.materials.getSpecularF90(sd.materialID, sd.uv, sd.uv1, lod);

        float coatWeight = 0.f, coatRoughness = 0.f;
        bool hasCoat = false;
        float3 coatN = geometricN;
        float3 sheenTint = float3(0.f);
        float sheenRoughness = 0.f;
        bool hasSheen = false;
        float anisotropyStrength = 0.f;
        float2 anisotropyDirection = float2(1.f, 0.f);
        bool hasAnisotropy = false;
        if (gScene.materials.isBasicMaterial(sd.materialID))
        {
            const BasicMaterialData md = gScene.materials.getBasicMaterialData(sd.materialID);
            SamplerState s = gScene.materials.getDefaultTextureSampler(sd.materialID);
            bool coatHasNormal;
            float3 coatEncodedNormal;
            hasCoat = gScene.materials.getClearcoatExtension(md, s, sd.uv, sd.uv1, lod, coatWeight, coatRoughness, coatHasNormal, coatEncodedNormal);
            if (hasCoat && coatHasNormal)
            {
                ShadingFrame coatFrame = computeShadingFrameFromNormalMap(sd, NormalMapType::RGB, coatEncodedNormal);
                flipShadingNormal(sd, coatFrame);
                coatN = coatFrame.N;
            }
            hasSheen = gScene.materials.getSheenExtension(md, s, sd.uv, sd.uv1, lod, sheenTint, sheenRoughness);
#ifdef SCENE_HAS_ANISOTROPY
            hasAnisotropy = gScene.materials.getAnisotropyExtension(md, s, sd.uv, sd.uv1, lod, anisotropyStrength, anisotropyDirection);
#endif
        }
        const float3 rawAnisoT = anisotropyDirection.x * sd.frame.T + anisotropyDirection.y * sd.frame.B;
        const float3 projAnisoT = rawAnisoT - shadingN * dot(shadingN, rawAnisoT);
        const float3 anisotropyT = dot(projAnisoT, projAnisoT) > 1e-8f ? normalize(projAnisoT) : sd.frame.T;
        const float3 anisotropyB = normalize(cross(shadingN, anisotropyT));
        const float anisoR2 = props.roughness * props.roughness;
        const float anisoAspect = sqrt(1.f - 0.9f * anisotropyStrength);
        const float2 anisotropyAlphas = max(float2(anisoR2 / anisoAspect, anisoR2 * anisoAspect), float2(0.0064f));

        PrincipledSheen sheen = gScene.materials.bsdfSheen(shadingN, sd.V, sheenRoughness);
        const float3 sheenWeight = hasSheen ? sheenTint * sheen.albedo : float3(0.f);
        float3 coatSpecular = float3(0.f);
        float3 sheenLight = float3(0.f);

        float lobeMetallic = 0.f;
        float3 lobeBase = float3(0.f), lobeDielectricF0 = props.specularReflectance;
        const bool hasPrincipledLobes = gScene.materials.getPrincipledLobes(sd.materialID, sd.uv, sd.uv1, lod, lobeMetallic, lobeBase, lobeDielectricF0);
        const PrincipledEnergy energy = gScene.materials.bsdfEnergy(lobeMetallic, lobeBase, lobeDielectricF0, props.roughness, dot(shadingN, sd.V));
        float3 forwardSpecularAlbedo = energy.specularAlbedo;
#ifdef FORWARD_TRANSMISSION
        if (hasPrincipledLobes)
            other += evalForwardTransmission(sd, props, lod, instanceID, lobeMetallic, lobeDielectricF0, forwardSpecularAlbedo);
#endif

#if USE_ANALYTIC_LIGHTS
        const float3 orientedFaceN = sd.getOrientedFaceNormal();
        const uint lightCount = gScene.getLightCount();
        for (uint i = 0; i < lightCount; i++)
        {
            const LightData light = gScene.getLight(i);
            AnalyticLightSample ls;
            if (!evalLightApproximate(sd.posW, light, ls)) continue;
            if (dot(orientedFaceN, ls.dir) <= kMinCosTheta) continue;
            const float vis = light.shadowDisabled != 0u ? 1.f : evalVisibility(sd, ls, i, positionError, HitInfo(hit));
            if (vis <= 0.f) continue;
            float3 fd, fs;
            if (hasAnisotropy) evalLambertGGXAnisotropic(props, shadingN, anisotropyT, anisotropyB, sd.V, ls.dir, specularF90, anisotropyAlphas, fd, fs);
            else evalLambertGGX(props, shadingN, sd.V, ls.dir, specularF90, fd, fs);
            if (hasCoat) coatSpecular += evalCoatGGX(coatN, sd.V, ls.dir, coatRoughness) * ls.Li * vis;
            if (hasSheen) sheenLight += sheenWeight * principledSheenEval(sheen, ls.dir) * ls.Li * vis;
            const float diffuseWeight = shadowTerminatorDiffuseWeight(dot(shadingN, ls.dir), SHADOW_TERMINATOR_SHADING_OFFSET);
            diffuse += fd * diffuseWeight * ls.Li * vis;
            specular += fs * energy.multiscatter * ls.Li * vis;
        }
#endif

#if SKY_LIGHTING_MODE != 0
        const float NoV = saturate(dot(shadingN, sd.V));
#if SKY_LIGHTING_MODE == 2
        const float4 skyData = gSkyIndirect.Load(int3(int2(pIn.posH.xy), 0));
        const float3 envIrr = skyData.rgb;
        const float skyVis = saturate(skyData.a);
        const float materialAO = 1.f;
        const float materialSpecAO = 1.f;
#else
        const float3 envIrr = shIrradiance(shadingN);
        const float materialAO = gScene.materials.getOcclusion(sd.materialID, sd.uv, sd.uv1, lod);
        const float materialSpecAO = gScene.materials.computeMaterialSpecularAO(NoV, materialAO, props.roughness);
#endif
        diffuse += props.diffuseReflectionAlbedo * envIrr * M_1_PI * materialAO;
        if (hasSheen) sheenLight += sheenWeight * envIrr * M_1_PI * materialAO;
        float3 envSpecN = shadingN;
        if (hasAnisotropy)
        {
            const float3 anisoTangent = cross(anisotropyB, sd.V);
            const float3 anisoNormal = cross(anisoTangent, anisotropyB);
            const float anisoLen2 = dot(anisoNormal, anisoNormal);
            const float bendFactor = 1.f - anisotropyStrength * (1.f - props.roughness);
            const float bendFactor4 = (bendFactor * bendFactor) * (bendFactor * bendFactor);
            if (anisoLen2 > 1e-8f) envSpecN = normalize(lerp(anisoNormal * rsqrt(anisoLen2), shadingN, bendFactor4));
        }
        const float3 R = reflect(-sd.V, envSpecN);
        float3 Lspec = dot(shadingN, sd.V) > kMinCosTheta ? gScene.envMap.eval(R, props.roughness * gEnvSpecLodScale) : float3(0.f);
#if ENV_SPEC_OCCLUSION
#if SKY_LIGHTING_MODE == 2
        if (any(Lspec > 0.f)) Lspec *= envReflectionVisibility(sd, R, NoV, props.roughness, skyVis, positionError);
#else
        if (any(Lspec > 0.f)) Lspec *= envReflectionVisibility(sd, R, props.roughness, positionError);
#endif
#endif
        specular += Lspec * forwardSpecularAlbedo * materialSpecAO;
#endif

        diffuse *= energy.diffuseWeight;
        if (hasCoat)
        {
            const float coatNoV = saturate(dot(coatN, sd.V));
            const float coatFresnel = gScene.materials.bsdfCoatFresnel(coatNoV);
            float3 coatEnv = float3(0.f);
#if SKY_LIGHTING_MODE != 0
            const float3 coatR = reflect(-sd.V, coatN);
            if (dot(shadingN, sd.V) > kMinCosTheta)
            {
                coatEnv = gScene.envMap.eval(coatR, coatRoughness * gEnvSpecLodScale) * coatFresnel;
#if ENV_SPEC_OCCLUSION
#if SKY_LIGHTING_MODE == 2
                coatEnv *= envReflectionVisibility(sd, coatR, coatNoV, coatRoughness, skyVis, positionError);
#else
                coatEnv *= envReflectionVisibility(sd, coatR, coatRoughness, positionError);
#endif
#endif
#if SKY_LIGHTING_MODE == 1
                coatEnv *= gScene.materials.computeMaterialSpecularAO(coatNoV, materialAO, coatRoughness);
#endif
            }
#endif
            const float attenuation = 1.f - coatWeight * coatFresnel;
            diffuse *= attenuation;
            specular = specular * attenuation + coatWeight * (coatSpecular + coatEnv);
        }
        if (hasSheen)
        {
            const float sheenLayer = saturate(1.f - max(sheenWeight.r, max(sheenWeight.g, sheenWeight.b)));
            diffuse = diffuse * sheenLayer + sheenLight;
            specular *= sheenLayer;
        }
    }

    return float4(diffuse + specular + other, alpha);
}

float4 psMain(PullVSOut pIn) : SV_Target0
{
    return shadeAlphaBlend(pIn, ddx(pIn.texC), ddy(pIn.texC), 0u);
}

float4 psBack(PullVSOut pIn) : SV_Target0
{
    return shadeAlphaBlend(pIn, ddx(pIn.texC), ddy(pIn.texC), 1u);
}

float4 psFront(PullVSOut pIn) : SV_Target0
{
    return shadeAlphaBlend(pIn, ddx(pIn.texC), ddy(pIn.texC), 2u);
}
