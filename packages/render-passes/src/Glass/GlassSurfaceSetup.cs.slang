#if GLASS_EMPTY
RWStructuredBuffer<uint4> gSurfaces;
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    gSurfaces[(id.y * 64u + id.x) * 7u] = uint4(0u);
}
#else
// GlassSurfaceSetup decodes the front interface once per glass pixel.
#include "Scene/SceneDefines.slangh"
import Scene.Shading;
static const uint kThicknessFromMaterial = 0;
static const uint kThicknessThin = 1;
cbuffer CB
{
    uint2 gTileOrigin;
    uint2 gFrameDim;
    uint gThicknessModel;
    float gThickness;
    float gStrength;
};
Texture2D<PackedHitInfo> gVBuffer;
RWStructuredBuffer<uint4> gSurfaces;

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
    if (!(float(data.specularTransmission) * gStrength > 0.f)) return false;

    const VertexData v = gScene.getVertexData(triangleHit);
    let lod = ExplicitLodTextureSampler(0.f);
    SamplerState s = gScene.materials.getTextureSampler(header.getDefaultTextureSamplerID());
    // Per texel (A2c): a transmissionTexture's opaque texels are not glass; without one this is the constant.
    const float weight = gScene.materials.getSpecularTransmission(data, s, v.texC, v.getTexC1(), lod) * gStrength;
    if (!(weight > 0.f)) return false;
    const float3 viewDir = normalize(gScene.camera.getPosition() - v.posW);
    const ShadingData sd = gScene.materials.prepareShadingData(v, materialID, viewDir);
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
    glass.emission = properties.emission;
    glass.faceNormal = dot(sd.faceN, viewDir) >= 0.f ? sd.faceN : -sd.faceN;
    glass.thin = gThicknessModel == kThicknessThin || (gThicknessModel == kThicknessFromMaterial && header.isThinSurface());
    glass.body = gThicknessModel == kThicknessFromMaterial && !glass.thin;
    // Per slot (A3) + shader-constant factor (A199): the transmission colour is the base colour.
    glass.transmissionColor = gScene.materials.getTransmissionColor(data, s, v.texC, v.getTexC1(), lod);
    glass.absorption = float3(data.volumeAbsorption);
#ifdef SCENE_HAS_DISPERSION
    glass.dispersion = gScene.materials.getDispersionExtension(data);
#else
    glass.dispersion = 0.f;
#endif
    return true;
#else
    return false;
#endif
}

// Seven 16-byte lanes per tile pixel. The flags word is zero for inactive slots.
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint2 pixel = gTileOrigin + id.xy;
    const uint slot = (id.y * 64u + id.x) * 7u;
    GlassSurface glass = {};
    bool active = false;
    if (all(pixel < gFrameDim)) active = loadGlassSurface(HitInfo(gVBuffer[pixel]), glass);
    const uint flags = active ? (1u | (uint(glass.thin) << 1) | (uint(glass.body) << 2)) : 0u;
    gSurfaces[slot] = uint4(asuint(glass.posW), flags);
    gSurfaces[slot+1] = asuint(float4(glass.normal, glass.eta));
    gSurfaces[slot+2] = asuint(float4(glass.faceNormal, glass.weight));
    gSurfaces[slot+3] = asuint(float4(glass.viewDir, glass.roughness));
    gSurfaces[slot+4] = asuint(float4(glass.transmissionColor, gThickness));
    gSurfaces[slot+5] = asuint(float4(glass.emission, glass.dispersion));
    gSurfaces[slot+6] = asuint(float4(glass.absorption, 0.f));
}
#endif
