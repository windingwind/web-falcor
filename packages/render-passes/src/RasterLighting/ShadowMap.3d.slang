/**
 * WebFalcor raster shadow map (directional light, cascaded).
 * Draws the scene once per cascade into one R32Float atlas (cascades side by side,
 * selected by the viewport). Stores the orthographic light-space depth in [0,1];
 * the lighting pass does the depth comparison and PCF filtering (no comparison
 * sampler / depth-texture binding needed, which keeps the WGSL bindings simple).
 * INSTANCE_CLIP (host define, only while a clip buffer is bound): clipped fragments of clipped instances are discarded
 * (InstanceClip.slangh; dither mode at the shadow-map texel), so clipped geometry casts no shadow.
 */
#include "Scene/VertexAttrib.slangh"

import Scene.Raster;

#ifdef INSTANCE_CLIP
#include "RenderPasses/RasterLighting/InstanceClip.slangh"
#endif

cbuffer PerCascadeCB
{
    float4x4 gLightViewProj; ///< World -> light clip space of the current cascade (row-major host matrix).
};

struct ShadowVSOut
{
    float2 texC : TEXCRD;
#if SCENE_HAS_UV1
    float2 texC1 : TEXCRD1; ///< WebFalcor: TEXCOORD_1 for alpha-tested texture slots.
#endif
    nointerpolation uint materialID : MATERIAL_ID;
#ifdef INSTANCE_CLIP
    nointerpolation uint instanceIdx : INSTANCE_IDX;
    float3 posObj : POSOBJ;
#endif
    float4 posH : SV_POSITION;
};

ShadowVSOut vsMain(VSIn vIn)
{
    ShadowVSOut vOut;
    GeometryInstanceID instanceID;
    instanceID.index = vIn.instanceID;
    const float4x4 worldMat = gScene.getWorldMatrix(instanceID);
    const float3 posW = mul(worldMat, float4(vIn.pos, 1.f)).xyz;
    vOut.posH = mul(gLightViewProj, float4(posW, 1.f));
    vOut.texC = vIn.texC;
#if SCENE_HAS_UV1
    vOut.texC1 = gScene.getTexCrd1(vIn.vertexID, vIn.texC);
#endif
    vOut.materialID = gScene.getMaterialID(instanceID);
#ifdef INSTANCE_CLIP
    vOut.instanceIdx = vIn.instanceID;
    vOut.posObj = vIn.pos;
#endif
    return vOut;
}

float psMain(ShadowVSOut vsOut) : SV_Target0
{
#ifdef INSTANCE_CLIP
    if (isInstanceClipped(vsOut.instanceIdx, int2(vsOut.posH.xy), vsOut.posObj))
        discard;
#endif
#if USE_ALPHA_TEST
    VertexData v = {};
    v.texC = vsOut.texC;
#if SCENE_HAS_UV1
    v.texC1 = vsOut.texC1;
#endif
    let lod = ExplicitLodTextureSampler(0.f);
    if (gScene.materials.alphaTest(v, vsOut.materialID, lod))
        discard;
#endif
    return vsOut.posH.z; // orthographic: w == 1
}
