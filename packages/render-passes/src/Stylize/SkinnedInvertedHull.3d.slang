/**
 * SkinnedInvertedHull (see SkinnedInvertedHull.ts): the classic inverted-hull outline. The scene meshes are drawn again
 * with front faces culled and every vertex pushed out along its normal, in the outline colour of its material; the
 * back faces of this shell that lie in front of the scene depth form the silhouette and the inner contour lines.
 *
 * Skinned and morphed meshes are posed into the scene vertex buffer by Scene.animate, so the shell follows the pose.
 * Per material (CharacterStyle.slang, indexed by the draw's material id): the outline width multiplier and colour;
 * gHullMaterials says whether the material gets a shell at all (the host folds in the unbound-material switch).
 *
 * Offset in world units at view depth z (mirrors hullWorldOffset() in SkinnedInvertedHull.ts):
 *   offset = min(width * multiplier * Pref * (z * Pz / Pref)^compensation, maxWorldOffset)
 * with Pz = 2 tan(fovY / 2) / viewport height (world size of one pixel per unit depth) and Pref the world size of one
 * pixel at the reference distance and reference FOV. compensation 1 keeps the width in pixels constant, 0 keeps it
 * constant in world units.
 *
 * Depth: the host copies the scene depth into the shell's depth buffer, so the fixed-function test (Less, write) keeps
 * the shell behind visible surfaces and resolves overlapping shells. The depth bias moves every shell vertex away from
 * the camera along its view ray, which changes its depth but not its screen position, so the line width is unaffected
 * while the shell loses ties with the surface it surrounds.
 */
#include "Scene/VertexAttrib.slangh"

import Scene.Raster;
import RenderPasses.Stylize.CharacterStyle;

/** gHullMaterials value of a material that gets a shell. Mirrors kHullSelected in SkinnedInvertedHull.ts. */
static const uint kHullSelected = 1;

/**
 * Clip position of the vertices of materials without a shell: behind the near plane (z < 0), so every triangle made of
 * such vertices is clipped away before rasterisation.
 */
static const float4 kCulledPosition = float4(0.f, 0.f, -1.f, 1.f);

cbuffer HullCB
{
    float3 gCameraPosition;     ///< World-space eye position.
    float gBaseWidth;           ///< Outline width in pixels at the reference.
    float3 gCameraForward;      ///< Unit view direction; view depth is measured along it.
    float gPixelSizePerDepth;   ///< 2 tan(fovY / 2) / viewport height.
    float gReferencePixelSize;  ///< World size of one pixel at the reference distance and FOV.
    float gCompensation;        ///< Exponent in [0, 1]: 1 = screen-space width, 0 = world-space width.
    float gMaxWorldOffset;      ///< Upper bound of the offset in world units.
    float gDepthBias;           ///< Relative push along the view ray (0.002 = 0.2 % of the distance).
    float gNearPlane;           ///< View depths below the near plane use the near plane (vertices behind the eye).
    uint gStyleCount;           ///< Records in gStyles and gHullMaterials.
};

StructuredBuffer<CharacterMaterialStyle> gStyles;
StructuredBuffer<uint> gHullMaterials;

struct HullVSOut
{
    float2 texC : TEXCRD;
#if SCENE_HAS_UV1
    float2 texC1 : TEXCRD1; ///< WebFalcor: TEXCOORD_1 for alpha-tested texture slots.
#endif
    nointerpolation float3 outlineColor : OUTLINE_COLOR;
    nointerpolation uint materialID : MATERIAL_ID;
    float4 posH : SV_POSITION;
};

/** Shell offset in world units of a vertex at view depth `viewDepth`; see the file comment. */
float hullWorldOffset(float viewDepth, float widthMultiplier)
{
    const float pixelSize = max(viewDepth, gNearPlane) * gPixelSizePerDepth;
    // The end points avoid pow(): ScreenSpace is exactly the pixel size and WorldSpace exactly the reference size.
    float scaledPixelSize;
    if (gCompensation >= 1.f)
        scaledPixelSize = pixelSize;
    else if (gCompensation <= 0.f)
        scaledPixelSize = gReferencePixelSize;
    else
        scaledPixelSize = gReferencePixelSize * pow(pixelSize / gReferencePixelSize, gCompensation);
    return min(gBaseWidth * widthMultiplier * scaledPixelSize, gMaxWorldOffset);
}

HullVSOut vsMain(VSIn vIn)
{
    HullVSOut vOut;
    GeometryInstanceID instanceID;
    instanceID.index = vIn.instanceID;
    const uint materialID = gScene.getMaterialID(instanceID);
    const CharacterMaterialStyle style = loadCharacterStyle(gStyles, gStyleCount, materialID);
    vOut.texC = vIn.texC;
#if SCENE_HAS_UV1
    vOut.texC1 = gScene.getTexCrd1(vIn.vertexID, vIn.texC);
#endif
    vOut.outlineColor = style.outlineColor;
    vOut.materialID = materialID;

    const bool selected = materialID < gStyleCount && gHullMaterials[materialID] == kHullSelected;
    if (!selected || style.outlineWidth <= 0.f)
    {
        vOut.posH = kCulledPosition;
        return vOut;
    }

    const float3 posW = mul(gScene.getWorldMatrix(instanceID), float4(vIn.pos, 1.f)).xyz;
    const float3 normalW = normalize(mul(gScene.getInverseTransposeWorldMatrix(instanceID), vIn.unpack().normal));
    const float viewDepth = dot(posW - gCameraPosition, gCameraForward);
    const float3 shellW = posW + normalW * hullWorldOffset(viewDepth, style.outlineWidth);
    const float3 biasedW = gCameraPosition + (shellW - gCameraPosition) * (1.f + gDepthBias);
    vOut.posH = mul(gScene.camera.getViewProj(), float4(biasedW, 1.f));
    return vOut;
}

float4 psMain(HullVSOut vsOut) : SV_Target0
{
#if USE_ALPHA_TEST
    // Cut-out materials (hair cards, lace) keep their holes in the shell too.
    VertexData v = {};
    v.texC = vsOut.texC;
#if SCENE_HAS_UV1
    v.texC1 = vsOut.texC1;
#endif
    let lod = ExplicitLodTextureSampler(0.f);
    if (gScene.materials.alphaTest(v, vsOut.materialID, lod))
        discard;
#endif
    return float4(vsOut.outlineColor, 1.f);
}
