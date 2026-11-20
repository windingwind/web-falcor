/**
 * CharacterStyleMask (see CharacterStyleMask.ts): the character style record of the visible surface, per pixel.
 *  gStyle        : r = part (kCharacterPart*), g = outline width multiplier, b = head index + 1 (0 = no head),
 *                  a = 1 on geometry; background pixels are 0.
 *  gHair         : r = hair strand axis (kHairStrandAxis*), g = hair shift, a = 1 on hair; 0 elsewhere.
 *  gOutlineColor : rgb = outline colour, a = 1 on geometry; background pixels are 0.
 * The head index is stored + 1 so a cleared target and a pixel without head binding read the same.
 */
#include "Scene/SceneDefines.slangh"

import Scene.Scene;
import Scene.HitInfo;
import RenderPasses.Stylize.CharacterStyle;

cbuffer CB
{
    uint2 gFrameDim;
    uint gStyleCount;   ///< Records in gStyles (the scene's material count when the bindings were resolved).
};

Texture2D<PackedHitInfo> gVBuffer;
StructuredBuffer<CharacterMaterialStyle> gStyles;

RWTexture2D<float4> gStyle;
RWTexture2D<float4> gHair;
RWTexture2D<float4> gOutlineColor;

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint2 pixel = tid.xy;
    if (any(pixel >= gFrameDim)) return;

    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid() || hit.getType() != HitType::Triangle)
    {
        gStyle[pixel] = float4(0.f);
        gHair[pixel] = float4(0.f);
        gOutlineColor[pixel] = float4(0.f);
        return;
    }

    const GeometryInstanceData instance = gScene.getGeometryInstance(hit.getTriangleHit().instanceID);
    const CharacterMaterialStyle style = loadCharacterStyle(gStyles, gStyleCount, instance.materialID);
    const float headPlusOne = style.head == kNoHead ? 0.f : float(style.head + 1);
    gStyle[pixel] = float4(float(style.part), style.outlineWidth, headPlusOne, 1.f);
    const bool isHair = style.part == kCharacterPartHair;
    gHair[pixel] = isHair ? float4(float(style.hairStrandAxis), style.hairShift, 0.f, 1.f) : float4(0.f);
    gOutlineColor[pixel] = float4(style.outlineColor, 1.f);
}
