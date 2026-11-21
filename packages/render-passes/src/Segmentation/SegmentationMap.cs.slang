/**
 * SegmentationMap kernel (see SegmentationMap.ts and docs/segmentation-map.md): decodes each V-buffer hit into exact
 * integer IDs and, optionally, a palette visualisation. The encoding mirrors SegmentationIds.ts:
 *  - gInstanceId : geometry instance ID + 1;
 *  - gMaterialId : material ID + 1 (the instance's material);
 *  - gClassId    : gMaterialClasses[material ID], or kUnlabelledClass past the end of the list (optional output);
 *  - background (no hit, or a hit without a geometry instance, i.e. a volume) is 0 in every ID output and transparent
 *    black in gVisualization.
 */
#include "Scene/SceneDefines.slangh"

import Scene.Scene;
import Scene.HitInfo;
import Utils.Math.HashUtils;

#ifndef SEGMENTATION_HAS_CLASS
#error "SegmentationMap.cs.slang: SEGMENTATION_HAS_CLASS must be defined"
#endif
#ifndef SEGMENTATION_HAS_VISUALIZATION
#error "SegmentationMap.cs.slang: SEGMENTATION_HAS_VISUALIZATION must be defined"
#endif

// Visualised ID. Values mirror SegmentationVisualize in SegmentationIds.ts.
static const uint kVisualizeInstance = 0;
static const uint kVisualizeMaterial = 1;
static const uint kVisualizeClass = 2;

/** Encoded background. Mirrors kBackgroundId. */
static const uint kBackgroundId = 0;
/** Class of materials without an entry in gMaterialClasses. Mirrors kUnlabelledClass. */
static const uint kUnlabelledClass = 0xffffffffu;
/** Palette channels span [kMinPaletteLevel, 255], away from background black. Mirrors paletteColour(). */
static const uint kMinPaletteLevel = 64;
static const uint kPaletteLevelCount = 192;
static const float kUnormScale = 255.f;

cbuffer SegmentationMapCB
{
    uint2 gFrameDim;          ///< Pixels to decode (the size of the V-buffer and every output).
    uint gMaterialClassCount; ///< Entries in gMaterialClasses (the buffer holds at least one).
    uint gVisualize;          ///< SegmentationVisualize.
    uint gSeedHash;           ///< jenkinsHash(paletteSeed), hashed once on the CPU.
};

Texture2D<PackedHitInfo> gVBuffer;
StructuredBuffer<uint> gMaterialClasses;

RWTexture2D<uint> gInstanceId;
RWTexture2D<uint> gMaterialId;
#if SEGMENTATION_HAS_CLASS
RWTexture2D<uint> gClassId;
#endif
#if SEGMENTATION_HAS_VISUALIZATION
RWTexture2D<float4> gVisualization;
#endif

/** The encoded IDs of one pixel. */
struct SegmentIds
{
    uint instanceId;
    uint materialId;
    uint classId;
};

/** True for hit types that carry a geometry instance (every type except volumes); None is excluded by isValid(). */
bool hasGeometryInstance(const HitInfo hit)
{
    return hit.isValid() && hit.getType() != HitType::Volume;
}

/** Mirrors classOfMaterial() in SegmentationIds.ts. */
uint classOfMaterial(const uint materialIndex)
{
    return materialIndex < gMaterialClassCount ? gMaterialClasses[materialIndex] : kUnlabelledClass;
}

SegmentIds decodeIds(const uint2 pixel)
{
    SegmentIds ids;
    ids.instanceId = kBackgroundId;
    ids.materialId = kBackgroundId;
    ids.classId = kBackgroundId;
    const HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hasGeometryInstance(hit)) return ids;
    const GeometryInstanceID instance = hit.getInstanceID();
    const uint materialIndex = gScene.getMaterialID(instance);
    // Scene index + 1, so that 0 stays free for background.
    ids.instanceId = instance.index + 1;
    ids.materialId = materialIndex + 1;
    ids.classId = classOfMaterial(materialIndex);
    return ids;
}

#if SEGMENTATION_HAS_VISUALIZATION
/** Mirrors paletteColour() in SegmentationIds.ts; k / 255 stores exactly k in an 8-bit unorm channel. */
float4 paletteColour(const uint encodedId)
{
    if (encodedId == kBackgroundId) return float4(0.f);
    const uint hash = jenkinsHash(encodedId ^ gSeedHash);
    const uint3 bytes = uint3(hash & 0xffu, (hash >> 8) & 0xffu, (hash >> 16) & 0xffu);
    const uint3 levels = kMinPaletteLevel + ((bytes * kPaletteLevelCount) >> 8);
    return float4(float3(levels) / kUnormScale, 1.f);
}

uint visualizedId(const SegmentIds ids)
{
    if (gVisualize == kVisualizeMaterial) return ids.materialId;
    if (gVisualize == kVisualizeClass) return ids.classId;
    return ids.instanceId; // kVisualizeInstance
}
#endif

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const SegmentIds ids = decodeIds(pixel);
    gInstanceId[pixel] = ids.instanceId;
    gMaterialId[pixel] = ids.materialId;
#if SEGMENTATION_HAS_CLASS
    gClassId[pixel] = ids.classId;
#endif
#if SEGMENTATION_HAS_VISUALIZATION
    gVisualization[pixel] = paletteColour(visualizedId(ids));
#endif
}
