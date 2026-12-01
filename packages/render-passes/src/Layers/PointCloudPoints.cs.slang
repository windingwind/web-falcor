/**
 * PointCloudLayer, step 1 (see PointCloudLayer.ts and PointCloudModel.ts): evaluates every point of the cloud for the
 * current frame. One thread per point:
 *  - its anchor (instance, triangle, barycentrics; sampled once on the host) is evaluated on the scene's current vertex
 *    buffer and world matrix, so the point follows rigid animation and the CPU-skinned vertices that Scene.animate
 *    writes into the vertex buffer;
 *  - its colour is the material's diffuse albedo (the base colour, stored as emission, for an unlit material), or the unshadowed direct light of the analytic lights through the
 *    material BSDF plus emission (as DeferredLighting with shadows off and no env light);
 *  - points whose material alpha test discards them (cut-out leaves, lace) are marked hidden;
 *  - fragmenting points drift by a closed-form function of the explicit time (pointDrift, mirrored in
 *    PointCloudModel.ts).
 * Every thread writes only its own record and reads no other point, so the result does not depend on thread order.
 *
 * Original implementation under the project's licence; the drift uses the H09 seeded noise (WebFalcor.SeededNoise).
 */
#include "Scene/SceneDefines.slangh"

import Scene.Shading;
import Rendering.Lights.LightHelpers;
import Utils.Sampling.SampleGenerator;
import WebFalcor.SeededNoise;

// Mirror PointColorSource in PointCloudModel.ts.
static const uint kColorSourceAlbedo = 0;
static const uint kColorSourceShaded = 1;

// H09 streams of the drift, addressed by the global seed and the point index; mirror kPoint*Stream in PointCloudModel.ts.
static const uint kPointSeedStream = 6u;
static const uint kPointPhaseStream = 7u;
static const uint kPointSelectStream = 8u;

// PointRecord.flags bit of a point that is drawn (cleared where the material's alpha test discards the point).
static const uint kPointVisible = 1u;

/** Where a point sits on the surface (16 bytes; packAnchors in PointCloudModel.ts). */
struct PointAnchor
{
    uint instance;        ///< geometry instance index
    uint triangle;        ///< triangle index within the instance's mesh
    float2 barycentrics;  ///< weights of the triangle's second and third vertex
};

/** One evaluated point (32 bytes; read by PointCloudSplat.3d.slang, layout in docs/point-cloud-layer.md). */
struct PointRecord
{
    float3 position;      ///< world space, drift included
    uint id;              ///< 1 + point index (0 is reserved for the background)
    float3 color;         ///< linear RGB
    uint flags;           ///< kPointVisible
};

cbuffer CB
{
    float3 gCameraPosition;   ///< world-space eye position (view direction of the shaded colour)
    uint gPointCount;
    uint gColorSource;        ///< kColorSource*
    uint gSeed;
    float gFragmentation;     ///< peak drift per axis in world units; 0 = no drift
    float gFragmentShare;     ///< share of drifting points in [0, 1]
    float gNoiseTime;         ///< time * fragmentFrequency, rounded to float32 on the host
};

StructuredBuffer<PointAnchor> gAnchors;
RWStructuredBuffer<PointRecord> gPoints;

/** Drift of a point at gNoiseTime; mirrors pointDrift() in PointCloudModel.ts. */
float3 pointDrift(uint pointIndex)
{
    if (gFragmentation == 0.f) return float3(0.f);
    if (!(seededUniform(gSeed, pointIndex, kPointSelectStream) < gFragmentShare)) return float3(0.f);
    const uint pointSeed = seededHash(gSeed, pointIndex, kPointSeedStream);
    // A per-point phase keeps the lattice crossings of the noise (where its speed is zero) from being simultaneous.
    const float position = gNoiseTime + seededUniform(gSeed, pointIndex, kPointPhaseStream);
    float3 drift;
    [unroll]
    for (uint axis = 0; axis < 3; axis++)
        drift[axis] = gFragmentation * (2.f * seededValueNoise1D(position, pointSeed, axis) - 1.f);
    return drift;
}

/** Colour of the surface at the point, seen from the camera. */
float3 surfaceColor(const VertexData vertex, const uint materialID, const uint pointIndex)
{
    // glTF KHR_materials_unlit (the importer's unlit flag): the base colour is stored as emission over a lobe-less BSDF,
    // so the albedo is black (cause of the stack/6 black points: 195f57ea). An Albedo point shows the base colour, from
    // either side: the emission is evaluated as seen from the front face (only front faces of single-sided ones emit).
    if (gColorSource == kColorSourceAlbedo && gScene.materials.getMaterialHeader(materialID).isUnlit())
    {
        const ShadingData front = gScene.materials.prepareShadingData(vertex, materialID, vertex.faceNormalW);
        return gScene.materials.getMaterialInstance(front, ExplicitLodTextureSampler(0.f)).getProperties(front).emission;
    }
    const ShadingData shading = gScene.materials.prepareShadingData(vertex, materialID, normalize(gCameraPosition - vertex.posW));
    // Level 0: a point samples the texture where it sits, like a primary hit.
    let lod = ExplicitLodTextureSampler(0.f);
    let material = gScene.materials.getMaterialInstance(shading, lod);
    const BSDFProperties properties = material.getProperties(shading);
    if (gColorSource == kColorSourceAlbedo) return properties.diffuseReflectionAlbedo;

    float3 color = properties.emission;
#if USE_ANALYTIC_LIGHTS
    // The uniform generator is never advanced: eval() of the scene materials draws no random numbers.
    SampleGenerator sampleGenerator = SampleGenerator(uint2(pointIndex, 0), 0);
    const uint lightCount = gScene.getLightCount();
    for (uint lightIndex = 0; lightIndex < lightCount; lightIndex++)
    {
        AnalyticLightSample lightSample;
        if (!evalLightApproximate(shading.posW, gScene.getLight(lightIndex), lightSample)) continue;
        color += material.eval(shading, lightSample.dir, sampleGenerator) * lightSample.Li;
    }
#endif
    return color;
}

[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint pointIndex = threadId.x;
    if (pointIndex >= gPointCount) return;

    const PointAnchor anchor = gAnchors[pointIndex];
    GeometryInstanceID instanceID;
    instanceID.index = anchor.instance;
    const float3 barycentrics = float3(1.f - anchor.barycentrics.x - anchor.barycentrics.y, anchor.barycentrics);
    const VertexData vertex = gScene.getVertexData(instanceID, anchor.triangle, barycentrics);
    const uint materialID = gScene.getMaterialID(instanceID);

    let lod = ExplicitLodTextureSampler(0.f);
    const bool visible = !gScene.materials.alphaTest(vertex, materialID, lod);

    PointRecord record;
    record.position = vertex.posW + pointDrift(pointIndex);
    record.id = pointIndex + 1u;
    record.color = visible ? surfaceColor(vertex, materialID, pointIndex) : float3(0.f);
    record.flags = visible ? kPointVisible : 0u;
    gPoints[pointIndex] = record;
}
