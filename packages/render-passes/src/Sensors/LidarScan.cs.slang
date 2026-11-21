/**
 * LidarScan: one spinning-LiDAR sweep as scene ray casts (see LidarScan.ts and LidarScanModel.ts).
 *
 * One thread per beam (ring = row, column): a closest-hit ray from the sensor through the scene's software BVH
 * (SceneRayQuery, the same traversal as DeferredLighting's ray-traced shadows and RainLayer's sky occlusion; alpha-tested
 * geometry is see-through where its alpha test discards). A beam returns when it hits geometry at a distance in
 * [gMinRange, gMaxRange] and survives dropout; its range then gets Gaussian noise.
 *
 * Outputs per beam:
 *   gRange     : measured range (world units along the beam), kNoReturn where there is no return;
 *   gIntensity : |cos incidence| (x material reflectance in CosineAlbedo), kNoReturn where there is no return;
 *   gPoints    : LidarPoint at index ring * columns + column (dense: beams without a return have returned = 0).
 * Every thread writes only its own beam, and the noise is a stateless hash of (sweep seed, beam index), so the result
 * does not depend on thread order or on earlier frames.
 *
 * Original implementation under the project's licence. Box-Muller transform: G. E. P. Box and M. E. Muller, "A Note on
 * the Generation of Random Normal Deviates", Ann. Math. Statist. 29(2), 1958.
 */
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.Shading;
import Scene.RaytracingInline;
import Utils.Color.ColorHelpers;
import WebFalcor.SeededNoise;

// Mirror LidarIntensityModel and LidarPointFrame in LidarScanModel.ts.
static const uint kIntensityCosine = 0;
static const uint kIntensityCosineAlbedo = 1;
static const uint kPointFrameSensor = 0;
static const uint kPointFrameWorld = 1;

// seededUniform streams per beam; the per-sweep seed comes from stream 0x5eed on the host (LidarScanModel.ts).
static const uint kDropoutStream = 1u;
static const uint kNoiseRadiusStream = 2u;
static const uint kNoiseAngleStream = 3u;

// Range and intensity written for beams without a return (a miss, out of range or dropped). Zero is never a valid
// range (returns start at gMinRange >= 0 and a hit at distance 0 is the sensor inside geometry), and it is the usual
// "no return" value in range-image datasets.
static const float kNoReturn = 0.f;

/** One beam of the sweep in the point buffer (32 bytes; layout documented in docs/lidar-scan.md). */
struct LidarPoint
{
    float3 position;   ///< sensor or world frame (gPointFrame); 0 without a return
    float intensity;   ///< as in gIntensity
    uint ring;         ///< row of the range image (0 = first entry of the elevation table)
    uint column;       ///< column of the range image (0 = azimuthMax side)
    uint returned;     ///< 1 = valid return, 0 = miss, out of range or dropped
    uint reserved;     ///< 0; keeps the stride at 32 bytes
};

cbuffer CB
{
    float3 gSensorPosition;   ///< world space
    uint gChannels;
    float3 gSensorForward;    ///< world-space unit x axis of the sensor frame
    uint gColumns;
    float3 gSensorLeft;       ///< world-space unit y axis
    float gMinRange;
    float3 gSensorUp;         ///< world-space unit z axis
    float gMaxRange;
    float gDropoutProbability;
    float gRangeNoiseSigma;
    uint gSweepSeed;          ///< seededHash(seed, sweepIndex), see lidarSweepSeed
    uint gIntensityModel;
    uint gPointFrame;
};

StructuredBuffer<float2> gRingDirections;     ///< (cos, sin) of each ring's elevation
StructuredBuffer<float2> gColumnDirections;   ///< (cos, sin) of each column's azimuth
RWTexture2D<float> gRange;
RWTexture2D<float> gIntensity;
RWStructuredBuffer<LidarPoint> gPoints;

/** Standard normal sample of a beam (Box-Muller on two independent seeded uniforms). */
float standardNormal(uint beam)
{
    // seededUniform is in [0, 1 - 2^-24], so 1 - u is in [2^-24, 1] and the logarithm stays finite.
    const float radius = sqrt(-2.f * log(1.f - seededUniform(gSweepSeed, beam, kNoiseRadiusStream)));
    return radius * cos(M_2PI * seededUniform(gSweepSeed, beam, kNoiseAngleStream));
}

/** Reflectance proxy at a triangle hit: the luminance of the material's diffuse reflection albedo. */
float diffuseReflectance(const TriangleHit hit, const VertexData vertex, const float3 beamDirection)
{
    const uint materialID = gScene.getMaterialID(hit.instanceID);
    const ShadingData shading = gScene.materials.prepareShadingData(vertex, materialID, -beamDirection);
    // Level 0: the beam footprint is tiny compared with a texel at any practical range, as for a primary ray.
    let lod = ExplicitLodTextureSampler(0.f);
    let material = gScene.materials.getMaterialInstance(shading, lod);
    return luminance(material.getProperties(shading).diffuseReflectionAlbedo);
}

/**
 * Intensity of a return: |cos incidence| against the geometric face normal (either side, so single-sided quads seen
 * from behind still return), times the reflectance proxy in CosineAlbedo. Non-triangle hits (curves, SDF grids,
 * displaced triangles) have no face normal or material lookup here and get intensity 0 (documented limit).
 */
float returnIntensity(const HitInfo hit, const float3 beamDirection)
{
    if (hit.getType() != HitType::Triangle) return 0.f;
    const TriangleHit triangleHit = hit.getTriangleHit();
    const VertexData vertex = gScene.getVertexData(triangleHit);
    const float cosIncidence = abs(dot(vertex.faceNormalW, beamDirection));
    if (gIntensityModel == kIntensityCosine) return cosIncidence;
    return cosIncidence * diffuseReflectance(triangleHit, vertex, beamDirection);
}

[numthreads(16, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint column = threadId.x;
    const uint ring = threadId.y;
    if (column >= gColumns || ring >= gChannels) return;
    const uint beam = ring * gColumns + column;

    const float2 elevation = gRingDirections[ring];
    const float2 azimuth = gColumnDirections[column];
    const float3 sensorDirection = float3(elevation.x * azimuth.x, elevation.x * azimuth.y, elevation.y);
    const float3 worldDirection = sensorDirection.x * gSensorForward + sensorDirection.y * gSensorLeft + sensorDirection.z * gSensorUp;

    SceneRayQuery<1> query;
    float hitDistance;
    const HitInfo hit = query.traceRay(Ray(gSensorPosition, worldDirection, 0.f, gMaxRange), hitDistance, RAY_FLAG_NONE, 0xff);

    // Dropout is drawn for every beam, not only for hits, so a beam's draw does not depend on the geometry.
    const bool dropped = seededUniform(gSweepSeed, beam, kDropoutStream) < gDropoutProbability;
    const bool returned = hit.isValid() && hitDistance >= gMinRange && !dropped;

    float range = kNoReturn;
    float intensity = kNoReturn;
    float3 position = float3(0.f);
    if (returned)
    {
        range = hitDistance;
        // Zero sigma skips the noise entirely, so a noiseless sweep is the exact ray-cast distance.
        if (gRangeNoiseSigma > 0.f) range = max(range + gRangeNoiseSigma * standardNormal(beam), 0.f);
        intensity = returnIntensity(hit, worldDirection);
        position = gPointFrame == kPointFrameWorld ? gSensorPosition + worldDirection * range : sensorDirection * range;
    }

    gRange[uint2(column, ring)] = range;
    gIntensity[uint2(column, ring)] = intensity;
    LidarPoint point;
    point.position = position;
    point.intensity = intensity;
    point.ring = ring;
    point.column = column;
    point.returned = returned ? 1u : 0u;
    point.reserved = 0u;
    gPoints[beam] = point;
}
