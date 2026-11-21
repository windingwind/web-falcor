/**
 * Caustics photon kernel: one thread per photon of the emission grid (see Caustics.ts; CausticsOptics.ts is the CPU
 * model of the emission, the fixed-point flux and the water refraction).
 *
 * Per photon:
 *  1. emit : aim point = emission tile centre + H09 seeded jitter on the receiver plane; the photon starts
 *            gEmissionDistance before it along the light direction (outside the scene bounds) with throughput 1;
 *  2. trace: closest hit through the scene's software BVH (SceneRayQuery, as LidarScan and DeferredLighting's
 *            ray-traced shadows), compared with the analytic WaterSurface (WaterWaves.slang, explicit time);
 *            - water first: refract at the Gerstner normal, keep the Fresnel-transmitted share; below the water the
 *              path is absorbed by the water's Beer-Lambert coefficients;
 *            - a StandardMaterial with specularTransmission > 0: refract at the interpolated vertex normal (total
 *              internal reflection reflects), keep (1 - Fresnel); entering also keeps specularTransmission x the
 *              transmission colour, leaving applies the material's volume absorption over the path inside;
 *            - any other surface ends the photon: when it refracted at least once and the hit lies in the receiver
 *              slab, its throughput is added to the hit's map cell (32-bit fixed point, so the sum does not depend on
 *              the order the threads arrive in);
 *  3. a photon that leaves the scene, hits a non-triangle primitive or exceeds gMaxSpecularEvents is dropped.
 *
 * Original implementation under the project's licence (photon tracing after Jensen, "Realistic Image Synthesis Using
 * Photon Mapping", 2001; interface optics after Pharr, Jakob and Humphreys, "Physically Based Rendering", 4th ed.).
 */
#include "Scene/SceneDefines.slangh"

import Scene.Shading;
import Scene.RaytracingInline;
import Utils.Geometry.GeometryHelpers;
import WebFalcor.SeededNoise;
import RenderPasses.Water.WaterWaves;
import RenderPasses.Caustics.CausticsOptics;

// Counts per unit of throughput; mirrors kFluxFixedPointScale in CausticsOptics.ts (overflow bound documented there).
static const float kFluxFixedPointScale = 1024.f;
// H09 streams of the emission jitter; mirror CausticsOptics.ts.
static const uint kJitterTangentStream = 0u;
static const uint kJitterBitangentStream = 1u;
// Fixed-point steps of the photon / wave-surface intersection, as WaterSurface's kSurfaceRefinementSteps.
static const uint kSurfaceRefinementSteps = 3;
// Far end of every photon segment: the photons start outside the scene bounds, so any finite hit is nearer.
static const float kFarDistance = 1e30f;
// Refractive index of the medium around the glass when the photon is not under water (air).
static const float kAirIor = 1.f;

cbuffer CB
{
    float3 gTangent;               ///< receiver plane frame (WaterSurface's basis for upAxis)
    uint gPhotonGrid;              ///< photons per side
    float3 gBitangent;
    uint gResolution;              ///< map cells per side
    float3 gUp;
    float gPlaneHeight;            ///< receiver plane height along gUp (the photons' aim)
    float2 gEmissionMin;           ///< planar corner of the emission rectangle
    float2 gEmissionSize;
    float2 gRegionMin;             ///< planar corner of the receiver rectangle
    float2 gRegionSize;
    float gReceiverBelow;          ///< receiver slab: [plane - below, plane + above]
    float gReceiverAbove;
    float gJitter;                 ///< share of a tile the jitter spans
    uint gSeed;
    float3 gLightDirection;        ///< unit travel direction of the light
    uint gMaxSpecularEvents;
    float gEmissionDistance;
    uint gWaterEnabled;
    float gWaterIor;
    float3 gWaterAbsorption;       ///< Beer-Lambert coefficients per world unit
    float2 gWaterCenter;           ///< planar centre of the water extent (water frame)
    float2 gWaterHalfExtent;
    WaterPlaneFrame gWaterFrame;
    WaterWaveSet gWaterWaves;
};

RWStructuredBuffer<Atomic<uint>> gFlux; ///< 3 counters per map cell (r, g, b), cell index = row * resolution + column

/** State of one photon between interfaces. */
struct Photon
{
    float3 origin;
    float3 direction;
    float3 throughput;
    uint specularEvents;
    bool underWater;
};

/**
 * Distance along the photon to the water surface, or a negative value when it does not cross the water from above
 * inside the water's extent (WaterSurface.intersectSurface with the photon as the ray).
 */
float intersectWater(const float3 origin, const float3 direction)
{
    const float rise = dot(direction, gWaterFrame.up);
    const float originHeight = dot(origin, gWaterFrame.up);
    if (rise >= 0.f || originHeight <= gWaterFrame.level) return -1.f;
    float distance = (gWaterFrame.level - originHeight) / rise;
    for (uint step = 0; step < kSurfaceRefinementSteps; step++)
    {
        const float3 position = origin + distance * direction;
        const float2 planar = float2(dot(position, gWaterFrame.tangent), dot(position, gWaterFrame.bitangent));
        distance = (gWaterFrame.level + waterWaveHeight(gWaterWaves, planar) - originHeight) / rise;
    }
    const float3 hit = origin + distance * direction;
    const float2 planar = float2(dot(hit, gWaterFrame.tangent), dot(hit, gWaterFrame.bitangent));
    if (any(abs(planar - gWaterCenter) > gWaterHalfExtent)) return -1.f;
    return distance;
}

/** Refracts the photon into the water at `hit` (the Gerstner normal faces up, towards the incoming photon). */
void enterWater(inout Photon photon, const float3 hit)
{
    const float2 planar = float2(dot(hit, gWaterFrame.tangent), dot(hit, gWaterFrame.bitangent));
    const float3 normal = evaluateWaterWaves(gWaterWaves, gWaterFrame, planar).normal;
    const float eta = kAirIor / gWaterIor;
    float3 transmitted;
    // Entering a denser medium never reflects totally; the check only guards degenerate normals.
    if (!refractDirection(photon.direction, normal, eta, transmitted)) transmitted = reflect(photon.direction, normal);
    photon.throughput *= 1.f - fresnelDielectric(-dot(photon.direction, normal), eta);
    photon.origin = hit;
    photon.direction = transmitted;
    photon.underWater = true;
    photon.specularEvents++;
}

/** True when a world point lies in the receiver slab above the receiver rectangle. */
bool inReceiver(const float3 position, out uint cell)
{
    cell = 0;
    const float2 local = float2(dot(position, gTangent), dot(position, gBitangent)) - gRegionMin;
    const float height = dot(position, gUp) - gPlaneHeight;
    if (any(local < 0.f) || any(local >= gRegionSize) || height < -gReceiverBelow || height > gReceiverAbove) return false;
    const uint2 coordinates = min(uint2(local / gRegionSize * float(gResolution)), uint2(gResolution - 1));
    cell = coordinates.y * gResolution + coordinates.x;
    return true;
}

/** Adds a photon's throughput (clamped to [0, 1], see kMaxPhotonGrid) to a map cell. */
void splat(const uint cell, const float3 throughput)
{
    const uint3 counts = uint3(saturate(throughput) * kFluxFixedPointScale + 0.5f);
    if (counts.r != 0) gFlux[3 * cell + 0].add(counts.r);
    if (counts.g != 0) gFlux[3 * cell + 1].add(counts.g);
    if (counts.b != 0) gFlux[3 * cell + 2].add(counts.b);
}

/** The photon's aim point on the receiver plane: tile centre plus the seeded jitter (CausticsOptics.photonAimPlanar). */
float3 aimPoint(const uint2 tile)
{
    const uint index = tile.y * gPhotonGrid + tile.x;
    float2 offset = float2(0.f);
    if (gJitter > 0.f)
    {
        offset = gJitter * (float2(seededUniform(gSeed, index, kJitterTangentStream), seededUniform(gSeed, index, kJitterBitangentStream)) - 0.5f);
    }
    const float2 planar = gEmissionMin + (float2(tile) + 0.5f + offset) / float(gPhotonGrid) * gEmissionSize;
    return planar.x * gTangent + planar.y * gBitangent + gPlaneHeight * gUp;
}

[numthreads(16, 16, 1)]
void tracePhotons(uint3 threadId: SV_DispatchThreadID)
{
    if (any(threadId.xy >= uint2(gPhotonGrid))) return;

    Photon photon;
    photon.direction = gLightDirection;
    photon.origin = aimPoint(threadId.xy) - gEmissionDistance * gLightDirection;
    photon.throughput = float3(1.f);
    photon.specularEvents = 0;
    photon.underWater = false;

    // Every interface is one specular event; the last pass of the loop may only end on a receiver.
    for (uint segment = 0; segment <= gMaxSpecularEvents; segment++)
    {
        SceneRayQuery<1> query;
        float hitDistance;
        const HitInfo hit = query.traceRay(Ray(photon.origin, photon.direction, 0.f, kFarDistance), hitDistance, RAY_FLAG_NONE, 0xff);
        const float waterDistance = gWaterEnabled != 0 && !photon.underWater ? intersectWater(photon.origin, photon.direction) : -1.f;
        if (waterDistance > 0.f && (!hit.isValid() || waterDistance < hitDistance))
        {
            if (photon.specularEvents >= gMaxSpecularEvents) return;
            enterWater(photon, photon.origin + waterDistance * photon.direction);
            continue;
        }
        if (!hit.isValid() || hit.getType() != HitType::Triangle) return;

        const TriangleHit triangleHit = hit.getTriangleHit();
        const VertexData vertex = gScene.getVertexData(triangleHit);
        const bool frontFacing = dot(vertex.faceNormalW, photon.direction) < 0.f;
        const uint materialID = gScene.getMaterialID(triangleHit.instanceID);
        const MaterialHeader header = gScene.materials.getMaterialHeader(materialID);
        const bool standard = header.getMaterialType() == MaterialType::Standard;
        const BasicMaterialData data = gScene.materials.getBasicMaterialData(materialID);

        const float specularTransmission = standard ? float(data.specularTransmission) : 0.f;
        // Absorption along the segment just travelled: inside glass when this hit leaves it, else in the water.
        if (!frontFacing && specularTransmission > 0.f) photon.throughput *= exp(-float3(data.volumeAbsorption) * hitDistance);
        else if (photon.underWater) photon.throughput *= exp(-gWaterAbsorption * hitDistance);

        if (!(specularTransmission > 0.f))
        {
            uint cell;
            if (photon.specularEvents > 0 && inReceiver(vertex.posW, cell)) splat(cell, photon.throughput);
            return;
        }
        if (photon.specularEvents >= gMaxSpecularEvents) return;

        // Glass interface: the outside medium is the water when the photon is under it, else air.
        const float outsideIor = photon.underWater ? gWaterIor : kAirIor;
        const float materialIor = float(header.getIoR());
        const float eta = frontFacing ? outsideIor / materialIor : materialIor / outsideIor;
        const float3 normal = dot(vertex.normalW, photon.direction) < 0.f ? vertex.normalW : -vertex.normalW;
        float3 next;
        if (refractDirection(photon.direction, normal, eta, next))
        {
            photon.throughput *= 1.f - fresnelDielectric(-dot(photon.direction, normal), eta);
            if (frontFacing) photon.throughput *= specularTransmission * float3(data.transmission);
        }
        else
        {
            next = reflect(photon.direction, normal);
        }
        // Start the next segment just off the surface on the side it continues into.
        const float3 faceNormal = dot(vertex.faceNormalW, next) >= 0.f ? vertex.faceNormalW : -vertex.faceNormalW;
        photon.origin = computeRayOrigin(vertex.posW, faceNormal);
        photon.direction = next;
        photon.specularEvents++;
    }
}
