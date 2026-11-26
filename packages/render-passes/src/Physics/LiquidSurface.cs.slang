/** Isodensity surface on a bounded regular grid. Fixed tetrahedron slots make output order independent of scheduling. */
#if SPLASHSURF
import Utils.Math.PackedFormats;
import RenderPasses.Physics.Splashsurf;
#endif

cbuffer CB
{
    uint3 gCells;
    uint gParticleCount;
    float3 gOrigin;
    float3 gCellSize;
    float gRadius;
    float gIso;
    float gFeatureNeighbours;
    float gMeshRelaxation;
    float gFeatureMinWeight;
};

struct LiquidParticle
{
    float4 position;
    float4 previous;
    float4 velocity;
};
struct SurfaceVertex
{
    float4 position; // w is 1 for an active triangle and 0 for an empty slot
    float3 previous;
    uint shading; // legacy float activity marker, or octahedral normal in smooth mode
};
StructuredBuffer<LiquidParticle> gParticles;
#if FLUID_SURFACE_DENSITY
StructuredBuffer<float2> gFluidDensity;

float2 surfaceWeights(uint index)
{
    // Reconstruct the liquid, leaving wall samples in the pressure solve.
    return rcp(gFluidDensity[index]);
}
#endif
struct FieldSample
{
    float densityNow;
    float densityBefore;
#if SPLASHSURF && !RECONSTRUCT_MESH
    float outwardX;
    float outwardY;
    float outwardZ;
#endif
};
RWStructuredBuffer<FieldSample> gField;
RWStructuredBuffer<SurfaceVertex> gSurface;

static const uint3 kCorners[8] = {
    uint3(0, 0, 0), uint3(1, 0, 0), uint3(1, 1, 0), uint3(0, 1, 0),
    uint3(0, 0, 1), uint3(1, 0, 1), uint3(1, 1, 1), uint3(0, 1, 1)
};
static const uint4 kTetrahedra[6] = {
    uint4(0, 5, 1, 6), uint4(0, 1, 2, 6), uint4(0, 2, 3, 6),
    uint4(0, 3, 7, 6), uint4(0, 7, 4, 6), uint4(0, 4, 5, 6)
};

uint3 coordinate(uint i, uint3 dims)
{
    return uint3(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y));
}

uint linearIndex(uint3 v, uint3 dims)
{
    return v.x + dims.x * (v.y + dims.y * v.z);
}

float3 worldPoint(uint3 v)
{
    return gOrigin + gCellSize * float3(v);
}

RWStructuredBuffer<uint> gSlabs;

uint slabWords() { return (gParticleCount + 31u) / 32u; }

[numthreads(64, 1, 1)]
void binSlabs(uint3 thread : SV_DispatchThreadID)
{
    const uint words = slabWords();
    if (thread.x >= (gCells.x + 1u) * words) return;
    const uint base = 32u * (thread.x % words);
    const float x = worldPoint(uint3(thread.x / words, 0, 0)).x;
    // A query rounds to the nearest plane. Pad by a half cell and small float margin
    // because the exact spherical support test is still applied by the caller.
    const float support = gRadius + 0.5f * gCellSize.x + 1e-6f * max(abs(x), 1.f);
    uint mask = 0u;
    for (uint bit = 0u; bit < 32u && base + bit < gParticleCount; ++bit)
    {
        const LiquidParticle particle = gParticles[base + bit];
        if (min(abs(x - particle.position.x), abs(x - particle.previous.x)) <= support) mask |= 1u << bit;
    }
    gSlabs[thread.x] = mask;
}

struct SlabCursor { uint base; uint word; uint mask; };

SlabCursor slabAt(float x)
{
    const uint plane = uint(clamp(round((x - gOrigin.x) / gCellSize.x), 0.f, float(gCells.x)));
    return { plane * slabWords(), 0u, 0u };
}

bool nextSlabParticle(inout SlabCursor cursor, out uint particle)
{
    while (cursor.mask == 0u && cursor.word < slabWords())
        cursor.mask = gSlabs[cursor.base + cursor.word++];
    if (cursor.mask == 0u) { particle = 0u; return false; }
    particle = 32u * (cursor.word - 1u) + uint(firstbitlow(cursor.mask));
    cursor.mask &= cursor.mask - 1u;
    return true;
}

[numthreads(64, 1, 1)]
void sampleDensity(uint3 thread : SV_DispatchThreadID)
{
    const uint3 dims = gCells + 1u;
    const uint i = thread.x;
    if (i >= dims.x * dims.y * dims.z) return;
    const float3 p = worldPoint(coordinate(i, dims));
    const float radiusSquared = gRadius * gRadius;
    FieldSample field;
    float2 density = 0.f;
#if SPLASHSURF && !RECONSTRUCT_MESH
    float3 outward = 0.f;
#endif
    SlabCursor cursor = slabAt(p.x);
    uint j;
    while (nextSlabParticle(cursor, j))
    {
        const LiquidParticle particle = gParticles[j];
        const float3 a = p - particle.position.xyz;
        const float3 b = p - particle.previous.xyz;
        const float2 distanceSquared = float2(dot(a, a), dot(b, b));
#if SPLASHSURF
#if FLUID_SURFACE_DENSITY
        const float2 weights = surfaceWeights(j);
#endif
        if (distanceSquared.x < radiusSquared)
        {
            const float distance = sqrt(distanceSquared.x);
#if FLUID_SURFACE_DENSITY
            const float weight = weights.x;
#else
            const float weight = 1.f / particle.position.w;
#endif
            const float q = (2.f * distance) / gRadius;
            density.x += weight * splashsurfCubic(q);
#if !RECONSTRUCT_MESH
            if (distance > 0.f)
                outward += ((-splashsurfCubicDerivative(q) * weight) / distance) * a;
#endif
        }
        if (distanceSquared.y < radiusSquared)
        {
            const float contribution = splashsurfCubic((2.f * sqrt(distanceSquared.y)) / gRadius);
#if FLUID_SURFACE_DENSITY
            density.y += contribution * weights.y;
#else
            density.y += contribution / particle.previous.w;
#endif
        }
#else
        const float2 q = max(1.f - distanceSquared / radiusSquared, 0.f);
        density += q * q * q;
#endif
    }
#if SPLASHSURF && !RECONSTRUCT_MESH
    field.outwardX = outward.x;
    field.outwardY = outward.y;
    field.outwardZ = outward.z;
#endif
    field.densityNow = density.x - gIso;
    field.densityBefore = density.y - gIso;
    gField[i] = field;
}

float edgeWeight(float densityA, float densityB)
{
    return saturate(densityA / (densityA - densityB));
}

void writeTriangle(uint base, uint3 order, float3 points[4], float3 previous[4], uint shading[4], float3 outward)
{
    if (dot(cross(points[order.y] - points[order.x], points[order.z] - points[order.x]), outward) < 0.f)
        order = order.xzy;
    for (uint i = 0u; i < 3u; ++i)
    {
        SurfaceVertex v;
        v.position = float4(points[order[i]], 1.f);
        v.previous = previous[order[i]];
        v.shading = shading[order[i]];
        gSurface[base + i] = v;
    }
}

void clearTriangle(uint base, float3 point)
{
    SurfaceVertex vertex;
    vertex.position = float4(point, 0.f);
    vertex.previous = point;
    vertex.shading = 0u;
    for (uint i = 0u; i < 3u; ++i) gSurface[base + i] = vertex;
}

[numthreads(64, 1, 1)]
void extract(uint3 thread : SV_DispatchThreadID)
{
    const uint tet = thread.x;
    if (tet >= gCells.x * gCells.y * gCells.z * 6u) return;
    const uint3 cell = coordinate(tet / 6u, gCells);
    const uint4 corners = kTetrahedra[tet % 6u];
    uint inside[4];
    uint outside[4];
    uint innerCount = 0u;
    uint outerCount = 0u;
    float3 p[4];
    FieldSample samples[4];
    float3 insideSum = 0.f;
    float3 outsideSum = 0.f;
    bool matchingTopology = true;
    for (uint k = 0u; k < 4u; ++k)
    {
        const uint3 node = cell + kCorners[corners[k]];
        p[k] = worldPoint(node);
        samples[k] = gField[linearIndex(node, gCells + 1u)];
        const bool occupied = samples[k].densityNow >= 0.f;
        matchingTopology = matchingTopology && occupied == (samples[k].densityBefore >= 0.f);
        if (occupied)
        {
            inside[innerCount++] = k;
            insideSum += p[k];
        }
        else
        {
            outside[outerCount++] = k;
            outsideSum += p[k];
        }
    }

    const uint base = tet * 6u;
    if (innerCount == 0u || outerCount == 0u)
    {
        clearTriangle(base, p[0]);
        clearTriangle(base + 3u, p[0]);
        return;
    }

    const float3 outward = outsideSum / float(outerCount) - insideSum / float(innerCount);
    float3 points[4];
    float3 previous[4];
    uint shading[4];
    uint next = 0u;
    for (uint i = 0u; i < innerCount; ++i)
    {
        for (uint j = 0u; j < outerCount; ++j)
        {
            const uint a = inside[i], b = outside[j];
            const float blend = edgeWeight(samples[a].densityNow, samples[b].densityNow);
            points[next] = lerp(p[a], p[b], blend);
            previous[next] = matchingTopology
                ? lerp(p[a], p[b], edgeWeight(samples[a].densityBefore, samples[b].densityBefore))
                : points[next];
#if SPLASHSURF && !RECONSTRUCT_MESH
            const float3 gradientA = float3(samples[a].outwardX, samples[a].outwardY, samples[a].outwardZ);
            const float3 gradientB = float3(samples[b].outwardX, samples[b].outwardY, samples[b].outwardZ);
            const float3 normal = lerp(gradientA, gradientB, blend);
            shading[next] = encodeNormal2x16(normalize(dot(normal, normal) > 1e-12f ? normal : outward));
#else
            shading[next] = asuint(1.f);
#endif
            ++next;
        }
    }

    writeTriangle(base, uint3(0u, 1u, 2u), points, previous, shading, outward);
    if (next == 4u) writeTriangle(base + 3u, uint3(2u, 1u, 3u), points, previous, shading, outward);
    else clearTriangle(base + 3u, p[0]);
}

#if RECONSTRUCT_MESH
#include "RenderPasses/Physics/LiquidMesh.slangh"
#endif
