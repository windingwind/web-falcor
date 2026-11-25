/** Isodensity surface on a bounded regular grid. Fixed tetrahedron slots make output order independent of scheduling. */
cbuffer CB
{
    uint3 gCells;
    uint gParticleCount;
    float3 gOrigin;
    float3 gCellSize;
    float gRadius;
    float gIso;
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
    float4 previous;
};
StructuredBuffer<LiquidParticle> gParticles;
RWStructuredBuffer<float2> gField;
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

[numthreads(64, 1, 1)]
void sampleDensity(uint3 thread : SV_DispatchThreadID)
{
    const uint3 dims = gCells + 1u;
    const uint i = thread.x;
    if (i >= dims.x * dims.y * dims.z) return;
    const float3 p = worldPoint(coordinate(i, dims));
    const float radiusSquared = gRadius * gRadius;
    float2 sum = 0.f;
    for (uint j = 0u; j < gParticleCount; ++j)
    {
        const LiquidParticle particle = gParticles[j];
        const float3 a = p - particle.position.xyz;
        const float3 b = p - particle.previous.xyz;
        const float2 q = max(1.f - float2(dot(a, a), dot(b, b)) / radiusSquared, 0.f);
        sum += q * q * q;
    }
    gField[i] = sum - gIso;
}

float3 crossing(float3 a, float3 b, float densityA, float densityB)
{
    return lerp(a, b, saturate(densityA / (densityA - densityB)));
}

void writeTriangle(uint base, uint3 order, float3 points[4], float3 previous[4], float3 outward)
{
    if (dot(cross(points[order.y] - points[order.x], points[order.z] - points[order.x]), outward) < 0.f)
        order = order.xzy;
    for (uint i = 0u; i < 3u; ++i)
    {
        SurfaceVertex v;
        v.position = float4(points[order[i]], 1.f);
        v.previous = float4(previous[order[i]], 1.f);
        gSurface[base + i] = v;
    }
}

void clearTriangle(uint base, float3 point)
{
    SurfaceVertex vertex;
    vertex.position = vertex.previous = float4(point, 0.f);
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
    float2 d[4];
    float3 insideSum = 0.f;
    float3 outsideSum = 0.f;
    bool matchingTopology = true;
    for (uint k = 0u; k < 4u; ++k)
    {
        const uint3 node = cell + kCorners[corners[k]];
        p[k] = worldPoint(node);
        d[k] = gField[linearIndex(node, gCells + 1u)];
        const bool occupied = d[k].x >= 0.f;
        matchingTopology = matchingTopology && occupied == (d[k].y >= 0.f);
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
    uint next = 0u;
    for (uint i = 0u; i < innerCount; ++i)
    {
        for (uint j = 0u; j < outerCount; ++j)
        {
            const uint a = inside[i], b = outside[j];
            points[next] = crossing(p[a], p[b], d[a].x, d[b].x);
            previous[next] = matchingTopology ? crossing(p[a], p[b], d[a].y, d[b].y) : points[next];
            ++next;
        }
    }

    writeTriangle(base, uint3(0u, 1u, 2u), points, previous, outward);
    if (next == 4u) writeTriangle(base + 3u, uint3(2u, 1u, 3u), points, previous, outward);
    else clearTriangle(base + 3u, p[0]);
}
