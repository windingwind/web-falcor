// Newton SolverXPBD tetrahedral strain and volume constraints with deterministic element coloring.

cbuffer CB
{
    uint gVertexCount;
    uint gElementCount;
    uint gColorCount;
    uint gIterations;
    uint gRememberPrevious;
    float gDt;
    float gShear;
    float gBulk;
    float gDamping;
    float gFloor;
    float gPlaten;
    float3 gGravity;
    float3 gInitialVelocity;
};

struct Vertex
{
    float4 position;
    float4 previous;
    float4 velocity;
};

struct Tetrahedron
{
    uint4 vertices;
    float4 row0; // xyz row of inverse rest matrix; w is inverse rest volume
    float4 row1;
    float4 row2;
};

StructuredBuffer<float4> gRest;
StructuredBuffer<Tetrahedron> gElements;
StructuredBuffer<uint2> gColors;
RWStructuredBuffer<float2> gMultipliers;
RWStructuredBuffer<Vertex> gState;

static const uint kThreads = 128u;
groupshared float4 sPose[256];

[numthreads(kThreads, 1, 1)]
void initialize(uint3 input : SV_DispatchThreadID)
{
    if (input.x >= gVertexCount) return;
    const float4 location = float4(gRest[input.x].xyz, 1.f);
    gState[input.x] = {location, location, float4(gInitialVelocity, 0.f)};
}

void projectElement(uint id, bool volume)
{
    const Tetrahedron element = gElements[id];
    const uint4 indices = element.vertices;
    const float3 x0 = sPose[indices.x].xyz;
    const float3 u = sPose[indices.y].xyz - x0;
    const float3 v = sPose[indices.z].xyz - x0;
    const float3 w = sPose[indices.w].xyz - x0;
    const float3 f0 = u * element.row0.x + v * element.row1.x + w * element.row2.x;
    const float3 f1 = u * element.row0.y + v * element.row1.y + w * element.row2.y;
    const float3 f2 = u * element.row0.z + v * element.row1.z + w * element.row2.z;

    float3 d0, d1, d2;
    float error;
    if (volume)
    {
        d0 = cross(f1, f2);
        d1 = cross(f2, f0);
        d2 = cross(f0, f1);
        error = dot(f0, d0) - 1.f;
    }
    else
    {
        d0 = 2.f * f0;
        d1 = 2.f * f1;
        d2 = 2.f * f2;
        error = dot(f0, f0) + dot(f1, f1) + dot(f2, f2) - 3.f;
    }
    float3 gradients[4];
    gradients[1] = d0 * element.row0.x + d1 * element.row0.y + d2 * element.row0.z;
    gradients[2] = d0 * element.row1.x + d1 * element.row1.y + d2 * element.row1.z;
    gradients[3] = d0 * element.row2.x + d1 * element.row2.y + d2 * element.row2.z;
    gradients[0] = -gradients[1] - gradients[2] - gradients[3];

    float inverseMass = 0.f;
    float displacement = 0.f;
    for (uint i = 0u; i < 4u; ++i)
    {
        const uint vertex = indices[i];
        inverseMass += sPose[vertex].w * dot(gradients[i], gradients[i]);
        displacement += dot(gradients[i], sPose[vertex].xyz - gState[vertex].position.xyz);
    }
    if (inverseMass <= 0.f) return;

    const float stiffness = volume ? gBulk : gShear;
    const float alpha = element.row0.w / (stiffness * gDt * gDt);
    const float gamma = gDamping / (stiffness * gDt);
    const uint term = uint(volume);
    float2 multipliers = gMultipliers[id];
    const float change = -0.9f * (error + alpha * multipliers[term] + gamma * displacement) /
        ((1.f + gamma) * inverseMass + alpha);
    multipliers[term] += change;
    gMultipliers[id] = multipliers;

    for (uint i = 0u; i < 4u; ++i)
    {
        const uint vertex = indices[i];
        const float4 pose = sPose[vertex];
        sPose[vertex] = float4(pose.xyz + change * pose.w * gradients[i], pose.w);
    }
}

[numthreads(kThreads, 1, 1)]
void integrate(uint3 local : SV_GroupThreadID)
{
    const uint thread = local.x;
    for (uint i = thread; i < gVertexCount; i += kThreads)
    {
        const Vertex vertex = gState[i];
        const float3 predicted = vertex.position.xyz + gDt * (vertex.velocity.xyz + gDt * gGravity);
        sPose[i] = float4(predicted, gRest[i].w);
    }
    for (uint i = thread; i < gElementCount; i += kThreads) gMultipliers[i] = 0.f;
    AllMemoryBarrierWithGroupSync();

    for (uint iteration = 0u; iteration < gIterations; ++iteration)
    {
        for (uint phase = 0u; phase < gColorCount; ++phase)
        {
            const uint2 range = gColors[phase];
            for (uint j = thread; j < range.y; j += kThreads)
            {
                projectElement(range.x + j, false);
                projectElement(range.x + j, true);
            }
            AllMemoryBarrierWithGroupSync();
        }
        for (uint i = thread; i < gVertexCount; i += kThreads)
        {
            float4 pose = sPose[i];
            pose.y = clamp(pose.y, gFloor, gPlaten);
            sPose[i] = pose;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint i = thread; i < gVertexCount; i += kThreads)
    {
        Vertex vertex = gState[i];
        if (gRememberPrevious != 0u) vertex.previous = vertex.position;
        vertex.velocity = float4((sPose[i].xyz - vertex.position.xyz) / gDt, 0.f);
        vertex.position = float4(sPose[i].xyz, 1.f);
        gState[i] = vertex;
    }
}
