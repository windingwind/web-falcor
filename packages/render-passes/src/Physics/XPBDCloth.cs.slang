/** Fixed grid with edge-coloured distance constraints and a unilateral floor/sphere contact. */
cbuffer CB
{
    uint gColumns;
    uint gRows;
    uint gIterations;
    uint gPinMask;
    uint gPinSpan;
    uint gRememberPrevious;
    float gSpacing;
    float gDt;
    float gCompliance;
    float gDamping;
    float3 gOrigin;
    float3 gGravity;
    float3 gWind;
    float gFloor;
    float3 gSphereCenter;
    float gSphereRadius;
};

struct ClothVertex
{
    float4 position;
    float4 previous;
    float4 velocity;
};

RWStructuredBuffer<ClothVertex> gState;

static const uint kThreads = 128u;
static const uint kMaxVertices = 1024u;
groupshared float4 sPose[kMaxVertices]; // xyz and inverse mass
groupshared float sLambda[4u * kMaxVertices];

[numthreads(kThreads, 1, 1)]
void initialize(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gRows * gColumns) return;
    const float3 p = gOrigin + gSpacing * float3(i % gColumns, -float(i / gColumns), 0.f);
    ClothVertex vertex;
    vertex.position = vertex.previous = float4(p, 1.f);
    vertex.velocity = 0.f;
    gState[i] = vertex;
}

bool pinned(uint i)
{
    return (i < gPinSpan && (gPinMask & 1u) != 0u)
        || (i >= gColumns - gPinSpan && i < gColumns && (gPinMask & 2u) != 0u);
}

void solve(uint a, uint b, uint lambdaIndex, float rest, float alpha)
{
    const float4 va = sPose[a];
    const float4 vb = sPose[b];
    const float3 d = va.xyz - vb.xyz;
    const float lengthAB = length(d);
    if (lengthAB < 1e-7f || va.w + vb.w == 0.f) return;
    const float oldLambda = sLambda[lambdaIndex];
    const float delta = (rest - lengthAB - alpha * oldLambda) / (va.w + vb.w + alpha);
    sLambda[lambdaIndex] = oldLambda + delta;
    const float3 correction = delta * d / lengthAB;
    sPose[a] = float4(va.xyz + va.w * correction, va.w);
    sPose[b] = float4(vb.xyz - vb.w * correction, vb.w);
}

/** Each phase is a matching: no two local invocations read or write the same vertex. */
void solveColour(uint thread, uint count, uint family, uint parity, float alpha)
{
    for (uint i = thread; i < count; i += kThreads)
    {
        const uint x = i % gColumns;
        const uint y = i / gColumns;
        const uint lambdaIndex = family * kMaxVertices + i;
        if (family == 1u)
        {
            if ((y & 1u) == parity && y + 1u < gRows)
                solve(i, i + gColumns, lambdaIndex, gSpacing, alpha);
        }
        else if ((x & 1u) == parity && x + 1u < gColumns)
        {
            if (family == 0u)
                solve(i, i + 1u, lambdaIndex, gSpacing, alpha);
            else if (family == 2u && y + 1u < gRows)
                solve(i, i + gColumns + 1u, lambdaIndex, 1.41421356f * gSpacing, alpha);
            else if (family == 3u && y > 0u)
                solve(i, i - gColumns + 1u, lambdaIndex, 1.41421356f * gSpacing, alpha);
        }
    }
}

float3 projectContact(float3 p)
{
    if (gSphereRadius > 0.f)
    {
        const float3 delta = p - gSphereCenter;
        const float r = length(delta);
        if (r < gSphereRadius)
            p = gSphereCenter + gSphereRadius * (r > 1e-7f ? delta / r : float3(0.f, 1.f, 0.f));
    }
    p.y = max(gFloor, p.y);
    return p;
}

[numthreads(kThreads, 1, 1)]
void integrate(uint3 local : SV_GroupThreadID)
{
    const uint thread = local.x;
    const uint count = gRows * gColumns;
    for (uint i = thread; i < count; i += kThreads)
    {
        const ClothVertex v = gState[i];
        const float3 velocity = gDamping * v.velocity.xyz + gDt * (gGravity + gWind);
        sPose[i] = pinned(i) ? float4(v.position.xyz, 0.f) : float4(v.position.xyz + gDt * velocity, 1.f);
        for (uint edge = 0u; edge < 4u; ++edge) sLambda[edge * kMaxVertices + i] = 0.f;
    }
    GroupMemoryBarrierWithGroupSync();
    const float alpha = gCompliance / (gDt * gDt);
    for (uint iteration = 0u; iteration < gIterations; ++iteration)
    {
        for (uint family = 0u; family < 4u; ++family)
        {
            solveColour(thread, count, family, 0u, alpha);
            GroupMemoryBarrierWithGroupSync();
            solveColour(thread, count, family, 1u, alpha);
            GroupMemoryBarrierWithGroupSync();
        }
        for (uint i = thread; i < count; i += kThreads)
        {
            const float4 pose = sPose[i];
            if (pose.w != 0.f) sPose[i] = float4(projectContact(pose.xyz), pose.w);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i = thread; i < count; i += kThreads)
    {
        ClothVertex v = gState[i];
        const float3 before = v.position.xyz;
        if (gRememberPrevious != 0u) v.previous = v.position;
        v.position = float4(sPose[i].xyz, 1.f);
        v.velocity = float4((v.position.xyz - before) / gDt, 0.f);
        gState[i] = v;
    }
}
