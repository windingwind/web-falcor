/** Fixed grid with edge-coloured distance constraints and a unilateral floor/sphere contact. */
#if BEND || SELF_COLLISION
import RenderPasses.Physics.NewtonCloth;
#endif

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
    float gFoldAngle;
    float gBendCompliance;
    float gSelfThickness;
#if NEWTON_CLOTH
    float gArealDensity;
    float gStretchDamping;
    float gBendDamping;
    float gContactFriction;
    float3 gSphereStart;
#endif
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
    const float middle = floor(float(gColumns - 1u) * 0.5f);
    const float column = float(i % gColumns);
    const float bent = max(column - middle, 0.f);
    const float3 p = gOrigin + gSpacing * float3(
        min(column, middle) + cos(gFoldAngle) * bent, -float(i / gColumns), sin(gFoldAngle) * bent);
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
#if NEWTON_CLOTH
    const float gamma = gCompliance * gStretchDamping / gDt;
    const float3 previousAB = gState[a].position.xyz - gState[b].position.xyz;
    const float shift = dot(d / lengthAB, d - previousAB);
    const float delta = (rest - lengthAB - alpha * oldLambda - gamma * shift) /
        ((1.f + gamma) * (va.w + vb.w) + alpha);
#else
    const float delta = (rest - lengthAB - alpha * oldLambda) / (va.w + vb.w + alpha);
#endif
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

#if BEND
StructuredBuffer<uint4> gHinges;
RWStructuredBuffer<float> gHingeLambda;

void solveBending(uint thread)
{
    const uint colours = gHinges[0].x;
    const float alpha = gBendCompliance / (gDt * gDt);
    for (uint colour = 0u; colour < colours; ++colour)
    {
        const uint2 range = gHinges[colour + 1u].xy;
        for (uint j = thread; j < range.y; j += kThreads)
        {
            const uint id = range.x + j;
            const uint4 ids = gHinges[colours + 1u + id];
            const float4 a = sPose[ids.x], b = sPose[ids.y], c = sPose[ids.z], d = sPose[ids.w];
            float angle;
            float3 grad[4];
            if (!clothHinge(a.xyz, b.xyz, c.xyz, d.xyz, angle, grad)) continue;
            const float w = a.w * dot(grad[0], grad[0]) + b.w * dot(grad[1], grad[1])
                + c.w * dot(grad[2], grad[2]) + d.w * dot(grad[3], grad[3]);
            if (w < 1e-10f) continue;
            const float before = gHingeLambda[id];
#if NEWTON_CLOTH
            const float gamma = gBendCompliance * gBendDamping / gDt;
            const float shift = dot(grad[0], a.xyz - gState[ids.x].position.xyz) +
                dot(grad[1], b.xyz - gState[ids.y].position.xyz) +
                dot(grad[2], c.xyz - gState[ids.z].position.xyz) +
                dot(grad[3], d.xyz - gState[ids.w].position.xyz);
            const float delta = (-angle - alpha * before - gamma * shift) / ((1.f + gamma) * w + alpha);
#else
            const float delta = (-angle - alpha * before) / (w + alpha);
#endif
            gHingeLambda[id] = before + delta;
            sPose[ids.x] = float4(a.xyz + a.w * delta * grad[0], a.w);
            sPose[ids.y] = float4(b.xyz + b.w * delta * grad[1], b.w);
            sPose[ids.z] = float4(c.xyz + c.w * delta * grad[2], c.w);
            sPose[ids.w] = float4(d.xyz + d.w * delta * grad[3], d.w);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

#if SELF_COLLISION
struct SelfContact
{
    uint4 vertices;
    float4 weights;
    float4 correction;
};
RWStructuredBuffer<SelfContact> gSelfContacts;

float3 previousPoint(uint3 ids, float3 bary)
{
    return gState[ids.x].position.xyz * bary.x + gState[ids.y].position.xyz * bary.y
        + gState[ids.z].position.xyz * bary.z;
}

SelfContact closestClothContact(uint i)
{
    SelfContact contact = {};
    const float3 p = sPose[i].xyz;
    const uint ix = i % gColumns, iy = i / gColumns;
    const float margin = gSelfThickness;
    float best = margin * margin;
    for (uint y = 0u; y + 1u < gRows; ++y)
    {
        for (uint x = 0u; x + 1u < gColumns; ++x)
        {
            // Adjacent faces on the undeformed sheet already share the stretch constraints.
            if (ix + 1u >= x && ix <= x + 2u && iy + 1u >= y && iy <= y + 2u) continue;
            const uint a = y * gColumns + x, b = a + 1u, c = a + gColumns, d = c + 1u;
            const float4 p0 = sPose[a], p1 = sPose[b], p2 = sPose[c], p3 = sPose[d];
            if (any(p < min(min(p0.xyz, p1.xyz), min(p2.xyz, p3.xyz)) - margin) ||
                any(p > max(max(p0.xyz, p1.xyz), max(p2.xyz, p3.xyz)) + margin)) continue;
            for (uint face = 0u; face < 2u; ++face)
            {
                const uint3 ids = face == 0u ? uint3(a, c, b) : uint3(b, c, d);
                const float4 v0 = face == 0u ? p0 : p1, v1 = p2, v2 = face == 0u ? p1 : p3;
                const float3 n = cross(v1.xyz - v0.xyz, v2.xyz - v0.xyz);
                if (dot(n, n) < 1e-14f) continue;
                const float3 bary = clothTriangleWeights(v0.xyz, v1.xyz, v2.xyz, p);
                const float3 dNow = p - (bary.x * v0.xyz + bary.y * v1.xyz + bary.z * v2.xyz);
                const float distanceSquared = dot(dNow, dNow);
                if (distanceSquared >= best) continue;
                const float w = sPose[i].w + dot(bary * bary, float3(v0.w, v1.w, v2.w));
                if (w == 0.f) continue;
                const float3 old = gState[i].position.xyz - previousPoint(ids, bary);
                const float distance = sqrt(distanceSquared);
                float3 direction = distance > 1e-6f ? dNow / distance : normalize(n);
                if (dot(direction, old) < 0.f) direction = -direction;
                const float slack = margin - dot(direction, dNow);
                contact.vertices = uint4(i, ids);
                contact.weights = float4(1.f, -bary);
                contact.correction = float4((slack / w) * direction, 1.f);
                best = distanceSquared;
            }
        }
    }
    return contact;
}

#if EDGE_CONTACTS
uint edgeEnd(uint i, uint direction)
{
    const uint x = i % gColumns, y = i / gColumns;
    if (direction == 0u) return x + 1u < gColumns ? i + 1u : i;
    if (y + 1u == gRows) return i;
    if (direction == 1u) return i + gColumns;
    return x > 0u ? i + gColumns - 1u : i;
}

SelfContact closestClothEdges(uint edge, uint count)
{
    const uint i = edge / 3u, j = edgeEnd(i, edge % 3u);
    SelfContact contact = {};
    if (i == j) return contact;
    const float4 a = sPose[i], b = sPose[j];
    const float3 low = min(a.xyz, b.xyz) - gSelfThickness, high = max(a.xyz, b.xyz) + gSelfThickness;
    float best = gSelfThickness * gSelfThickness;
    for (uint k = i + 1u; k < count; ++k)
    {
        const int dx = int(k % gColumns) - int(i % gColumns);
        const int dy = int(k / gColumns) - int(i / gColumns);
        if (abs(dx) <= 2 && abs(dy) <= 2) continue;
        const float4 c = sPose[k];
        for (uint dir = 0u; dir < 3u; ++dir)
        {
            const uint l = edgeEnd(k, dir);
            if (k == l) continue;
            const float4 d = sPose[l];
            if (any(max(c.xyz, d.xyz) < low) || any(min(c.xyz, d.xyz) > high)) continue;
            const float2 t = clothClosestEdgeWeights(a.xyz, b.xyz, c.xyz, d.xyz);
            // Endpoint contacts are handled by the vertex-triangle pass.
            if (any(t <= 1e-4f) || any(t >= 0.9999f)) continue;
            const float3 separation = lerp(a.xyz, b.xyz, t.x) - lerp(c.xyz, d.xyz, t.y);
            const float distanceSquared = dot(separation, separation);
            if (distanceSquared >= best) continue;
            const float4 weights = float4(1.f - t.x, t.x, t.y - 1.f, -t.y);
            const float w = dot(weights * weights, float4(a.w, b.w, c.w, d.w));
            if (w == 0.f) continue;
            const float3 old = lerp(gState[i].position.xyz, gState[j].position.xyz, t.x)
                - lerp(gState[k].position.xyz, gState[l].position.xyz, t.y);
            const float3 crossDirection = cross(b.xyz - a.xyz, d.xyz - c.xyz);
            if (distanceSquared < 1e-12f && dot(crossDirection, crossDirection) < 1e-16f) continue;
            float3 direction = normalize(distanceSquared >= 1e-12f ? separation : crossDirection);
            if (dot(direction, old) < 0.f) direction = -direction;
            const float slack = gSelfThickness - dot(direction, separation);
            contact.vertices = uint4(i, j, k, l);
            contact.weights = weights;
            contact.correction = float4((slack / w) * direction, 1.f);
            best = distanceSquared;
        }
    }
    return contact;
}
#endif

void solveSelfCollision(uint thread, uint count)
{
    uint total = count;
    for (uint i = thread; i < count; i += kThreads)
        gSelfContacts[i] = closestClothContact(i);
#if EDGE_CONTACTS
    total = 4u * count;
    for (uint edge = thread; edge < 3u * count; edge += kThreads)
        gSelfContacts[count + edge] = closestClothEdges(edge, count);
#endif
    AllMemoryBarrierWithGroupSync();
    for (uint i = thread; i < count; i += kThreads)
    {
        const float4 pose = sPose[i];
        if (pose.w == 0.f) continue;
        float3 correction = 0.f;
        float votes = 0.f;
        // Each invocation owns one destination. Gathering in geometry order fixes the floating-point sum.
        for (uint j = 0u; j < total; ++j)
        {
            const SelfContact contact = gSelfContacts[j];
            if (contact.correction.w == 0.f) continue;
            for (uint k = 0u; k < 4u; ++k)
            {
                if (contact.vertices[k] != i || contact.weights[k] == 0.f) continue;
                correction += contact.weights[k] * contact.correction.xyz;
                votes += 1.f;
            }
        }
        sPose[i] = float4(pose.xyz + pose.w * correction / max(votes, 1.f), pose.w);
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif

#if NEWTON_CLOTH
float inverseVertexMass(uint i)
{
    const uint column = i % gColumns;
    const uint row = i / gColumns;
    const float width = column == 0u || column + 1u == gColumns ? 0.5f : 1.f;
    const float height = row == 0u || row + 1u == gRows ? 0.5f : 1.f;
    return 1.f / (gArealDensity * gSpacing * gSpacing * width * height);
}

float3 clothContactDelta(float3 normal, float depth, float3 relativeDisplacement)
{
    const float3 tangent = relativeDisplacement - dot(relativeDisplacement, normal) * normal;
    const float slip = length(tangent);
    const float slipFraction = slip > 1e-7f ? min(1.f, gContactFriction * depth / slip) : 0.f;
    return depth * normal - slipFraction * tangent;
}

float3 projectMovingContact(float3 p, float3 previous)
{
    if (gSphereRadius > 0.f)
    {
        const float3 start = previous - gSphereStart;
        const float3 end = p - gSphereCenter;
        const float3 relative = end - start;
        const float distance = length(end);
        float3 normal = distance > 1e-7f ? end / distance : float3(0.f, 1.f, 0.f);
        float depth = gSphereRadius - distance;

        // Solve the sphere intersection in relative coordinates, even when both endpoints are outside.
        const float a = dot(relative, relative);
        const float b = dot(start, relative);
        const float c = dot(start, start) - gSphereRadius * gSphereRadius;
        const float discriminant = b * b - a * c;
        if (a > 1e-10f && c >= 0.f && b < 0.f && discriminant >= 0.f)
        {
            const float t = c / (-b + sqrt(discriminant));
            if (t <= 1.f)
            {
                const float3 hit = start + t * relative;
                const float hitDistance = length(hit);
                if (hitDistance > 1e-7f)
                {
                    normal = hit / hitDistance;
                    depth = gSphereRadius - dot(end, normal);
                }
            }
        }
        if (depth > 0.f) p += clothContactDelta(normal, depth, relative);
    }
    const float floorDepth = gFloor - p.y;
    if (floorDepth > 0.f)
        p += clothContactDelta(float3(0.f, 1.f, 0.f), floorDepth, p - previous);
    return p;
}
#else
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
#endif

[numthreads(kThreads, 1, 1)]
void integrate(uint3 local : SV_GroupThreadID)
{
    const uint thread = local.x;
    const uint count = gRows * gColumns;
    for (uint i = thread; i < count; i += kThreads)
    {
        const ClothVertex v = gState[i];
        const float3 velocity = gDamping * v.velocity.xyz + gDt * (gGravity + gWind);
#if NEWTON_CLOTH
        const float inverseMass = inverseVertexMass(i);
#else
        const float inverseMass = 1.f;
#endif
        sPose[i] = pinned(i) ? float4(v.position.xyz, 0.f) : float4(v.position.xyz + gDt * velocity, inverseMass);
        for (uint edge = 0u; edge < 4u; ++edge) sLambda[edge * kMaxVertices + i] = 0.f;
    }
#if BEND
    for (uint i = thread; i < gHinges[0].y; i += kThreads) gHingeLambda[i] = 0.f;
    AllMemoryBarrierWithGroupSync();
#else
    GroupMemoryBarrierWithGroupSync();
#endif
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
#if BEND
        solveBending(thread);
#endif
#if SELF_COLLISION
        if (iteration + 1u == gIterations) solveSelfCollision(thread, count);
#endif
        for (uint i = thread; i < count; i += kThreads)
        {
            const float4 pose = sPose[i];
            if (pose.w == 0.f) continue;
#if NEWTON_CLOTH
            sPose[i] = float4(projectMovingContact(pose.xyz, gState[i].position.xyz), pose.w);
#else
            sPose[i] = float4(projectContact(pose.xyz), pose.w);
#endif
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
