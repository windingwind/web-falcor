/** Small, ordered sequential-impulse solver with sphere and axis-aligned box colliders. */
cbuffer CB
{
    uint gCount;
    uint gSubsteps;
    uint gIterations;
    uint gImpulseBody;
    float gDt;
    float gFloor;
    float gRestitution;
    float gFriction;
    float3 gGravity;
    float3 gImpulse;
};

struct BodyState
{
    float4 position;
    float4 previous;
    float4 velocity;
};

struct Shape
{
    float4 halfExtentAndSphere;
    float4 mass; // inverse mass in x
};

StructuredBuffer<Shape> gShapes;
RWStructuredBuffer<BodyState> gBodies;

float3 axisNormal(uint axis, float sign)
{
    float3 n = 0.f;
    n[axis] = sign;
    return n;
}

uint leastAxis(float3 dimensions)
{
    if (dimensions.x <= dimensions.y && dimensions.x <= dimensions.z) return 0u;
    return dimensions.y <= dimensions.z ? 1u : 2u;
}

float sphereBox(float3 sphere, float radius, float3 box, float3 extent, out float3 normal)
{
    const float3 relative = sphere - box;
    const float3 delta = clamp(relative, -extent, extent) - relative;
    const float distance = length(delta);
    if (distance > 1e-7f)
    {
        normal = delta / distance;
        return radius - distance;
    }
    const float3 gap = extent - abs(relative);
    const uint axis = leastAxis(gap);
    normal = axisNormal(axis, relative[axis] >= 0.f ? -1.f : 1.f);
    return radius + gap[axis];
}

float contact(float3 a, float4 extentA, float3 b, float4 extentB, out float3 normal)
{
    const float3 delta = b - a;
    if (extentA.w == 1.f && extentB.w == 1.f)
    {
        const float distance = length(delta);
        normal = distance > 1e-7f ? delta / distance : float3(1.f, 0.f, 0.f);
        return extentA.x + extentB.x - distance;
    }
    if (extentA.w == 1.f) return sphereBox(a, extentA.x, b, extentB.xyz, normal);
    if (extentB.w == 1.f)
    {
        const float depth = sphereBox(b, extentB.x, a, extentA.xyz, normal);
        normal = -normal;
        return depth;
    }
    const float3 overlap = extentA.xyz + extentB.xyz - abs(delta);
    const uint axis = leastAxis(overlap);
    normal = axisNormal(axis, delta[axis] >= 0.f ? 1.f : -1.f);
    return overlap[axis];
}

void solveContact(inout BodyState a, float invA, inout BodyState b, float invB, float3 normal, float depth)
{
    const float total = invA + invB;
    if (depth < -1e-5f || total == 0.f) return;
    const float3 move = (max(depth - 1e-5f, 0.f) * 0.8f / total) * normal;
    a.position.xyz -= invA * move;
    b.position.xyz += invB * move;
    const float3 relative = b.velocity.xyz - a.velocity.xyz;
    const float speed = dot(relative, normal);
    if (speed >= 0.f) return;
    const float restitution = speed < -0.5f ? gRestitution : 0.f;
    const float impulse = -(1.f + restitution) * speed / total;
    const float3 tangent = relative - speed * normal;
    const float tangentSpeed = length(tangent);
    const float3 friction = tangentSpeed > 1e-6f
        ? -min(tangentSpeed / total, gFriction * impulse) * tangent / tangentSpeed
        : float3(0.f);
    const float3 force = impulse * normal + friction;
    a.velocity.xyz -= invA * force;
    b.velocity.xyz += invB * force;
}

[numthreads(1, 1, 1)]
void integrate()
{
    const float dt = gDt / float(max(gSubsteps, 1u));
    for (uint i = 0u; i < gCount; ++i)
    {
        BodyState b = gBodies[i];
        b.previous = b.position;
        if (i == gImpulseBody) b.velocity.xyz += gShapes[i].mass.x * gImpulse;
        gBodies[i] = b;
    }
    for (uint substep = 0u; substep < gSubsteps; ++substep)
    {
        for (uint i = 0u; i < gCount; ++i)
        {
            if (gShapes[i].mass.x == 0.f) continue;
            BodyState b = gBodies[i];
            b.velocity.xyz += dt * gGravity;
            b.position.xyz += dt * b.velocity.xyz;
            gBodies[i] = b;
        }
        for (uint iteration = 0u; iteration < gIterations; ++iteration)
        {
            for (uint i = 0u; i < gCount; ++i)
            {
                const Shape aShape = gShapes[i];
                BodyState a = gBodies[i];
                if (aShape.mass.x > 0.f)
                {
                    BodyState floor = a;
                    floor.velocity = 0.f;
                    solveContact(a, aShape.mass.x, floor, 0.f, float3(0.f, -1.f, 0.f),
                        gFloor + aShape.halfExtentAndSphere.y - a.position.y);
                }
                for (uint j = i + 1u; j < gCount; ++j)
                {
                    const Shape bShape = gShapes[j];
                    BodyState b = gBodies[j];
                    float3 normal;
                    const float depth = contact(a.position.xyz, aShape.halfExtentAndSphere, b.position.xyz, bShape.halfExtentAndSphere, normal);
                    solveContact(a, aShape.mass.x, b, bShape.mass.x, normal, depth);
                    gBodies[j] = b;
                }
                gBodies[i] = a;
            }
        }
    }
}
