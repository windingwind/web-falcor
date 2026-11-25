/** Ordered rigid contacts with world-space angular velocity and body-space inertia. */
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
    float3 gArm;
};

struct Body
{
    float4 position;
    float4 previous;
    float4 velocity;
    float4 orientation;
    float4 previousOrientation;
    float4 angularVelocity;
};

struct Shape
{
    float4 extent;
    float4 mass; // inverse mass followed by local inverse inertia
};

StructuredBuffer<Shape> gShapes;
RWStructuredBuffer<Body> gBodies;

float3 rotate(float4 q, float3 p)
{
    const float3 t = 2.f * cross(q.xyz, p);
    return p + q.w * t + cross(q.xyz, t);
}

float3 unrotate(float4 q, float3 p)
{
    return rotate(float4(-q.xyz, q.w), p);
}

float3 inertia(Body body, Shape shape, float3 v)
{
    return rotate(body.orientation, shape.mass.yzw * unrotate(body.orientation, v));
}

void applyImpulse(inout Body body, Shape shape, float3 arm, float3 impulse)
{
    body.velocity.xyz += shape.mass.x * impulse;
    body.angularVelocity.xyz += inertia(body, shape, cross(arm, impulse));
}

float radiusOnAxis(float4 q, float3 extent, float3 axis)
{
    return dot(extent, abs(unrotate(q, axis)));
}

// Choose the center of a supporting face or edge when components are perpendicular.
float3 support(float4 q, float3 extent, float3 axis)
{
    const float3 d = unrotate(q, axis);
    const float3 side = float3(abs(d.x) < 1e-5f ? 0.f : sign(d.x),
        abs(d.y) < 1e-5f ? 0.f : sign(d.y), abs(d.z) < 1e-5f ? 0.f : sign(d.z));
    return rotate(q, extent * side);
}

bool testAxis(Body a, Shape sa, Body b, Shape sb, float3 axis, inout float depth, inout float3 normal)
{
    const float r2 = dot(axis, axis);
    if (r2 < 1e-10f) return true;
    axis /= sqrt(r2);
    const float separation = dot(b.position.xyz - a.position.xyz, axis);
    const float gap = radiusOnAxis(a.orientation, sa.extent.xyz, axis) +
        radiusOnAxis(b.orientation, sb.extent.xyz, axis) - abs(separation);
    if (gap < -1e-5f) return false;
    if (gap < depth)
    {
        depth = gap;
        normal = separation < 0.f ? -axis : axis;
    }
    return true;
}

bool boxBox(Body a, Shape sa, Body b, Shape sb, out float3 n, out float3 p, out float depth)
{
    depth = 1e20f;
    n = p = 0.f;
    float3 axesA[3];
    float3 axesB[3];
    for (uint i = 0u; i < 3u; ++i)
    {
        float3 axis = 0.f;
        axis[i] = 1.f;
        axesA[i] = rotate(a.orientation, axis);
        axesB[i] = rotate(b.orientation, axis);
        if (!testAxis(a, sa, b, sb, axesA[i], depth, n) || !testAxis(a, sa, b, sb, axesB[i], depth, n)) return false;
    }
    for (uint i = 0u; i < 3u; ++i)
        for (uint j = 0u; j < 3u; ++j)
            if (!testAxis(a, sa, b, sb, cross(axesA[i], axesB[j]), depth, n)) return false;
    const float3 pa = a.position.xyz + support(a.orientation, sa.extent.xyz, n);
    const float3 pb = b.position.xyz + support(b.orientation, sb.extent.xyz, -n);
    p = (pa + pb) * 0.5f;
    return true;
}

float sphereBox(Body sphere, float radius, Body box, float3 extent, out float3 n, out float3 p)
{
    const float3 local = unrotate(box.orientation, sphere.position.xyz - box.position.xyz);
    float3 point = clamp(local, -extent, extent);
    float3 delta = point - local;
    float distance = length(delta);
    if (distance > 1e-7f)
        n = rotate(box.orientation, delta / distance);
    else
    {
        const float3 gap = extent - abs(local);
        const uint axis = gap.x <= gap.y && gap.x <= gap.z ? 0u : (gap.y <= gap.z ? 1u : 2u);
        float3 inward = 0.f;
        inward[axis] = local[axis] >= 0.f ? -1.f : 1.f;
        n = rotate(box.orientation, inward);
        point[axis] = -inward[axis] * extent[axis];
        distance = -gap[axis];
    }
    p = box.position.xyz + rotate(box.orientation, point);
    return radius - distance;
}

bool contact(Body a, Shape sa, Body b, Shape sb, out float3 n, out float3 p, out float depth)
{
    if (sa.extent.w == 1.f && sb.extent.w == 1.f)
    {
        const float3 delta = b.position.xyz - a.position.xyz;
        const float distance = length(delta);
        n = distance > 1e-7f ? delta / distance : float3(1.f, 0.f, 0.f);
        depth = sa.extent.x + sb.extent.x - distance;
        p = a.position.xyz + n * (sa.extent.x - 0.5f * depth);
    }
    else if (sa.extent.w == 1.f)
        depth = sphereBox(a, sa.extent.x, b, sb.extent.xyz, n, p);
    else if (sb.extent.w == 1.f)
    {
        depth = sphereBox(b, sb.extent.x, a, sa.extent.xyz, n, p);
        n = -n;
    }
    else return boxBox(a, sa, b, sb, n, p, depth);
    return depth >= -1e-5f;
}

float effectiveMass(Body b, Shape s, float3 arm, float3 direction)
{
    const float3 angular = cross(arm, direction);
    return s.mass.x + dot(angular, inertia(b, s, angular));
}

float3 pointVelocity(Body b, float3 arm)
{
    return b.velocity.xyz + cross(b.angularVelocity.xyz, arm);
}

void solveContact(inout Body a, Shape sa, inout Body b, Shape sb, float3 n, float3 p, float depth)
{
    const float total = sa.mass.x + sb.mass.x;
    if (depth < -1e-5f || total == 0.f) return;
    const float3 armA = p - a.position.xyz, armB = p - b.position.xyz;
    const float3 move = (max(depth - 1e-5f, 0.f) * 0.55f / total) * n;
    a.position.xyz -= sa.mass.x * move;
    b.position.xyz += sb.mass.x * move;
    const float speed = dot(pointVelocity(b, armB) - pointVelocity(a, armA), n);
    if (speed >= 0.f) return;
    const float restitution = speed < -0.5f ? gRestitution : 0.f;
    const float impulse = -(1.f + restitution) * speed / (effectiveMass(a, sa, armA, n) + effectiveMass(b, sb, armB, n));
    applyImpulse(a, sa, armA, -impulse * n);
    applyImpulse(b, sb, armB, impulse * n);

    const float3 relative = pointVelocity(b, armB) - pointVelocity(a, armA);
    const float3 tangent = relative - dot(relative, n) * n;
    const float slip = length(tangent);
    if (slip < 1e-7f) return;
    const float3 dir = tangent / slip;
    const float magnitude = min(gFriction * impulse,
        slip / (effectiveMass(a, sa, armA, dir) + effectiveMass(b, sb, armB, dir)));
    applyImpulse(a, sa, armA, magnitude * dir);
    applyImpulse(b, sb, armB, -magnitude * dir);
}

void integratePose(inout Body b, Shape s, float dt)
{
    b.velocity.xyz += dt * gGravity;
    b.position.xyz += dt * b.velocity.xyz;
    const float4 q = b.orientation;
    const float3 w = b.angularVelocity.xyz;
    // Integrate world angular momentum with the current world-space inertia.
    const float3 bodyW = unrotate(q, w);
    float3 bodyL = 0.f;
    for (uint i = 0u; i < 3u; ++i) bodyL[i] = bodyW[i] / s.mass[i + 1u];
    const float3 momentum = rotate(q, bodyL);
    const float4 derivative = float4(q.w * w + cross(w, q.xyz), -dot(w, q.xyz));
    b.orientation = normalize(q + (0.5f * dt) * derivative);
    b.angularVelocity.xyz = inertia(b, s, momentum);
}

[numthreads(1, 1, 1)]
void integrate()
{
    if (gSubsteps == 0u)
    {
        Body body = gBodies[gImpulseBody];
        applyImpulse(body, gShapes[gImpulseBody], gArm, gImpulse);
        gBodies[gImpulseBody] = body;
        return;
    }
    for (uint i = 0u; i < gCount; ++i)
    {
        Body b = gBodies[i];
        b.previous = b.position;
        b.previousOrientation = b.orientation;
        gBodies[i] = b;
    }
    const float dt = gDt / float(gSubsteps);
    for (uint sub = 0u; sub < gSubsteps; ++sub)
    {
        for (uint i = 0u; i < gCount; ++i)
        {
            const Shape shape = gShapes[i];
            if (shape.mass.x == 0.f) continue;
            Body b = gBodies[i];
            integratePose(b, shape, dt);
            gBodies[i] = b;
        }
        for (uint iteration = 0u; iteration < gIterations; ++iteration)
        {
            for (uint i = 0u; i < gCount; ++i)
            {
                const Shape sa = gShapes[i];
                Body a = gBodies[i];
                if (sa.mass.x > 0.f)
                {
                    const float3 down = float3(0.f, -1.f, 0.f);
                    const float3 arm = sa.extent.w == 1.f ? down * sa.extent.x : support(a.orientation, sa.extent.xyz, down);
                    Body floor = a;
                    floor.velocity = floor.angularVelocity = 0.f;
                    Shape fixedShape;
                    fixedShape.mass = fixedShape.extent = 0.f;
                    solveContact(a, sa, floor, fixedShape, down, a.position.xyz + arm, gFloor - a.position.y - arm.y);
                }
                for (uint j = i + 1u; j < gCount; ++j)
                {
                    const Shape sb = gShapes[j];
                    if (sa.mass.x + sb.mass.x == 0.f) continue;
                    Body b = gBodies[j];
                    float3 n, p;
                    float depth;
                    if (contact(a, sa, b, sb, n, p, depth))
                    {
                        solveContact(a, sa, b, sb, n, p, depth);
                        gBodies[j] = b;
                    }
                }
                gBodies[i] = a;
            }
        }
    }
}
