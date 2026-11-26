/** Ordered rigid contacts with world-space angular velocity and body-space inertia. */
#if JOLT_CONTACTS
import RenderPasses.Physics.JoltManifold;
#endif
#if STATIC_MESH_CONTACTS || HULL_CONTACTS
import RenderPasses.Physics.NewtonCloth;
#endif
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
#if STATIC_MESH_CONTACTS
    uint gTriangleCount;
#endif
#if RIGID_JOINTS
    uint gJointCount;
#endif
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
#if HULL_CONTACTS
    float4 hullVerticesFaces; // vertex offset/count, face offset/count
    float4 hullEdges; // edge offset/count
    float4 inverseInertia0;
    float4 inverseInertia1;
    float4 inverseInertia2;
    float4 inertia0;
    float4 inertia1;
    float4 inertia2;
#endif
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
    const float3 local = unrotate(body.orientation, v);
#if HULL_CONTACTS
    if (shape.extent.w == 2.f)
    {
        const float3x3 inverseInertia = float3x3(shape.inverseInertia0.xyz, shape.inverseInertia1.xyz, shape.inverseInertia2.xyz);
        return rotate(body.orientation, mul(inverseInertia, local));
    }
#endif
    return rotate(body.orientation, shape.mass.yzw * local);
}

void applyImpulse(inout Body body, Shape shape, float3 arm, float3 impulse)
{
    body.velocity.xyz += shape.mass.x * impulse;
    body.angularVelocity.xyz += inertia(body, shape, cross(arm, impulse));
}

#if RIGID_JOINTS
#include "RenderPasses/Physics/RigidJointSolve.slangh"
#endif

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
#if HULL_CONTACTS
    if (s.extent.w == 2.f)
        bodyL = mul(float3x3(s.inertia0.xyz, s.inertia1.xyz, s.inertia2.xyz), bodyW);
    else
#endif
        for (uint i = 0u; i < 3u; ++i) bodyL[i] = bodyW[i] / s.mass[i + 1u];
    const float3 momentum = rotate(q, bodyL);
    const float4 derivative = float4(q.w * w + cross(w, q.xyz), -dot(w, q.xyz));
    b.orientation = normalize(q + (0.5f * dt) * derivative);
    b.angularVelocity.xyz = inertia(b, s, momentum);
}

#if JOLT_CONTACTS
static const float kContactSlop = 0.002f;
static const uint kPointsPerPair = 4u;

struct CachedContact
{
    float4 localA;
    float4 localB;
    float4 normal; // xyz separating normal, w target separating speed
    float4 impulse;
};
RWStructuredBuffer<CachedContact> gContacts;

uint dominantAxis(float3 v)
{
    v = abs(v);
    return v.x >= v.y && v.x >= v.z ? 0u : (v.y >= v.z ? 1u : 2u);
}

void supportingFace(Body body, float3 extent, float3 direction, out float3 face[4])
{
    const float3 localDirection = unrotate(body.orientation, direction);
    const uint axis = dominantAxis(localDirection);
    const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
    for (uint i = 0u; i < 4u; ++i)
    {
        float3 local = 0.f;
        local[axis] = (localDirection[axis] < 0.f ? -1.f : 1.f) * extent[axis];
        local[u] = (i == 0u || i == 3u ? -1.f : 1.f) * extent[u];
        local[v] = (i < 2u ? -1.f : 1.f) * extent[v];
        face[i] = body.position.xyz + rotate(body.orientation, local);
    }
}

// Clip the incident face in the local frame of the box whose face most closely matches the SAT axis.
uint faceContacts(Body reference, Shape refShape, Body other, Shape otherShape, float3 normal,
    out float3 onRef[4], out float3 onOther[4])
{
    const float3 direction = unrotate(reference.orientation, normal);
    const uint axis = dominantAxis(direction);
    if (abs(direction[axis]) < 0.999f) return 0u; // A separating edge axis uses a single contact.
    const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
    const float faceSign = direction[axis] < 0.f ? -1.f : 1.f;
    const float facePlane = faceSign * refShape.extent[axis];
    float3 face[4];
    supportingFace(other, otherShape.extent.xyz, -normal, face);
    float3 polygon[8], scratch[8];
    for (uint i = 0u; i < 4u; ++i)
        polygon[i] = unrotate(reference.orientation, face[i] - reference.position.xyz);
    uint count = clipBoxFace(polygon, 4u, u, 1.f, refShape.extent[u], scratch);
    count = clipBoxFace(scratch, count, u, -1.f, refShape.extent[u], polygon);
    count = clipBoxFace(polygon, count, v, 1.f, refShape.extent[v], scratch);
    count = clipBoxFace(scratch, count, v, -1.f, refShape.extent[v], polygon);

    float3 candidates[8];
    float depths[8];
    uint kept = 0u;
    for (uint i = 0u; i < count; ++i)
    {
        const float depth = (facePlane - polygon[i][axis]) * faceSign;
        if (depth < -kContactSlop) continue;
        candidates[kept] = polygon[i];
        depths[kept++] = depth;
    }
    uint retained[4];
    const uint contacts = reduceBoxContacts(candidates, depths, kept, direction, retained);
    for (uint i = 0u; i < contacts; ++i)
    {
        float3 point = candidates[retained[i]];
        onOther[i] = reference.position.xyz + rotate(reference.orientation, point);
        point[axis] = facePlane;
        onRef[i] = reference.position.xyz + rotate(reference.orientation, point);
    }
    return contacts;
}

#if HULL_CONTACTS
#include "RenderPasses/Physics/RigidConvexContacts.slangh"
#endif

uint buildContactPoints(Body a, Shape sa, Body b, Shape sb, bool ground,
    out float3 normal, out float3 onA[4], out float3 onB[4])
{
#if HULL_CONTACTS
    if (sa.extent.w == 2.f || sb.extent.w == 2.f)
        return hullContactPoints(a, sa, b, sb, ground, normal, onA, onB);
#endif
    if (ground)
    {
        normal = float3(0.f, -1.f, 0.f);
        float3 face[4];
        uint count = 1u;
        if (sa.extent.w == 1.f) face[0] = a.position.xyz + normal * sa.extent.x;
        else { supportingFace(a, sa.extent.xyz, normal, face); count = 4u; }
        uint written = 0u;
        for (uint i = 0u; i < count; ++i)
        {
            if (face[i].y > gFloor + kContactSlop) continue;
            onA[written] = face[i];
            onB[written++] = float3(face[i].x, gFloor, face[i].z);
        }
        return written;
    }
    float3 point;
    float depth;
    if (!contact(a, sa, b, sb, normal, point, depth)) return 0u;
    if (sa.extent.w == 0.f && sb.extent.w == 0.f)
    {
        const float3 dirA = abs(unrotate(a.orientation, normal));
        const float3 dirB = abs(unrotate(b.orientation, normal));
        const uint count = dirA[dominantAxis(dirA)] >= dirB[dominantAxis(dirB)]
            ? faceContacts(a, sa, b, sb, normal, onA, onB)
            : faceContacts(b, sb, a, sa, -normal, onB, onA);
        if (count > 0u) return count;
    }
    onA[0] = point + 0.5f * depth * normal;
    onB[0] = point - 0.5f * depth * normal;
    return 1u;
}

void applyContactImpulse(inout Body a, Shape sa, float3 armA, inout Body b, Shape sb, float3 armB, float3 impulse)
{
    applyImpulse(a, sa, armA, -impulse);
    applyImpulse(b, sb, armB, impulse);
}

#if XPBD_CONTACTS
#include "RenderPasses/Physics/RigidContactXPBD.slangh"
#else
void refreshPair(inout Body a, Shape sa, inout Body b, Shape sb, uint base, bool ground, float dt)
{
    float3 normal, onA[4], onB[4];
    const uint count = buildContactPoints(a, sa, b, sb, ground, normal, onA, onB);
    CachedContact old[4];
    for (uint k = 0u; k < kPointsPerPair; ++k) old[k] = gContacts[base + k];
    uint reused = 0u;
    for (uint k = 0u; k < kPointsPerPair; ++k)
    {
        CachedContact next = {};
        if (k < count)
        {
            const float3 armA = onA[k] - a.position.xyz;
            const float3 armB = onB[k] - b.position.xyz;
            next.localA = float4(unrotate(a.orientation, armA), 1.f);
            next.localB = float4(unrotate(b.orientation, armB), 0.f);
            const float speed = dot(pointVelocity(b, armB) - pointVelocity(a, armA), normal);
            const float depth = dot(onA[k] - onB[k], normal);
            const float correction = min(3.f, (0.22f / dt) * max(0.f, depth - kContactSlop));
            next.normal = float4(normal, max(correction, speed < -0.5f ? -gRestitution * speed : 0.f));

            // Match anchors in body space, with a stable tie break and no double use.
            uint match = kPointsPerPair;
            float best = 0.0008f;
            for (uint j = 0u; j < kPointsPerPair; ++j)
            {
                if (old[j].localA.w == 0.f || (reused & (1u << j)) != 0u || dot(normal, old[j].normal.xyz) < 0.98f)
                    continue;
                const float3 da = next.localA.xyz - old[j].localA.xyz;
                const float3 db = next.localB.xyz - old[j].localB.xyz;
                const float score = dot(da, da) + dot(db, db);
                if (score < best) { match = j; best = score; }
            }
            if (match < kPointsPerPair)
            {
                reused |= 1u << match;
                next.impulse = old[match].impulse * 0.85f;
                next.impulse.xyz -= dot(next.impulse.xyz, normal) * normal;
                applyContactImpulse(a, sa, armA, b, sb, armB, next.impulse.w * normal + next.impulse.xyz);
            }
        }
        gContacts[base + k] = next;
    }
}

void solvePair(inout Body a, Shape sa, inout Body b, Shape sb, uint base)
{
    for (uint k = 0u; k < kPointsPerPair; ++k)
    {
        CachedContact p = gContacts[base + k];
        if (p.localA.w == 0.f) break;
        const float3 n = p.normal.xyz;
        const float3 armA = rotate(a.orientation, p.localA.xyz);
        const float3 armB = rotate(b.orientation, p.localB.xyz);
        const float speed = dot(pointVelocity(b, armB) - pointVelocity(a, armA), n);
        const float denominator = effectiveMass(a, sa, armA, n) + effectiveMass(b, sb, armB, n);
        const float next = clampedContactImpulse(p.impulse.w, speed, p.normal.w, denominator);
        applyContactImpulse(a, sa, armA, b, sb, armB, (next - p.impulse.w) * n);
        p.impulse.w = next;

        const float3 velocity = pointVelocity(b, armB) - pointVelocity(a, armA);
        const float3 tangent = velocity - dot(velocity, n) * n;
        const float slip = length(tangent);
        float3 friction = p.impulse.xyz;
        if (slip > 1e-6f)
        {
            const float3 direction = tangent / slip;
            friction -= tangent / (effectiveMass(a, sa, armA, direction) + effectiveMass(b, sb, armB, direction));
        }
        const float limit = gFriction * next;
        const float applied = length(friction);
        if (applied > limit) friction *= limit / applied;
        applyContactImpulse(a, sa, armA, b, sb, armB, friction - p.impulse.xyz);
        p.impulse.xyz = friction;
        gContacts[base + k] = p;
    }
}

void solveContacts(float dt)
{
    Shape fixedShape = {};
    Body floor = {};
    floor.orientation.w = 1.f;
    // Each ordered pair owns one stable cache slot; diagonal slots are floor contacts.
    for (uint iteration = 0u; iteration <= gIterations; ++iteration)
    {
        for (uint i = 0u; i < gCount; ++i)
        {
            const Shape sa = gShapes[i];
            Body a = gBodies[i];
            const uint base = kPointsPerPair * (i * gCount + i);
            if (sa.mass.x > 0.f)
            {
                if (iteration == 0u) refreshPair(a, sa, floor, fixedShape, base, true, dt);
                else solvePair(a, sa, floor, fixedShape, base);
            }
            for (uint j = i + 1u; j < gCount; ++j)
            {
                const Shape sb = gShapes[j];
                if (sa.mass.x + sb.mass.x == 0.f) continue;
#if RIGID_JOINTS
                if ((gJointCollisionMasks[i] & (1u << j)) != 0u) continue;
#endif
                Body b = gBodies[j];
                const uint pair = base + kPointsPerPair * (j - i);
                if (iteration == 0u) refreshPair(a, sa, b, sb, pair, false, dt);
                else solvePair(a, sa, b, sb, pair);
                gBodies[j] = b;
            }
            gBodies[i] = a;
        }
#if RIGID_JOINTS
        if (iteration > 0u) solveJoints(dt);
#endif
    }
}
#endif
#endif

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
#if XPBD_CONTACTS
        stepContactXPBD(dt);
#else
        for (uint i = 0u; i < gCount; ++i)
        {
            const Shape shape = gShapes[i];
            if (shape.mass.x == 0.f) continue;
            Body b = gBodies[i];
            integratePose(b, shape, dt);
            gBodies[i] = b;
        }
#if JOLT_CONTACTS
#if RIGID_JOINTS
        for (uint joint = 0u; joint < gJointCount; ++joint) gJointImpulse[joint] = 0.f;
#endif
        solveContacts(dt);
#else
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
#endif
#endif
    }
}
