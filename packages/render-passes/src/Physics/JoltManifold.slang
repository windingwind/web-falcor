// Adapted from Jolt Physics, copyright (c) 2021 Jorrit Rouwe (MIT).
// See THIRD-PARTY-NOTICES.md and licenses/JoltPhysics-MIT.txt.

/// Convex clipping of one box face against a half-space of the other face.
public uint clipBoxFace(float3 points[8], uint count, uint axis, float sign, float limit, out float3 clipped[8])
{
    uint written = 0u;
    if (count == 0u) return written;
    float3 previous = points[count - 1u];
    float previousDistance = limit - sign * previous[axis];
    for (uint i = 0u; i < count; ++i)
    {
        const float3 current = points[i];
        const float distance = limit - sign * current[axis];
        if (distance != 0.f && previousDistance != 0.f && (previousDistance < 0.f) != (distance < 0.f))
            clipped[written++] = lerp(previous, current, previousDistance / (previousDistance - distance));
        if (distance >= 0.f)
            clipped[written++] = current;
        previous = current;
        previousDistance = distance;
    }
    return written;
}

/// Keep two separated contacts and the farthest contacts on either side of their line.
public uint reduceBoxContacts(float3 points[8], float depths[8], uint count, float3 normal, out uint retained[4])
{
    if (count <= 4u)
    {
        for (uint i = 0u; i < count; ++i) retained[i] = i;
        return count;
    }

    float3 projected[8];
    uint first = 0u;
    float best = -1.f;
    for (uint i = 0u; i < count; ++i)
    {
        projected[i] = points[i] - dot(points[i], normal) * normal;
        const float weight = max(1e-6f, depths[i] * depths[i]);
        const float score = max(1e-6f, dot(projected[i], projected[i])) * weight;
        if (score > best) { first = i; best = score; }
    }
    uint second = first == 0u ? 1u : 0u;
    best = -1.f;
    for (uint i = 0u; i < count; ++i)
    {
        if (i == first) continue;
        const float3 separation = projected[i] - projected[first];
        const float weight = max(1e-6f, depths[i] * depths[i]);
        const float score = dot(separation, separation) * weight;
        if (score > best) { second = i; best = score; }
    }
    uint left = count;
    uint right = count;
    float low = 0.f;
    float high = 0.f;
    const float3 side = cross(projected[second] - projected[first], normal);
    for (uint i = 0u; i < count; ++i)
    {
        if (i == first || i == second) continue;
        const float distance = dot(side, projected[i] - projected[first]);
        if (distance < low) { left = i; low = distance; }
        if (distance > high) { right = i; high = distance; }
    }
    uint written = 0u;
    retained[written++] = first;
    if (left != count) retained[written++] = left;
    retained[written++] = second;
    if (right != count) retained[written++] = right;
    return written;
}

public float clampedContactImpulse(float previous, float speed, float target, float inverseEffectiveMass)
{
    return max(0.f, previous + (target - speed) / inverseEffectiveMass);
}
