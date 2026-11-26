/** One thread owns one ParticleRecord. No simulation atomics or inter-particle dependencies. */
import RenderPasses.Particles.ParticleEmitter;

cbuffer CB
{
    uint gCount;
    uint gSeed;
    float3 gOrigin;
    float3 gOriginJitter;
    float3 gVelocity;
    float3 gVelocityJitter;
    float gStepSeconds;
    float3 gGravity;
    float3 gBaffleCenter;
    float3 gBaffleHalfExtent;
    float gRadius;
    float gRestitution;
#if XPBD_PARTICLE_CONTACT
    float gFriction;
#endif
};

RWStructuredBuffer<uint4> gRecords;

// The small separation keeps a following step from treating a resting contact as a new penetration.
static const float kContactSkin = 1e-5f;
// Initial particles live for the entire bounded clip. This field only controls sprite shading.
static const float kLifeSeconds = 3600.f;
static const uint kPositionStream = 0u;
static const uint kVelocityStream = 3u;
static const uint kIdentityStream = 6u;

float3 signedJitter(uint index, uint stream)
{
    return 2.f * float3(
        seededUniform(gSeed, index, stream),
        seededUniform(gSeed, index, stream + 1u),
        seededUniform(gSeed, index, stream + 2u)
    ) - 1.f;
}

[numthreads(64, 1, 1)]
void initialize(uint3 thread : SV_DispatchThreadID)
{
    const uint index = thread.x;
    if (index >= gCount) return;
    const uint slot = index * kRecordStride;
    const float3 origin = gOrigin + gOriginJitter * signedJitter(index, kPositionStream);
    const float3 velocity = gVelocity + gVelocityJitter * signedJitter(index, kVelocityStream);
    gRecords[slot] = asuint(float4(origin, 0.f));
    gRecords[slot + 1u] = asuint(float4(velocity, kLifeSeconds));
    gRecords[slot + 2u] = uint4(asuint(origin), seededHash(gSeed, index, kIdentityStream));
    gRecords[slot + 3u] = uint4(asuint(velocity), 0u);
}

float3 bounce(float3 velocity, float3 normal)
{
    return velocity - (1.f + gRestitution) * min(dot(velocity, normal), 0.f) * normal;
}

/** Closest exit face. Ties use axis order, starting with negative X. */
float3 exitFace(float3 position, float3 low, float3 high, out float faceDistance)
{
    uint faceAxis = 0u;
    float faceSign = -1.f;
    faceDistance = position.x - low.x;
    for (uint axis = 0u; axis < 3u; axis++)
    {
        const float lowDistance = position[axis] - low[axis];
        const float highDistance = high[axis] - position[axis];
        if (lowDistance < faceDistance)
        {
            faceDistance = lowDistance;
            faceAxis = axis;
            faceSign = -1.f;
        }
        if (highDistance < faceDistance)
        {
            faceDistance = highDistance;
            faceAxis = axis;
            faceSign = 1.f;
        }
    }
    float3 normal = 0.f;
    normal[faceAxis] = faceSign;
    return normal;
}

/** Swept point versus expanded box. The expanded box models the configured particle radius. */
bool hitBox(float3 start, float3 delta, float3 low, float3 high, out float hitTime, out float3 normal)
{
    normal = 0.f;
    hitTime = 0.f;
    float exitTime = 1.f;
    for (uint axis = 0u; axis < 3u; axis++)
    {
        if (delta[axis] == 0.f)
        {
            if (start[axis] < low[axis] || start[axis] > high[axis]) return false;
            continue;
        }
        const float timeLow = (low[axis] - start[axis]) / delta[axis];
        const float timeHigh = (high[axis] - start[axis]) / delta[axis];
        const float enterAxis = min(timeLow, timeHigh);
        if (enterAxis > hitTime || (enterAxis == hitTime && all(normal == 0.f)))
        {
            hitTime = enterAxis;
            normal = 0.f;
            normal[axis] = delta[axis] > 0.f ? -1.f : 1.f;
        }
        exitTime = min(exitTime, max(timeLow, timeHigh));
        if (exitTime < hitTime) return false;
    }
    return dot(delta, normal) < 0.f;
}

#if XPBD_PARTICLE_CONTACT
// Newton's hard normal projection and Coulomb-limited tangential displacement.
// Use the pre-impact normal speed for restitution after the projection.
void advanceContactXPBD(inout float3 position, inout float3 velocity, float3 low, float3 high)
{
    if (all(position > low) && all(position < high))
    {
        float depth;
        const float3 normal = exitFace(position, low, high, depth);
        position += (depth + kContactSkin) * normal;
        // A scheduled teleport can overlap an otherwise free particle. Recovery does not impart a kick.
        velocity -= min(0.f, dot(velocity, normal)) * normal;
        position += gStepSeconds * velocity;
        return;
    }

    const float3 delta = velocity * gStepSeconds;
    float time;
    float3 normal;
    if (!hitBox(position, delta, low, high, time, normal))
    {
        position += delta;
        return;
    }

    position += time * delta + kContactSkin * normal;
    const float remaining = (1.f - time) * gStepSeconds;
    const float incoming = dot(velocity, normal);
    const float3 tangent = velocity - incoming * normal;
    const float slipSpeed = length(tangent);
    velocity = tangent;
    if (slipSpeed > 0.f)
        velocity *= max(0.f, 1.f - gFriction * (-incoming) / slipSpeed);
    const float threshold = 2.f * length(gGravity) * gStepSeconds;
    if (incoming < -threshold) velocity -= (gRestitution * incoming) * normal;
    position += remaining * velocity;
}
#else
bool exitOverlap(inout float3 position, inout float3 velocity, float3 low, float3 high)
{
    if (!all(position > low) || !all(position < high)) return false;
    float depth;
    const float3 normal = exitFace(position, low, high, depth);
    position += (depth + kContactSkin) * normal;
    velocity = bounce(velocity, normal);
    return true;
}
#endif

[numthreads(64, 1, 1)]
void integrate(uint3 thread : SV_DispatchThreadID)
{
    const uint index = thread.x;
    if (index >= gCount) return;
    const uint slot = index * kRecordStride;
    uint4 record = gRecords[slot];
    const uint4 pose = gRecords[slot + 2u];
    const uint4 motion = gRecords[slot + 3u];
    float3 position = asfloat(pose.xyz);
    float3 velocity = asfloat(motion.xyz) + gGravity * gStepSeconds;
    const float3 extent = gBaffleHalfExtent + gRadius;
    const float3 low = gBaffleCenter - extent;
    const float3 high = gBaffleCenter + extent;
#if XPBD_PARTICLE_CONTACT
    advanceContactXPBD(position, velocity, low, high);
#else
    if (exitOverlap(position, velocity, low, high))
    {
        position += velocity * gStepSeconds;
    }
    else
    {
        const float3 delta = velocity * gStepSeconds;
        float hitTime;
        float3 normal;
        if (hitBox(position, delta, low, high, hitTime, normal))
        {
            position += delta * hitTime + kContactSkin * normal;
            velocity = bounce(velocity, normal);
            position += velocity * (gStepSeconds * (1.f - hitTime));
        }
        else
        {
            position += delta;
        }
    }
#endif
    record.w = asuint(asfloat(record.w) + gStepSeconds);
    gRecords[slot] = record;
    gRecords[slot + 2u] = uint4(asuint(position), pose.w);
    gRecords[slot + 3u] = uint4(asuint(velocity), motion.w);
}
