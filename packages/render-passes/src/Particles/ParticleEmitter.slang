/**
 * ParticleEmitter: the GPU mirror of ParticleEmitter.ts (the emitter-binding hook). That file documents the model:
 * emission events and slots, emission shapes, launch cone and the closed-form motion; every function here has a
 * float64 counterpart of the same name there, which the tests compare against.
 *
 * No state: a particle record is a pure function of the emitter parameters (explicit time, seeds, emitter frame).
 * Original implementation; triangle sampling after Turk (1990), orthonormal basis after Duff et al. (JCGT 2017).
 */
__exported import WebFalcor.SeededNoise;

/** Emission shapes; mirror EmitterShape in ParticleEmitter.ts. */
static const uint kEmitterShapePoint = 0u;
static const uint kEmitterShapeBox = 1u;
static const uint kEmitterShapeMeshSurface = 2u;
/** Most burst events; mirrors kMaximumBursts (packed as two float4 ages and two uint4 seeds). */
static const uint kMaximumBursts = 8u;
/** Below this k a the drag terms use their series; mirrors kDragSeriesThreshold. */
static const float kDragSeriesThreshold = 1e-2f;
static const float kTwoPi = 6.28318530717958647692f;
static const float kTurbulenceFrequencyMinimumFactor = 0.5f;
/** H09 streams of the per-particle random numbers; mirror kStream* in ParticleEmitter.ts. */
static const uint kStreamBirthJitter = 0u;
static const uint kStreamLifetime = 1u;
static const uint kStreamSpeed = 2u;
static const uint kStreamDirectionCos = 3u;
static const uint kStreamDirectionAngle = 4u;
static const uint kStreamPositionX = 5u;
static const uint kStreamPositionY = 6u;
static const uint kStreamPositionZ = 7u;
static const uint kStreamIdentity = 8u;
static const uint kStreamTurbulenceFrequency = 16u;
static const uint kStreamTurbulencePhase = 19u;
/** First identity stream free for the render passes' own per-particle randoms; mirrors kFirstRenderStream. */
static const uint kFirstRenderStream = 32u;
/** uint4 entries per particle record in the record buffer; mirrors kParticleRecordBytes / 16. */
static const uint kRecordStride = 4u;

/** Emission parameters of one frame (bound by ParticleEmitterEvaluator.ts). */
struct ParticleEmitterParams
{
    uint shape;
    uint streamSlots;          ///< ceil(rate * lifetime) + 1, or 0 without a stream.
    uint burstCount;           ///< Particles per burst event.
    uint burstEvents;          ///< Number of burst events.
    uint seed;                 ///< Stream seed.
    uint newestIndex;          ///< floor(time * rate): the newest stream particle.
    float phase;               ///< time - newestIndex / rate, in [0, 1 / rate).
    float inverseRate;         ///< 1 / rate (0 without a stream).
    float lifetime;
    float lifetimeVariation;
    float cosSpread;           ///< cos(spreadAngle).
    float speed;
    float speedVariation;
    uint triangleCount;        ///< Triangles of the MeshSurface instance.
    float3 position;           ///< Emitter-frame origin (Point, Box).
    float3 boxHalfExtent;
    float3 axis;               ///< Unit launch axis in the emitter frame.
    float4 frame0;             ///< Rows of the emitter frame (world transform of the bound instance, or identity).
    float4 frame1;
    float4 frame2;
    float4 burstAges[2];       ///< time - burstTimes[e], e = 4 i + component.
    uint4 burstSeeds[2];       ///< Event seed of burst e.
};

/** Motion parameters (bound by ParticleEmitterEvaluator.ts; render passes bind the same values to re-evaluate motion). */
struct ParticleMotionParams
{
    float3 gravity;
    float drag;
    float3 wind;
    float turbulence;
    float turbulenceFrequency;
};

/** The particle a slot holds; see slotParticle in ParticleEmitter.ts. */
struct SlotParticle
{
    bool alive;
    uint eventSeed;
    uint index;
    uint event;                ///< 0 = stream, 1 + e = burst e.
    float age;
    float lifetime;
};

float burstAge(ParticleEmitterParams emitter, uint event)
{
    return emitter.burstAges[event >> 2u][event & 3u];
}

uint burstSeed(ParticleEmitterParams emitter, uint event)
{
    return emitter.burstSeeds[event >> 2u][event & 3u];
}

float particleLifetime(ParticleEmitterParams emitter, uint eventSeed, uint index)
{
    return emitter.lifetime * (1.f - emitter.lifetimeVariation * seededUniform(eventSeed, index, kStreamLifetime));
}

/** Total slots: the stream's plus burstCount per burst event. */
uint particleSlotCount(ParticleEmitterParams emitter)
{
    return emitter.streamSlots + emitter.burstEvents * emitter.burstCount;
}

SlotParticle slotParticle(ParticleEmitterParams emitter, uint slot)
{
    SlotParticle particle;
    if (slot < emitter.streamSlots)
    {
        particle.eventSeed = emitter.seed;
        particle.event = 0u;
        // Stream particle newestIndex - slot; before time 0 there is none.
        const bool exists = slot <= emitter.newestIndex;
        particle.index = exists ? emitter.newestIndex - slot : 0u;
        particle.lifetime = particleLifetime(emitter, particle.eventSeed, particle.index);
        particle.age = emitter.phase + (float(slot) - seededUniform(particle.eventSeed, particle.index, kStreamBirthJitter)) * emitter.inverseRate;
        particle.alive = exists && particle.age >= 0.f && particle.age < particle.lifetime;
        return particle;
    }
    const uint burstSlot = slot - emitter.streamSlots;
    const uint event = burstSlot / emitter.burstCount;
    particle.index = burstSlot - event * emitter.burstCount;
    particle.event = 1u + event;
    particle.eventSeed = burstSeed(emitter, event);
    particle.lifetime = particleLifetime(emitter, particle.eventSeed, particle.index);
    particle.age = burstAge(emitter, event);
    particle.alive = particle.age >= 0.f && particle.age < particle.lifetime;
    return particle;
}

/** Tangent and bitangent of a unit normal (Duff et al. 2017); mirrors orthonormalBasis. */
void orthonormalBasis(float3 normal, out float3 tangent, out float3 bitangent)
{
    const float sign = normal.z >= 0.f ? 1.f : -1.f;
    const float a = -1.f / (sign + normal.z);
    const float b = normal.x * normal.y * a;
    tangent = float3(1.f + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
    bitangent = float3(b, sign + normal.y * normal.y * a, -normal.y);
}

/** A direction uniform in the cone of half-angle acos(cosSpread) around the unit axis; mirrors coneDirection. */
float3 coneDirection(float3 axis, float cosSpread, float uCos, float uAngle)
{
    const float cosTheta = 1.f - uCos * (1.f - cosSpread);
    const float sinTheta = sqrt(max(1.f - cosTheta * cosTheta, 0.f));
    const float phi = kTwoPi * uAngle;
    float3 tangent, bitangent;
    orthonormalBasis(axis, tangent, bitangent);
    return axis * cosTheta + tangent * (sinTheta * cos(phi)) + bitangent * (sinTheta * sin(phi));
}

float3 emitterFramePoint(ParticleEmitterParams emitter, float3 local)
{
    const float4 homogeneous = float4(local, 1.f);
    return float3(dot(emitter.frame0, homogeneous), dot(emitter.frame1, homogeneous), dot(emitter.frame2, homogeneous));
}

float3 emitterFrameVector(ParticleEmitterParams emitter, float3 local)
{
    return float3(dot(emitter.frame0.xyz, local), dot(emitter.frame1.xyz, local), dot(emitter.frame2.xyz, local));
}

/** Launch velocity along a cone around the unit `axis` (world space); mirrors the end of particleBirth. */
float3 launchVelocity(ParticleEmitterParams emitter, float3 axis, uint eventSeed, uint index)
{
    const float3 direction = coneDirection(
        axis, emitter.cosSpread, seededUniform(eventSeed, index, kStreamDirectionCos), seededUniform(eventSeed, index, kStreamDirectionAngle));
    const float speed = emitter.speed * (1.f + emitter.speedVariation * (2.f * seededUniform(eventSeed, index, kStreamSpeed) - 1.f));
    return direction * speed;
}

/** Birth position of a Point or Box particle in world space. */
float3 volumeBirthPosition(ParticleEmitterParams emitter, uint eventSeed, uint index)
{
    float3 local = emitter.position;
    if (emitter.shape == kEmitterShapeBox)
    {
        const float3 unit = float3(
            seededUniform(eventSeed, index, kStreamPositionX), seededUniform(eventSeed, index, kStreamPositionY),
            seededUniform(eventSeed, index, kStreamPositionZ));
        local = emitter.position + (2.f * unit - 1.f) * emitter.boxHalfExtent;
    }
    return emitterFramePoint(emitter, local);
}

/** Launch axis of a Point or Box particle in world space. */
float3 volumeLaunchAxis(ParticleEmitterParams emitter)
{
    return normalize(emitterFrameVector(emitter, emitter.axis));
}

/** Identity hash of a particle: the seed of its render-side randoms seededUniform(identity, 0, stream). */
uint particleIdentity(uint eventSeed, uint index)
{
    return seededHash(eventSeed, index, kStreamIdentity);
}

/** E, T and S of the closed-form drag motion; mirrors dragTerms. */
void dragTerms(float drag, float age, out float decay, out float travel, out float fall)
{
    const float product = drag * age;
    decay = exp(-product);
    if (product < kDragSeriesThreshold)
    {
        travel = age * (1.f - product / 2.f + product * product / 6.f - product * product * product / 24.f);
        fall = age * age * (0.5f - product / 6.f + product * product / 24.f - product * product * product / 120.f);
        return;
    }
    travel = (1.f - decay) / drag;
    fall = (age - travel) / drag;
}

/** Per-axis angular frequency and phase of the turbulence wobble of a particle. */
void turbulenceWave(ParticleMotionParams motion, uint identity, out float3 angularFrequency, out float3 phase)
{
    for (uint axis = 0u; axis < 3u; axis++)
    {
        const float frequencyFactor = kTurbulenceFrequencyMinimumFactor + seededUniform(identity, 0u, kStreamTurbulenceFrequency + axis);
        angularFrequency[axis] = kTwoPi * motion.turbulenceFrequency * frequencyFactor;
        phase[axis] = kTwoPi * seededUniform(identity, 0u, kStreamTurbulencePhase + axis);
    }
}

/** Position of a particle at age `age` (closed form, see ParticleEmitter.ts); mirrors particleMotion. */
float3 particlePosition(ParticleMotionParams motion, float3 birthPosition, float3 birthVelocity, uint identity, float age)
{
    float decay, travel, fall;
    dragTerms(motion.drag, age, decay, travel, fall);
    float3 angularFrequency, phase;
    turbulenceWave(motion, identity, angularFrequency, phase);
    return birthPosition + birthVelocity * travel + motion.wind * (age - travel) + motion.gravity * fall
        + motion.turbulence * (sin(angularFrequency * age + phase) - sin(phase));
}

/** Velocity of a particle at age `age`; mirrors particleMotion. */
float3 particleVelocity(ParticleMotionParams motion, float3 birthVelocity, uint identity, float age)
{
    float decay, travel, fall;
    dragTerms(motion.drag, age, decay, travel, fall);
    float3 angularFrequency, phase;
    turbulenceWave(motion, identity, angularFrequency, phase);
    return birthVelocity * decay + motion.wind * (1.f - decay) + motion.gravity * travel
        + motion.turbulence * angularFrequency * cos(angularFrequency * age + phase);
}

/**
 * One particle record as stored in the record buffer (kRecordStride uint4 per slot; floats as their bits):
 *   [0] birth position (world), age at the evaluated time
 *   [1] birth velocity (world), lifetime (0 = empty slot)
 *   [2] position at the evaluated time, identity hash (uint)
 *   [3] velocity at the evaluated time, emission event (uint: 0 = stream, 1 + e = burst e)
 */
struct ParticleRecord
{
    float3 birthPosition;
    float age;
    float3 birthVelocity;
    float lifetime;
    float3 position;
    uint identity;
    float3 velocity;
    uint event;

    /** True when the slot holds a live particle. */
    bool alive()
    {
        return lifetime > 0.f;
    }
};

ParticleRecord loadParticleRecord(StructuredBuffer<uint4> records, uint slot)
{
    const float4 birth = asfloat(records[kRecordStride * slot]);
    const float4 launch = asfloat(records[kRecordStride * slot + 1u]);
    const uint4 now = records[kRecordStride * slot + 2u];
    const uint4 motion = records[kRecordStride * slot + 3u];
    ParticleRecord record;
    record.birthPosition = birth.xyz;
    record.age = birth.w;
    record.birthVelocity = launch.xyz;
    record.lifetime = launch.w;
    record.position = asfloat(now.xyz);
    record.identity = now.w;
    record.velocity = asfloat(motion.xyz);
    record.event = motion.w;
    return record;
}

/** Per-particle uniform in [0, 1) of a render pass, keyed by the particle's identity and a stream >= kFirstRenderStream. */
float particleUniform(ParticleRecord record, uint stream)
{
    return seededUniform(record.identity, 0u, stream);
}
