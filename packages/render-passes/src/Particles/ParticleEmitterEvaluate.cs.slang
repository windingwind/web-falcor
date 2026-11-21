/**
 * ParticleEmitter evaluation kernels (bound by ParticleEmitterEvaluator.ts): one particle record per emitter slot at the
 * explicit time, the shared input of the emitter-driven particle passes. ParticleEmitter.slang has the model.
 *
 * Entry points, in frame order:
 *   surfaceAreas  (per triangle, MeshSurface only): world-space area of each triangle of the bound mesh instance at its
 *                 current pose.
 *   surfacePrefix (one thread, MeshSurface only)  : inclusive prefix sums of the areas in index order, in place. A single
 *                 thread keeps the float summation order fixed, so the CDF has the same bits on every run.
 *   evaluate      (per slot)                      : which particle the slot holds, its birth and its state now.
 * With PARTICLE_EMITTER_SCENE (an emitter bound to scene instance gInstance: node binding or MeshSurface) the kernels get
 * the scene defines and read the instance's current world matrix (the emitter frame) and triangles through gScene, so
 * the emitter follows the instance's animation; world-space emitters compile without the scene and use the bound frame.
 */
#ifndef PARTICLE_EMITTER_SCENE
#define PARTICLE_EMITTER_SCENE 0
#endif

import RenderPasses.Particles.ParticleEmitter;

#if PARTICLE_EMITTER_SCENE
import Scene.Scene;
#endif

cbuffer CB
{
    ParticleEmitterParams gEmitter;
    ParticleMotionParams gMotion;
    uint gInstance;            ///< Bound scene instance (PARTICLE_EMITTER_SCENE only).
};

RWStructuredBuffer<float> gTriangleCdf;     ///< Per triangle of the MeshSurface instance: area, then inclusive prefix sum.
RWStructuredBuffer<uint4> gRecords;         ///< kRecordStride uint4 per slot (ParticleRecord bits).

#if PARTICLE_EMITTER_SCENE
GeometryInstanceID boundInstance()
{
    GeometryInstanceID instance;
    instance.index = gInstance;
    return instance;
}

[numthreads(64, 1, 1)]
void surfaceAreas(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint triangle = dispatchThread.x;
    if (triangle >= gEmitter.triangleCount) return;
    gTriangleCdf[triangle] = gScene.getFaceAreaW(boundInstance(), triangle);
}
#endif

[numthreads(1, 1, 1)]
void surfacePrefix(uint3 dispatchThread: SV_DispatchThreadID)
{
    float total = 0.f;
    for (uint triangle = 0u; triangle < gEmitter.triangleCount; triangle++)
    {
        total += gTriangleCdf[triangle];
        gTriangleCdf[triangle] = total;
    }
}

/** The first triangle whose inclusive prefix sum exceeds u * total; mirrors sampleCdf. */
uint sampleTriangle(float u)
{
    const float target = u * gTriangleCdf[gEmitter.triangleCount - 1u];
    uint low = 0u;
    uint high = gEmitter.triangleCount - 1u;
    while (low < high)
    {
        const uint middle = (low + high) >> 1u;
        if (gTriangleCdf[middle] > target) high = middle;
        else low = middle + 1u;
    }
    return low;
}

/** The emitter parameters with the emitter frame of this frame: the bound instance's world matrix, if any. */
ParticleEmitterParams currentEmitter()
{
    ParticleEmitterParams emitter = gEmitter;
#if PARTICLE_EMITTER_SCENE
    const float4x4 world = gScene.getWorldMatrix(boundInstance());
    emitter.frame0 = world[0];
    emitter.frame1 = world[1];
    emitter.frame2 = world[2];
#endif
    return emitter;
}

/** Birth position and launch axis (world space) of particle (eventSeed, index); false when it cannot be born. */
bool birthPositionAndAxis(ParticleEmitterParams emitter, uint eventSeed, uint index, out float3 position, out float3 axis)
{
#if PARTICLE_EMITTER_SCENE
    if (emitter.shape == kEmitterShapeMeshSurface)
    {
        position = float3(0.f);
        axis = float3(0.f, 1.f, 0.f);
        // A surface without area has nowhere to emit from.
        if (gEmitter.triangleCount == 0u || !(gTriangleCdf[gEmitter.triangleCount - 1u] > 0.f)) return false;
        const uint triangle = sampleTriangle(seededUniform(eventSeed, index, kStreamPositionX));
        float3 vertices[3];
        gScene.getVertexPositionsW(boundInstance(), triangle, vertices);
        // Uniform point in the triangle (Turk 1990).
        const float root = sqrt(seededUniform(eventSeed, index, kStreamPositionY));
        const float second = seededUniform(eventSeed, index, kStreamPositionZ);
        position = (1.f - root) * vertices[0] + root * (1.f - second) * vertices[1] + root * second * vertices[2];
        axis = normalize(cross(vertices[1] - vertices[0], vertices[2] - vertices[0]));
        return true;
    }
#endif
    position = volumeBirthPosition(emitter, eventSeed, index);
    axis = volumeLaunchAxis(emitter);
    return true;
}

[numthreads(64, 1, 1)]
void evaluate(uint3 dispatchThread: SV_DispatchThreadID)
{
    const uint slot = dispatchThread.x;
    if (slot >= particleSlotCount(gEmitter)) return;
    const uint base = kRecordStride * slot;
    const ParticleEmitterParams emitter = currentEmitter();
    const SlotParticle particle = slotParticle(emitter, slot);
    float3 birthPosition, axis;
    if (!particle.alive || !birthPositionAndAxis(emitter, particle.eventSeed, particle.index, birthPosition, axis))
    {
        // Empty slot: all zero (lifetime 0 marks it).
        for (uint entry = 0u; entry < kRecordStride; entry++) gRecords[base + entry] = uint4(0u);
        return;
    }
    const float3 birthVelocity = launchVelocity(emitter, axis, particle.eventSeed, particle.index);
    const uint identity = particleIdentity(particle.eventSeed, particle.index);
    const float3 position = particlePosition(gMotion, birthPosition, birthVelocity, identity, particle.age);
    const float3 velocity = particleVelocity(gMotion, birthVelocity, identity, particle.age);
    // Stored as bits: the identity hash is an integer, the rest are floats (asuint keeps every bit).
    gRecords[base] = asuint(float4(birthPosition, particle.age));
    gRecords[base + 1u] = asuint(float4(birthVelocity, particle.lifetime));
    gRecords[base + 2u] = uint4(asuint(position), identity);
    gRecords[base + 3u] = uint4(asuint(velocity), particle.event);
}
