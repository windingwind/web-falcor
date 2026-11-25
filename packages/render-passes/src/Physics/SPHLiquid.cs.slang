/** Compact-support SPH with deterministic all-pairs passes for bounded particle counts. */
import RenderPasses.Particles.ParticleEmitter;

cbuffer CB
{
    uint gCount;
    uint gWidth;
    uint gHeight;
    uint gSeed;
    uint gBeginStep;
    uint gGateOpen;
    float gSpacing;
    float gSmoothing;
    float gRestDensity;
    float gPressure;
    float gViscosity;
    float gStepSeconds;
    float gGateX;
    float3 gOrigin;
    float3 gGravity;
    float3 gLow;
    float3 gHigh;
};

struct LiquidParticle
{
    float4 position; // xyz, normalized density kernel sum
    float4 previous;
    float4 velocity;
};
RWStructuredBuffer<LiquidParticle> gState;
RWStructuredBuffer<LiquidParticle> gNext;
RWStructuredBuffer<float> gDensity;

[numthreads(64, 1, 1)]
void initialize(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gCount) return;
    const uint3 slot = uint3(i % gWidth, (i / gWidth) % gHeight, i / (gWidth * gHeight));
    const float3 jitter = float3(seededUniform(gSeed, i, 0u), seededUniform(gSeed, i, 1u), seededUniform(gSeed, i, 2u));
    const float3 p = gOrigin + gSpacing * (float3(slot) + 0.03f * (jitter - 0.5f));
    LiquidParticle particle;
    particle.position = particle.previous = float4(p, gRestDensity);
    particle.velocity = 0.f;
    gState[i] = particle;
}

[numthreads(64, 1, 1)]
void density(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gCount) return;
    const float3 a = gState[i].position.xyz;
    const float invH2 = 1.f / (gSmoothing * gSmoothing);
    float sum = 0.f;
    for (uint j = 0u; j < gCount; ++j)
    {
        const float3 d = a - gState[j].position.xyz;
        const float q = max(1.f - dot(d, d) * invH2, 0.f);
        sum += q * q * q;
    }
    gDensity[i] = sum;
}

void wall(inout float p, inout float v, float minimum, float maximum)
{
    if (p < minimum) { p = minimum; v = max(0.f, -0.08f * v); }
    if (p > maximum) { p = maximum; v = min(0.f, -0.08f * v); }
}

[numthreads(64, 1, 1)]
void predict(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gCount) return;
    LiquidParticle result = gState[i];
    const float3 a = result.position.xyz;
    const float densityA = gDensity[i];
    const float pA = max(densityA - gRestDensity, 0.f) / gRestDensity;
    float3 acceleration = gGravity;
    for (uint j = 0u; j < gCount; ++j)
    {
        if (j == i) continue;
        const LiquidParticle neighbour = gState[j];
        const float3 d = a - neighbour.position.xyz;
        const float r2 = dot(d, d);
        if (r2 >= gSmoothing * gSmoothing || r2 <= 1e-12f) continue;
        const float r = sqrt(r2);
        const float q = 1.f - r / gSmoothing;
        const float densityB = gDensity[j];
        const float pB = max(densityB - gRestDensity, 0.f) / gRestDensity;
        // Spiky pressure gradient and a positive viscosity Laplacian, in particle-scaled units.
        acceleration += gPressure * (pA + pB) * q * q * (d / r) / (densityA + densityB);
        acceleration += gViscosity * (neighbour.velocity.xyz - result.velocity.xyz) * q / densityB;
    }

    if (gBeginStep != 0u) result.previous = result.position;
    float3 velocity = result.velocity.xyz + gStepSeconds * acceleration;
    const float speed = length(velocity);
    if (speed > 8.f) velocity *= 8.f / speed;
    float3 position = a + gStepSeconds * velocity;
    const float roomEnd = gGateOpen != 0u ? gHigh.x : gGateX;
    wall(position.x, velocity.x, gLow.x, roomEnd);
    wall(position.y, velocity.y, gLow.y, gHigh.y);
    wall(position.z, velocity.z, gLow.z, gHigh.z);
    result.position = float4(position, densityA);
    result.velocity = float4(velocity, 0.f);
    gNext[i] = result;
}

[numthreads(64, 1, 1)]
void publish(uint3 thread : SV_DispatchThreadID)
{
    if (thread.x < gCount) gState[thread.x] = gNext[thread.x];
}
