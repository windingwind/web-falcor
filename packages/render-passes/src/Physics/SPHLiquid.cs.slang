/** Compact-support SPH with fixed-point state updates for byte-exact replay. */
import WebFalcor.SeededNoise;

cbuffer CB
{
    uint gCount;
    uint gWidth;
    uint gHeight;
    uint gSeed;
    uint gBeginStep;
    uint gGateOpen;
    uint gDensityProjection;
    int gSpacing;
    int gSmoothing;
    uint gRestDensity;
    int gPressure;
    int gViscosity;
    int gStepTicks;
    int gGateX;
    int gWallRestitution;
    uint gWallPressure;
    uint gNeighbourCapacity;
    int3 gOrigin;
    int3 gGravity;
    int3 gLow;
    int3 gHigh;
};

// Position and velocity use 1/4096 metre or metre/second. The public float records
// represent these binary fractions exactly throughout the allowed ±1,000 m domain.
static const int kWorld = 4096;
static const uint kFraction = 1024u;
static const int kMaxSpeed = 8 * kWorld;

struct LiquidParticle
{
    float4 position; // xyz, normalized density kernel sum
    float4 previous;
    float4 velocity;
};
RWStructuredBuffer<LiquidParticle> gState;
RWStructuredBuffer<LiquidParticle> gNext;
RWStructuredBuffer<uint> gDensity;

int3 divideNearest(int3 numerator, int denominator)
{
    return (numerator + sign(numerator) * (denominator / 2)) / denominator;
}

int seedOffset(uint i, uint stream)
{
    return (int(seededHash(gSeed, i, stream) >> 22u) - 512) * 3 * gSpacing / 102400;
}

[numthreads(64, 1, 1)]
void initialize(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gCount) return;
    const int3 slot = int3(i % gWidth, (i / gWidth) % gHeight, i / (gWidth * gHeight));
    const int3 jitter = int3(seedOffset(i, 0u), seedOffset(i, 1u), seedOffset(i, 2u));
    const int3 p = gOrigin + gSpacing * slot + jitter;
    LiquidParticle particle;
    particle.position = particle.previous = float4(float3(p) / float(kWorld), float(gRestDensity) / float(kFraction));
    particle.velocity = 0.f;
    gState[i] = particle;
}

int3 gridPosition(float3 p)
{
    return int3(p * float(kWorld));
}

uint squaredLength(int3 d)
{
    const uint3 a = uint3(abs(d));
    return a.x * a.x + a.y * a.y + a.z * a.z;
}

uint floorRoot(uint value)
{
    // Floating point is only an estimate. Both corrections use exact integer comparisons.
    uint root = uint(sqrt(float(value)));
    while (root + 1u <= value / (root + 1u)) ++root;
    while (root != 0u && root > value / root) --root;
    return root;
}

[numthreads(64, 1, 1)]
void density(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gCount) return;
    const int3 a = gridPosition(gState[i].position.xyz);
    const uint radiusSquared = uint(gSmoothing * gSmoothing);
    // Shift large squared distances before multiplying by 1024, keeping the quotient in u32.
    const uint shift = radiusSquared >= (1u << 22u) ? 5u : 0u;
    uint sum = 0u;
    for (uint j = 0u; j < gCount; ++j)
    {
        const int3 d = a - gridPosition(gState[j].position.xyz);
        if (any(abs(d) >= gSmoothing)) continue;
        const uint squared = squaredLength(d);
        if (squared >= radiusSquared) continue;
        const uint q = kFraction - ((squared >> shift) * kFraction) / (radiusSquared >> shift);
        sum += q * q * q / (kFraction * kFraction);
    }
    gDensity[i] = sum;
}

void wall(inout int p, inout int v, int minimum, int maximum)
{
    if (p < minimum) { p = minimum; v = max(0, -gWallRestitution * v / 1000); }
    if (p > maximum) { p = maximum; v = min(0, -gWallRestitution * v / 1000); }
}

LiquidParticle integrateParticle(LiquidParticle result, int3 start, int3 velocity, uint densityValue)
{
    velocity = clamp(velocity, -kMaxSpeed, kMaxSpeed);
    const uint speedSquared = squaredLength(velocity);
    if (speedSquared > uint(kMaxSpeed * kMaxSpeed))
    {
        const uint root = floorRoot(speedSquared);
        const uint speed = root * root == speedSquared ? root : root + 1u;
        velocity = velocity * kMaxSpeed / int(speed);
    }
    int3 position = start + divideNearest(velocity * gStepTicks, 32768);
    const int roomEnd = gGateOpen != 0u ? gHigh.x : gGateX;
    wall(position.x, velocity.x, gLow.x, roomEnd);
    wall(position.y, velocity.y, gLow.y, gHigh.y);
    wall(position.z, velocity.z, gLow.z, gHigh.z);
    result.position = float4(float3(position) / float(kWorld), float(densityValue) / float(kFraction));
    result.velocity = float4(float3(velocity) / float(kWorld), 0.f);
    return result;
}

[numthreads(64, 1, 1)]
void predict(uint3 thread : SV_DispatchThreadID)
{
    const uint i = thread.x;
    if (i >= gCount) return;
    LiquidParticle result = gState[i];
    const int3 a = gridPosition(result.position.xyz);
    int3 velocity = gridPosition(result.velocity.xyz);
    const uint densityA = gDensity[i];
    const uint excessA = densityA > gRestDensity ? densityA - gRestDensity : 0u;
    const uint radiusSquared = uint(gSmoothing * gSmoothing);
    int3 acceleration = gGravity / 8;
    for (uint j = 0u; j < gCount; ++j)
    {
        if (j == i) continue;
        const LiquidParticle neighbour = gState[j];
        const int3 d = a - gridPosition(neighbour.position.xyz);
        if (any(abs(d) >= gSmoothing)) continue;
        const uint squared = squaredLength(d);
        if (squared >= radiusSquared || squared == 0u) continue;
        const uint distance = floorRoot(squared);
        const int q = int(kFraction - distance * kFraction / uint(gSmoothing));
        const uint densityB = gDensity[j];
        const uint excessB = densityB > gRestDensity ? densityB - gRestDensity : 0u;
        const int pressureRatio = int((excessA + excessB) * kFraction / (densityA + densityB));
        // Pressure and viscosity coefficients arrive scaled by 256. Reduce after
        // each multiply to preserve the range even when the particles overlap.
        const int excessPressure = gPressure * pressureRatio / int(kFraction);
        const int normalized = excessPressure * int(kFraction) / int(gRestDensity);
        const int pressure = normalized * (q * q / int(kFraction)) / int(kFraction);
        const int3 direction = d * int(kFraction) / int(distance);
        acceleration += pressure * direction / 512;
        const int viscosity = gViscosity * q / int(kFraction);
        acceleration += viscosity * (gridPosition(neighbour.velocity.xyz) - velocity) / int(densityB * 2u);
    }

    if (gBeginStep != 0u) result.previous = result.position;
    // Accumulate in 1/512 acceleration units so 1,024 contributors fit in i32.
    // Clamp before multiplying by the 1/32768-second integration ticks.
    const int3 force = clamp(acceleration, -2000000, 2000000);
    velocity += divideNearest((force / 2) * gStepTicks, 2048);
    gNext[i] = integrateParticle(result, a, velocity, densityA);
}

[numthreads(64, 1, 1)]
void publish(uint3 thread : SV_DispatchThreadID)
{
    if (thread.x < gCount) gState[thread.x] = gNext[thread.x];
}

#if DFSPH
#include "SPHProjection.slangh"
#endif
