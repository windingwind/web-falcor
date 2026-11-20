/**
 * PlaceableVolume, procedural field kernel: one thread per voxel of the volume's local unit cube writes
 * float4(density, temperature, 0, 0) (the VolumeField layout of VolumeField.ts).
 *
 * Both media are authored shapes driven by seeded value-noise fBm (WebFalcor/SeededNoise.slang lattice hashes) whose
 * domain is advected upwards by riseSpeed * time, so the pattern rises through a fixed envelope; time enters only
 * through gTime, which the pass takes from its `time` property (never the wall clock).
 *  - Smoke: a soft puff. density = envelope(r) * smoothstep(kSmokeNoiseLow, kSmokeNoiseHigh, fbm), with r the
 *    distance from the cube centre in half-extents; temperature = 0.
 *  - Fire: a flame cone standing on the cube's bottom face (local +y is up). The horizontal radius is displaced by the
 *    noise, core = 1 - radius / coneRadius(height); temperature = core * (1 - height) * noise gain; a thin density
 *    (soot) follows the core so the flame darkens what is behind it a little.
 * Original implementation (clean-room); no Shadertoy or NC source adapted.
 */
import WebFalcor.SeededNoise;

cbuffer CB
{
    uint3 gResolution;
    uint gMedium;
    uint gSeed;
    float gTime;
    float gNoiseFrequency;
    float gRiseSpeed;
};

RWTexture3D<float4> gField;

// Mirrors VolumeMedium in PlaceableVolume.ts.
static const uint kMediumFire = 1u;

// fBm: four octaves of value noise, each at twice the frequency and half the amplitude of the previous one (the usual
// 1/f falloff); the weights sum to 1.875, so dividing by it keeps the result in [0, 1).
static const uint kOctaves = 4u;
static const float kLacunarity = 2.f;
static const float kGain = 0.5f;
static const float kFbmNormalisation = 1.f / 1.875f;

// Smoke puff: dense out to 30 % of the half-extent, fading to nothing at the cube's inscribed sphere.
static const float kPuffCoreRadius = 0.3f;
static const float kPuffEdgeRadius = 1.f;
// Noise band mapped to density 0..1: the mean of the fBm is about 0.5, so roughly half the puff carries smoke.
static const float kSmokeNoiseLow = 0.35f;
static const float kSmokeNoiseHigh = 0.7f;

// Fire cone: base radius 0.8 half-extents, tapering linearly to a point at the top face.
static const float kFlameBaseRadius = 0.8f;
// Horizontal displacement of the radius by the noise (half-extents, at full height); larger flickers more.
static const float kFlameTurbulence = 0.6f;
// The noise scales the temperature by kFlameNoiseBias + kFlameNoiseGain * fbm: about 0.4 .. 1.6, the flicker range.
static const float kFlameNoiseBias = 0.4f;
static const float kFlameNoiseGain = 1.2f;
// Soot carried by the flame core, as density.
static const float kFlameSoot = 0.15f;
// Keeps the cone radius positive at the very top.
static const float kMinimumConeRadius = 1e-3f;

/** Value at an integer lattice point: one seeded uniform per cell, octaves on separate streams. */
float latticeValue(int3 cell, uint octave)
{
    const uint cellStream = seededHash(uint(cell.y), uint(cell.z), octave);
    return seededUniform(gSeed, uint(cell.x), cellStream);
}

/** Trilinear value noise with a smoothstep fade, in [0, 1). */
float valueNoise(float3 position, uint octave)
{
    const float3 lattice = floor(position);
    const int3 cell = int3(lattice);
    const float3 fraction = position - lattice;
    const float3 fade = fraction * fraction * (3.f - 2.f * fraction);
    float corners[8];
    for (uint corner = 0u; corner < 8u; corner++)
    {
        const int3 offset = int3(int(corner & 1u), int((corner >> 1u) & 1u), int((corner >> 2u) & 1u));
        corners[corner] = latticeValue(cell + offset, octave);
    }
    const float x00 = lerp(corners[0], corners[1], fade.x);
    const float x10 = lerp(corners[2], corners[3], fade.x);
    const float x01 = lerp(corners[4], corners[5], fade.x);
    const float x11 = lerp(corners[6], corners[7], fade.x);
    return lerp(lerp(x00, x10, fade.y), lerp(x01, x11, fade.y), fade.z);
}

/** Normalised fBm in [0, 1). */
float fbm(float3 position)
{
    float sum = 0.f;
    float amplitude = 1.f;
    float3 p = position;
    for (uint octave = 0u; octave < kOctaves; octave++)
    {
        sum += amplitude * valueNoise(p, octave);
        p *= kLacunarity;
        amplitude *= kGain;
    }
    return sum * kFbmNormalisation;
}

float2 smokeVoxel(float3 local, float noise)
{
    const float radius = length(local * 2.f - 1.f);
    const float envelope = 1.f - smoothstep(kPuffCoreRadius, kPuffEdgeRadius, radius);
    return float2(envelope * smoothstep(kSmokeNoiseLow, kSmokeNoiseHigh, noise), 0.f);
}

float2 fireVoxel(float3 local, float noise)
{
    const float height = local.y;
    const float2 horizontal = local.xz * 2.f - 1.f;
    const float radius = length(horizontal) + (noise - 0.5f) * kFlameTurbulence * height;
    const float coneRadius = max(kFlameBaseRadius * (1.f - height), kMinimumConeRadius);
    const float core = saturate(1.f - radius / coneRadius);
    const float temperature = saturate(core * (1.f - height) * (kFlameNoiseBias + kFlameNoiseGain * noise));
    return float2(kFlameSoot * core, temperature);
}

[numthreads(4, 4, 4)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    if (any(threadId >= gResolution)) return;
    const float3 local = (float3(threadId) + 0.5f) / float3(gResolution);
    // The pattern moves up through the envelope: sample the noise at the position it came from.
    const float3 advected = local * gNoiseFrequency - float3(0.f, gRiseSpeed * gTime, 0.f);
    const float noise = fbm(advected);
    const float2 voxel = gMedium == kMediumFire ? fireVoxel(local, noise) : smokeVoxel(local, noise);
    gField[threadId] = float4(voxel, 0.f, 0.f);
}
