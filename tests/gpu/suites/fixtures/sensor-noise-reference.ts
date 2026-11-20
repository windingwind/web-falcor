/**
 * FROZEN pre-refactor reference of the SensorNoise pass, kept only for the bit-identity test
 * (sensor-noise-bit-identity.gpu.test.ts). Do not edit: the kernel text is byte-identical to
 * packages/render-passes/src/SensorNoise/SensorNoise.cs.slang at stack2 commit d03bc3c5 (git blob kept in
 * kSensorNoiseReferenceBlob, which the test re-hashes), and referenceConstants() repeats that commit's TypeScript
 * clamping and frame-seed arithmetic. The refactored pass must reproduce both bit for bit.
 */

/** Git blob id of SensorNoise.cs.slang at d03bc3c5 (`git rev-parse d03bc3c5:<path>`). */
export const kSensorNoiseReferenceBlob = "bc08524bce16b6e38241b44657b8cb5f981713e3";

/** The pre-refactor kernel, verbatim. */
export const kSensorNoiseReferenceShader = String.raw`
/** A repeatable Gaussian approximation to signal-dependent camera noise. */
cbuffer CB
{
    uint2 gFrameDim;
    float gReadNoise;
    float gShotNoise;
    float gChroma;
    uint gSeed;
};
Texture2D<float4> gSrc;
RWTexture2D<float4> gDst;
RWTexture2D<float4> gResidual;

float uniformNoise(uint value)
{
    value = (value ^ (value >> 16)) * 2246822519u;
    value = (value ^ (value >> 13)) * 3266489917u;
    return (float(value >> 8) + 0.5f) * (1.f / 16777216.f);
}

float gaussianNoise(uint value)
{
    const float first = max(uniformNoise(value), 1e-7f);
    const float second = uniformNoise(value + 104729u);
    return sqrt(-2.f * log(first)) * cos(6.2831853f * second);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gSrc[pixel];
    const uint seed = pixel.x + pixel.y * gFrameDim.x + gSeed * 26699u;
    const float shared = gaussianNoise(seed);
    const float3 independent = float3(gaussianNoise(seed + 31u), gaussianNoise(seed + 71u), gaussianNoise(seed + 101u));
    const float3 variance = gReadNoise * gReadNoise + gShotNoise * max(source.rgb, float3(0.f));
    const float3 noise = sqrt(variance) * lerp(float3(shared), independent, gChroma);
    gDst[pixel] = float4(max(float3(0.f), source.rgb + noise), source.a);
    gResidual[pixel] = float4(noise, dot(variance, float3(0.2126f, 0.7152f, 0.0722f)));
}
`.slice(1);

/** SensorNoise properties as the pre-refactor pass read them. */
export interface ReferenceSensorNoiseProperties {
    readNoise: number;
    shotNoise: number;
    chroma: number;
    seed: number;
    time: number;
    fps: number;
}

/** The pre-refactor pass's defaults. */
export const kReferenceDefaults: ReferenceSensorNoiseProperties = Object.freeze({
    readNoise: 0.015,
    shotNoise: 0.005,
    chroma: 0.3,
    seed: 23,
    time: 0,
    fps: 24,
});

/** Constant-buffer values of the pre-refactor kernel, computed exactly as SensorNoise.execute() did at d03bc3c5. */
export interface ReferenceConstants {
    gReadNoise: number;
    gShotNoise: number;
    gChroma: number;
    gSeed: number;
}

/** The pre-refactor SensorNoise.execute() arithmetic, verbatim. */
export function referenceConstants(parameters: ReferenceSensorNoiseProperties): ReferenceConstants {
    return {
        gReadNoise: Math.max(0, parameters.readNoise),
        gShotNoise: Math.max(0, parameters.shotNoise),
        gChroma: Math.min(Math.max(parameters.chroma, 0), 1),
        gSeed: (parameters.seed + Math.round(parameters.time * parameters.fps) * 7919) >>> 0,
    };
}
