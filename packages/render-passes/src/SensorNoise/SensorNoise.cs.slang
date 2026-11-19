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
