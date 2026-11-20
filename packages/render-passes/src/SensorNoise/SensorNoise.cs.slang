/**
 * SensorNoise kernel: adds the sensor noise model (SensorNoiseModel.slang) to a linear signal and keeps a diagnostic
 * residual (rgb = the noise added before the zero clamp, a = luminance of the nominal noise variance).
 */
import RenderPasses.SensorNoise.SensorNoiseModel;

cbuffer CB
{
    uint2 gFrameDim;
    float gReadNoise;
    float gShotNoise;
    float gChroma;
    uint gSeed; ///< Frame seed (SensorNoiseModel.ts resolveSensorNoise).
};
Texture2D<float4> gSrc;
RWTexture2D<float4> gDst;
RWTexture2D<float4> gResidual;

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gSrc[pixel];
    const uint seed = sensorNoisePixelSeed(pixel, gFrameDim.x, gSeed);
    const SensorNoiseSample noiseSample = sampleSensorNoise(source.rgb, seed, gReadNoise, gShotNoise, gChroma);
    gDst[pixel] = float4(applySensorNoise(source.rgb, noiseSample.noise), source.a);
    gResidual[pixel] = float4(noiseSample.noise, sensorNoiseLuminanceVariance(noiseSample.variance));
}
