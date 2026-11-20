/**
 * WaterSurface wave model: a sum of directional Gerstner waves on the water plane (see WaterWaves.ts, which holds the
 * CPU form of the same functions and the derivation). The host fills WaterWaveSet from the resolved waves.
 */

/** Most waves one surface sums; mirrors kMaxWaterWaves in WaterWaves.ts. */
static const uint kMaxWaterWaves = 8;

/** The waves in effect for one frame. */
struct WaterWaveSet
{
    float4 shape[kMaxWaterWaves];  ///< planar direction (x along tangent, y along bitangent), wavenumber k, amplitude A
    float4 motion[kMaxWaterWaves]; ///< phase speed c, phase offset phi (radians), Gerstner steepness Q, unused
    uint count;
    float time;                    ///< seconds (the explicit frame time)
};

/** Orthonormal frame of the water plane (Ripples' basis for the same up axis). */
struct WaterPlaneFrame
{
    float3 up;
    float level;                   ///< plane height along up
    float3 tangent;
    float3 bitangent;
};

/** Height and unit normal of the surface at one planar position. */
struct WaterWaveSample
{
    float height;
    float3 normal;
};

/** Phase theta = k (D . q - c t) + phi of wave `index`. */
float wavePhase(WaterWaveSet waves, uint index, float2 planar)
{
    const float4 shape = waves.shape[index];
    const float4 motion = waves.motion[index];
    return shape.z * (dot(shape.xy, planar) - motion.x * waves.time) + motion.y;
}

/** Wave height above the mean level at a planar position: sum A sin(theta). */
float waterWaveHeight(WaterWaveSet waves, float2 planar)
{
    float height = 0.f;
    for (uint index = 0; index < waves.count; index++)
        height += waves.shape[index].w * sin(wavePhase(waves, index, planar));
    return height;
}

/** Height and Gerstner normal: normalize(up (1 - sum Q k A sin) - sum k A cos (D.x tangent + D.y bitangent)). */
WaterWaveSample evaluateWaterWaves(WaterWaveSet waves, WaterPlaneFrame frame, float2 planar)
{
    float height = 0.f;
    float upTerm = 1.f;
    float2 slope = float2(0.f);
    for (uint index = 0; index < waves.count; index++)
    {
        const float4 shape = waves.shape[index];
        const float theta = wavePhase(waves, index, planar);
        const float steepSlope = shape.z * shape.w;
        height += shape.w * sin(theta);
        upTerm -= waves.motion[index].z * steepSlope * sin(theta);
        slope += steepSlope * cos(theta) * shape.xy;
    }
    WaterWaveSample result;
    result.height = height;
    result.normal = normalize(frame.up * upTerm - frame.tangent * slope.x - frame.bitangent * slope.y);
    return result;
}
