/**
 * DepthSensorMap kernel (see DepthSensorMap.ts and docs/depth-sensor-map.md): turns DepthWrite's view depth into the
 * metric depth a depth sensor reports (gDepth) and, optionally, a grey visualisation of it (gVisualization).
 * The conversions mirror DepthSensorMath.ts:
 *  - view depth not finite or <= 0 is background (+inf), the DepthWrite rule;
 *  - ViewDepth mode passes the view depth through unchanged, RayDistance scales it by the length of the pixel-centre
 *    view ray at depth 1;
 *  - a reported value beyond a positive gMaxRange is background ("no return").
 * The visualisation is separate from the data: 1 (white) at gVisNear, 0 at gVisFar, transparent black on background.
 */

// Sensor modes. Values mirror DepthSensorMode in DepthSensorMath.ts.
static const uint kModeViewDepth = 0;
static const uint kModeRayDistance = 1;

// Visualisation mappings. Values mirror DepthSensorVisualization in DepthSensorMath.ts.
static const uint kVisLinear = 0;
static const uint kVisLog = 1;
static const uint kVisInverseDepth = 2;

#ifndef DEPTH_SENSOR_HAS_VISUALIZATION
#error "DepthSensorMap.cs.slang: DEPTH_SENSOR_HAS_VISUALIZATION must be defined"
#endif

/** Exponent bits of a float32; all set means infinity or NaN. */
static const uint kFloatExponentMask = 0x7f800000u;
/** maxRange value that disables the range limit. Mirrors kUnlimitedRange. */
static const float kUnlimitedRange = 0.f;

cbuffer DepthSensorMapCB
{
    uint2 gFrameDim;         ///< Pixels to convert (the size of the input and every output).
    uint gMode;              ///< DepthSensorMode.
    uint gVisMapping;        ///< DepthSensorVisualization.
    float4 gRayProjection;   ///< projMat[0][0], projMat[1][1], projMat[0][2], projMat[1][2] (jitter included).
    float gMaxRange;         ///< Values beyond it are background; kUnlimitedRange disables the limit.
    float gVisNear;          ///< Depth shown white.
    float gVisFar;           ///< Depth shown black.
    float gBackgroundDepth;  ///< +inf; a constant cannot hold it, WGSL rejects non-finite constant expressions.
};

Texture2D<float> gViewDepth;
RWTexture2D<float> gDepth;
#if DEPTH_SENSOR_HAS_VISUALIZATION
RWTexture2D<float4> gVisualization;
#endif

/**
 * True for finite values. Tests the exponent bits instead of isinf/isnan or `x != x`: WGSL lets implementations assume
 * that floating-point values are finite and fold those tests away.
 */
bool isFiniteFloat(const float value)
{
    return (asuint(value) & kFloatExponentMask) != kFloatExponentMask;
}

/** Mirrors rayDistanceFactor() in DepthSensorMath.ts: |view ray at depth 1| through the pixel centre. */
float rayDistanceFactor(const uint2 pixel)
{
    const float2 pixelCentre = float2(pixel) + 0.5f;
    // NDC y points up, pixel rows go down.
    const float ndcX = (2.f * pixelCentre.x) / float(gFrameDim.x) - 1.f;
    const float ndcY = 1.f - (2.f * pixelCentre.y) / float(gFrameDim.y);
    const float slopeX = (ndcX + gRayProjection.z) / gRayProjection.x;
    const float slopeY = (ndcY + gRayProjection.w) / gRayProjection.y;
    return sqrt(slopeX * slopeX + slopeY * slopeY + 1.f);
}

/** Mirrors resolveSensorDepth() in DepthSensorMath.ts. */
float resolveSensorDepth(const uint2 pixel)
{
    const float viewDepth = gViewDepth[pixel];
    if (!isFiniteFloat(viewDepth) || !(viewDepth > 0.f)) return gBackgroundDepth;
    const float depth = gMode == kModeRayDistance ? viewDepth * rayDistanceFactor(pixel) : viewDepth;
    if (gMaxRange > kUnlimitedRange && depth > gMaxRange) return gBackgroundDepth;
    return depth;
}

#if DEPTH_SENSOR_HAS_VISUALIZATION
/** Mirrors visualizationLevel() in DepthSensorMath.ts (finite depths only). */
float visualizationLevel(const float depth)
{
    float level;
    if (gVisMapping == kVisLog)
        level = 1.f - log(depth / gVisNear) / log(gVisFar / gVisNear);
    else if (gVisMapping == kVisInverseDepth)
        level = (1.f / depth - 1.f / gVisFar) / (1.f / gVisNear - 1.f / gVisFar);
    else // kVisLinear
        level = 1.f - (depth - gVisNear) / (gVisFar - gVisNear);
    return saturate(level);
}
#endif

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float depth = resolveSensorDepth(pixel);
    gDepth[pixel] = depth;
#if DEPTH_SENSOR_HAS_VISUALIZATION
    // Background (and "no return") is transparent black, so it never reads as the far end of the grey ramp.
    float4 colour = float4(0.f);
    if (isFiniteFloat(depth))
    {
        const float level = visualizationLevel(depth);
        colour = float4(level, level, level, 1.f);
    }
    gVisualization[pixel] = colour;
#endif
}
