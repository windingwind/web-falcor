/**
 * WorldHeatHaze kernel: per pixel, the camera ray is clipped to the hot region (HeatHazeField.slang) and to the visible
 * surface (posW), the gradient of the region's refractive index is integrated over that interval with the midpoint
 * rule, and the deflection drives the shared distortion composite (WorldDistortion.slang). A pixel whose visible ray
 * misses the region, or all pixels when strength is 0 or there is no camera, copy `color` bit for bit.
 */
import RenderPasses.WorldDistortion.WorldDistortion;
import RenderPasses.WorldDistortion.HeatHazeField;

cbuffer CB
{
    DistortionView gView;
    HeatHazeField gField;
    uint gStepCount;
    float gRegionDiameter;   ///< 2 * largest half extent: the ray length that earns the full shimmer blur
};

Texture2D<float4> gColor;         ///< scene colour (linear)
Texture2D<float4> gPosW;          ///< scene world position; w = 0 without geometry

RWTexture2D<float4> gOutput;
// Declared float4 so the write-only binding takes the bound texture's format (rg32float here).
RWTexture2D<float4> gOffset;      ///< screen shift in pixels (x right, y down)
RWTexture2D<float4> gDeflection;  ///< world deflection in radians (xyz), visible ray length inside the region (w)

void writeUndistorted(uint2 pixel)
{
    gOutput[pixel] = gColor[pixel];
    gOffset[pixel] = float4(0.f);
    gDeflection[pixel] = float4(0.f);
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gView.frameDim)) return;
    if (gView.hasCamera == 0 || gField.strength == 0.f)
    {
        writeUndistorted(pixel);
        return;
    }

    const float3 direction = pixelRayDirection(gView, pixel);
    const float visibleDistance = sceneDistance(gView, gPosW[pixel]);
    const RayInterval interval = clipToScene(heatHazeRegionInterval(gField, gView.cameraPosition, direction), visibleDistance);
    if (isEmpty(interval))
    {
        writeUndistorted(pixel);
        return;
    }

    // Midpoint rule over the visible interval: theta = sum of (grad n with its component along the ray removed) * ds.
    const float stepLength = (interval.exit - interval.enter) / float(gStepCount);
    float3 deflection = float3(0.f);
    float hotLength = 0.f;
    for (uint step = 0; step < gStepCount; step++)
    {
        const float3 position = gView.cameraPosition + (interval.enter + (float(step) + 0.5f) * stepLength) * direction;
        const float envelope = heatHazeEnvelope(gField, position);
        if (envelope == 0.f) continue;
        const float3 gradient = (gField.strength * envelope) * heatHazeNoiseGradient(gField, position);
        deflection += (gradient - dot(gradient, direction) * direction) * stepLength;
        hotLength += envelope * stepLength;
    }

    const float2 offset = screenOffset(gView, deflection);
    const float blurRadius = gView.shimmerBlur * saturate(hotLength / gRegionDiameter);
    gOutput[pixel] = distortedColor(gView, gColor, gPosW, pixel, offset, blurRadius, interval.enter);
    gOffset[pixel] = float4(offset, 0.f, 0.f);
    gDeflection[pixel] = float4(deflection, interval.exit - interval.enter);
}
