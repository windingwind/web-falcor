/**
 * WorldShockwave kernel: per pixel, the camera ray's front and back crossings of the expanding shell
 * (ShockwaveShell.slang) are clipped to the visible surface (posW); the gradient of the shell's refractive index and
 * its density are integrated over them with the midpoint rule. The deflection drives the shared distortion composite
 * (WorldDistortion.slang), and the density path dims the refracted colour and adds the ring glow. A pixel whose visible
 * ray misses the shell, or all pixels while the shell is inactive or without a camera, copy `color` bit for bit.
 */
import RenderPasses.WorldDistortion.WorldDistortion;
import RenderPasses.WorldDistortion.ShockwaveShell;

cbuffer CB
{
    DistortionView gView;
    ShockwaveShell gShell;
    uint gStepCount;
};

Texture2D<float4> gColor;         ///< scene colour (linear)
Texture2D<float4> gPosW;          ///< scene world position; w = 0 without geometry

RWTexture2D<float4> gOutput;
// Declared float4 so the write-only binding takes the bound texture's format (rg32float here).
RWTexture2D<float4> gOffset;      ///< screen shift in pixels (x right, y down)
RWTexture2D<float4> gDeflection;  ///< world deflection in radians (xyz), visible ray length inside the shell (w)

/** Ray integrals over the visible shell crossings. */
struct ShellPath
{
    float3 deflection;  ///< sum of (grad n with its component along the ray removed) * ds
    float density;      ///< integral of p ds, divided by its value for a radial crossing
    float visibleLength; ///< visible ray length inside the shell
};

void writeUndistorted(uint2 pixel)
{
    gOutput[pixel] = gColor[pixel];
    gOffset[pixel] = float4(0.f);
    gDeflection[pixel] = float4(0.f);
}

/** Adds the midpoint-rule integrals over one visible crossing to `path`. */
void integrateCrossing(float3 direction, RayInterval interval, inout ShellPath path)
{
    if (isEmpty(interval)) return;
    const float stepLength = (interval.exit - interval.enter) / float(gStepCount);
    for (uint step = 0; step < gStepCount; step++)
    {
        const float3 position = gView.cameraPosition + (interval.enter + (float(step) + 0.5f) * stepLength) * direction;
        const float3 gradient = shellIndexGradient(gShell, position);
        path.deflection += (gradient - dot(gradient, direction) * direction) * stepLength;
        path.density += shellDensity(gShell, position) * stepLength;
    }
    path.visibleLength += interval.exit - interval.enter;
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gView.frameDim)) return;
    if (gView.hasCamera == 0 || gShell.active == 0)
    {
        writeUndistorted(pixel);
        return;
    }

    const float3 direction = pixelRayDirection(gView, pixel);
    const float visibleDistance = sceneDistance(gView, gPosW[pixel]);
    const ShellCrossings crossings = shellCrossings(gShell, gView.cameraPosition, direction);
    const RayInterval front = clipToScene(crossings.front, visibleDistance);
    const RayInterval back = clipToScene(crossings.back, visibleDistance);
    if (isEmpty(front) && isEmpty(back))
    {
        writeUndistorted(pixel);
        return;
    }

    ShellPath path = { float3(0.f), 0.f, 0.f };
    integrateCrossing(direction, front, path);
    integrateCrossing(direction, back, path);
    path.density /= kShellProfileIntegral * gShell.halfThickness;

    const float2 offset = screenOffset(gView, path.deflection);
    const float blurRadius = gView.shimmerBlur * saturate(path.density);
    const float entryDistance = isEmpty(front) ? back.enter : front.enter;
    const float4 seen = distortedColor(gView, gColor, gPosW, pixel, offset, blurRadius, entryDistance);
    // Beer-Lambert dimming by the shell's density along the ray, then its glow, both scaled by the fade.
    const float transmittance = exp(-gShell.attenuation * gShell.fade * path.density);
    const float3 glow = gShell.ringColour * (gShell.fade * path.density);
    gOutput[pixel] = float4(seen.rgb * transmittance + glow, seen.a);
    gOffset[pixel] = float4(offset, 0.f, 0.f);
    gDeflection[pixel] = float4(path.deflection, path.visibleLength);
}
