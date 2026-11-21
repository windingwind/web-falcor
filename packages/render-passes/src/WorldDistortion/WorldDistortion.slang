/**
 * Shared shader side of the world-anchored distortion passes (WorldHeatHaze, WorldShockwave): the pixel-centre camera
 * ray, the scene distance a ray may travel before it reaches the visible surface, ray-sphere intersection, and the
 * distortion composite that turns a world-space ray deflection into a screen-space colour lookup.
 *
 * Model: a pass integrates the gradient of a refractive-index perturbation n(x) along the visible part of the pixel
 * ray, theta = integral of (grad n - (grad n . d) d) ds, which is the ray's change of direction in radians (paraxial
 * approximation, as in a phase screen). The composite reads the colour where the deflected ray would have landed:
 * the pixel shifted by theta projected onto the screen axes and scaled by the focal length in pixels. This treats the
 * background as distant (the shift of a nearby background is overestimated by L / (L - s)), which keeps the shift a
 * function of the world-space ray segment alone. WorldDistortion.ts fills DistortionView and documents the outputs.
 */

/** The camera of one frame in the form the distortion kernels need; filled by WorldDistortion.ts bindDistortionView. */
struct DistortionView
{
    float3 cameraPosition;
    float focalPixels;   ///< pixels per radian at the frame centre: (H / 2) |W| / |V|
    float3 cameraU;      ///< Falcor camera ray basis: pixel ray = ndc.x U + ndc.y V + W
    uint hasCamera;      ///< 0 = no scene camera: every pixel copies the colour input
    float3 cameraV;
    float maxOffset;     ///< largest screen shift in pixels
    float3 cameraW;
    float shimmerBlur;   ///< blur radius in pixels where a ray crosses the whole distortion volume
    float3 screenRight;  ///< normalize(U)
    uint2 frameDim;
    float3 screenUp;     ///< normalize(V)
};

/** A ray interval [enter, exit]; empty when exit <= enter. */
struct RayInterval
{
    float enter;
    float exit;
};

// Distance written for pixels without geometry: the r channel convention of DepthComposite (finite, so a comparison
// against it never involves an infinity).
static const float kNoSceneDistance = 3.4e38f;
// Blur taps: the centre plus four at the blur radius along the screen axes. Five taps keep the blur cheap; it only
// has to soften the shimmer, not to be a wide Gaussian.
static const uint kBlurTapCount = 5;
static const float2 kBlurTapDirections[kBlurTapCount] = { float2(0.f, 0.f), float2(1.f, 0.f), float2(-1.f, 0.f), float2(0.f, 1.f), float2(0.f, -1.f) };

RayInterval emptyInterval()
{
    RayInterval interval = { 0.f, 0.f };
    return interval;
}

/** Unit direction of the pixel-centre camera ray, as GBufferRaster's centre sample pattern rasterises it. */
float3 pixelRayDirection(DistortionView view, uint2 pixel)
{
    const float2 uv = (float2(pixel) + 0.5f) / float2(view.frameDim);
    const float2 ndc = float2(2.f * uv.x - 1.f, 1.f - 2.f * uv.y);
    return normalize(ndc.x * view.cameraU + ndc.y * view.cameraV + view.cameraW);
}

/** Distance from the camera to the scene point of a GBuffer posW texel; kNoSceneDistance without geometry. */
float sceneDistance(DistortionView view, float4 positionW)
{
    return positionW.w == 0.f ? kNoSceneDistance : length(positionW.xyz - view.cameraPosition);
}

/** The part of a ray (unit direction) inside a sphere, clipped to start at the camera. */
RayInterval intersectSphere(float3 origin, float3 direction, float3 center, float radius)
{
    const float3 toOrigin = origin - center;
    const float halfB = dot(toOrigin, direction);
    const float c = dot(toOrigin, toOrigin) - radius * radius;
    const float discriminant = halfB * halfB - c;
    if (!(discriminant > 0.f)) return emptyInterval();
    const float root = sqrt(discriminant);
    RayInterval interval = { max(-halfB - root, 0.f), -halfB + root };
    return interval;
}

/** A ray interval clipped to end at the visible surface. */
RayInterval clipToScene(RayInterval interval, float visibleDistance)
{
    RayInterval clipped = { interval.enter, min(interval.exit, visibleDistance) };
    return clipped;
}

bool isEmpty(RayInterval interval)
{
    return !(interval.exit > interval.enter);
}

/** Screen shift in pixels (x right, y down) of a world-space deflection, clamped to maxOffset. */
float2 screenOffset(DistortionView view, float3 deflection)
{
    // Screen y runs down while V points up.
    const float2 offset = view.focalPixels * float2(dot(deflection, view.screenRight), -dot(deflection, view.screenUp));
    const float magnitude = sqrt(dot(offset, offset));
    return magnitude > view.maxOffset ? offset * (view.maxOffset / magnitude) : offset;
}

/**
 * True when a texel shows something nearer than `entryDistance`, i.e. in front of the distortion volume: refracted
 * light cannot come from it, and reading it would smear an occluder into the distortion.
 */
bool isInFront(DistortionView view, Texture2D<float4> positionW, int2 texel, float entryDistance)
{
    return sceneDistance(view, positionW[texel]) < entryDistance;
}

/**
 * Bilinear colour at a continuous pixel position (pixel centres at integer + 0.5), clamped to the frame. Returns false
 * when one of the four texels lies in front of the distortion volume.
 */
bool bilinearBehind(
    DistortionView view,
    Texture2D<float4> color,
    Texture2D<float4> positionW,
    float2 position,
    float entryDistance,
    out float3 value
)
{
    const float2 texelSpace = position - 0.5f;
    const float2 base = floor(texelSpace);
    const float2 weight = texelSpace - base;
    const int2 maximum = int2(view.frameDim) - 1;
    const int2 texel00 = clamp(int2(base), int2(0), maximum);
    const int2 texel11 = clamp(int2(base) + 1, int2(0), maximum);
    const int2 texel10 = int2(texel11.x, texel00.y);
    const int2 texel01 = int2(texel00.x, texel11.y);
    value = float3(0.f);
    if (isInFront(view, positionW, texel00, entryDistance) || isInFront(view, positionW, texel10, entryDistance) ||
        isInFront(view, positionW, texel01, entryDistance) || isInFront(view, positionW, texel11, entryDistance))
        return false;
    const float3 top = lerp(color[texel00].rgb, color[texel10].rgb, weight.x);
    const float3 bottom = lerp(color[texel01].rgb, color[texel11].rgb, weight.x);
    value = lerp(top, bottom, weight.y);
    return true;
}

/**
 * The distortion composite: the colour of `pixel` seen through a volume entered at `entryDistance` along its ray,
 * shifted by `offset` pixels and blurred over `blurRadius` pixels. Taps that would read something in front of the
 * volume are dropped; when the centre tap is dropped the pixel keeps its own colour. A zero shift without blur copies
 * the pixel bit for bit. Alpha is always the pixel's own.
 */
float4 distortedColor(
    DistortionView view,
    Texture2D<float4> color,
    Texture2D<float4> positionW,
    uint2 pixel,
    float2 offset,
    float blurRadius,
    float entryDistance
)
{
    const float4 source = color[pixel];
    if (all(offset == 0.f) && blurRadius == 0.f) return source;
    const float2 center = float2(pixel) + 0.5f + offset;
    float3 sum = float3(0.f);
    float count = 0.f;
    const uint tapCount = blurRadius > 0.f ? kBlurTapCount : 1;
    for (uint tap = 0; tap < tapCount; tap++)
    {
        float3 value;
        if (bilinearBehind(view, color, positionW, center + blurRadius * kBlurTapDirections[tap], entryDistance, value))
        {
            sum += value;
            count += 1.f;
        }
        else if (tap == 0)
            return source;
    }
    return float4(sum / count, source.a);
}
