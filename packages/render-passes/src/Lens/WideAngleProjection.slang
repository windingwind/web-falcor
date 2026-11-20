/**
 * Wide-angle lens math for TrueWideAngleProjection.cs.slang: angle-to-radius mappings, the image circle, the ray
 * direction of a pixel and the cube face lookup. Mirrors WideAngleProjection.ts, the CPU reference the tests use.
 *
 * Angles are measured from the optical axis; a normalized image radius of 1 is the edge of the field of view (the
 * image circle). Directions are in the main camera's frame: +x right, +y up, -z forward.
 */

/** Values of LensProjection in WideAngleProjection.ts. */
static const uint kProjectionEquidistant = 0;
static const uint kProjectionStereographic = 1;
static const uint kProjectionEquisolid = 2;
static const uint kProjectionRectilinear = 3;

/** Faces of the cube around the camera, in CubeFace order (+X, -X, +Y, -Y, +Z, -Z). */
static const uint kCubeFaceCount = 6;

/** Angle off the optical axis of the ray at normalized image radius `radius` in [0, 1] (angleFromRadius). */
float angleFromRadius(uint projection, float radius, float halfFieldOfView)
{
    switch (projection)
    {
    case kProjectionStereographic:
        return 2.f * atan(radius * tan(0.5f * halfFieldOfView));
    case kProjectionEquisolid:
        // The clamp only absorbs float rounding at the rim of a 360 degree image (sin(pi / 2) = 1).
        return 2.f * asin(min(radius * sin(0.5f * halfFieldOfView), 1.f));
    case kProjectionRectilinear:
        return atan(radius * tan(halfFieldOfView));
    default:
        return radius * halfFieldOfView;
    }
}

/**
 * Ray direction through the centre of `pixel`, or false outside the image circle (pixelDirection). `circleRadius` is
 * the image circle's radius in pixels; image up is the camera's up, image rows grow downwards.
 */
bool pixelDirection(uint2 pixel, float2 imageSize, float circleRadius, uint projection, float halfFieldOfView, out float3 direction)
{
    const float2 offset = float2(pixel.x + 0.5f - 0.5f * imageSize.x, 0.5f * imageSize.y - (pixel.y + 0.5f));
    const float distance = length(offset);
    direction = float3(0.f, 0.f, -1.f);
    if (distance > circleRadius) return false;
    // The centre pixel of an odd-sized image looks straight ahead.
    if (distance == 0.f) return true;
    const float theta = angleFromRadius(projection, distance / circleRadius, halfFieldOfView);
    direction = float3(sin(theta) * offset / distance, -cos(theta));
    return true;
}

/** The cube face that sees `direction`: the face of its largest axis, ties going to x, then y (cubeFaceLookup). */
uint selectCubeFace(float3 direction)
{
    const float3 magnitude = abs(direction);
    if (magnitude.x >= magnitude.y && magnitude.x >= magnitude.z) return direction.x < 0.f ? 1 : 0;
    if (magnitude.y >= magnitude.z) return direction.y < 0.f ? 3 : 2;
    return direction.z < 0.f ? 5 : 4;
}

/**
 * Texture coordinate of `direction` on the face with basis (right, up, forward), rendered with
 * tan(fov / 2) = faceTanHalfFov. The 90 degree face lies inside the guard band, so bilinear taps stay on rendered texels.
 */
float2 cubeFaceTexCoord(float3 direction, float3 right, float3 up, float3 forward, float faceTanHalfFov)
{
    const float depth = dot(direction, forward);
    const float2 faceXY = float2(dot(direction, right), dot(direction, up)) / depth;
    // Face device coordinates have y up; texture rows grow downwards.
    return float2(0.5f + 0.5f * faceXY.x / faceTanHalfFov, 0.5f - 0.5f * faceXY.y / faceTanHalfFov);
}
