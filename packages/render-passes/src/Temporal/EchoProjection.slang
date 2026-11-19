/**
 * Pinhole camera math shared by the DepthAwareTimeEcho kernels: the view depth of a world position, the world
 * position seen through a texel at a stored view depth, and the projection of a world position into a camera.
 *
 * The rows mirror Camera.getViewMatrix() (world -> view, right-handed, the camera looks down -z) and the symmetric
 * perspective projection of Camera. Sub-pixel camera jitter is not modelled; it moves a reprojected echo by less
 * than half a pixel.
 */

/** One camera as the echo kernels need it; filled by DepthAwareTimeEcho.bindEchoCamera(). */
struct EchoCamera
{
    float4 viewRow0;   ///< First world-to-view row: the camera's right axis, translation in w.
    float4 viewRow1;   ///< Second row: the camera's up axis.
    float4 viewRow2;   ///< Third row: the camera's backward axis (points in front have negative view z).
    float2 tanHalfFov; ///< Tangents of half the horizontal and vertical field of view.
};

/** Distance in front of the camera along its view axis; positive for points in front of it. */
float viewDepth(EchoCamera camera, float3 positionW)
{
    return -(dot(camera.viewRow2.xyz, positionW) + camera.viewRow2.w);
}

/** The world position seen through texture coordinate `uv` at view depth `depth`. */
float3 reconstructPosition(EchoCamera camera, float2 uv, float depth)
{
    // Device coordinates have y up, texture rows grow downwards.
    const float2 deviceXY = float2(2.f * uv.x - 1.f, 1.f - 2.f * uv.y);
    const float3 positionV = float3(deviceXY * camera.tanHalfFov * depth, -depth);
    // The view matrix is rigid: its inverse removes the translation and applies the transposed rotation.
    const float3 centred = positionV - float3(camera.viewRow0.w, camera.viewRow1.w, camera.viewRow2.w);
    return centred.x * camera.viewRow0.xyz + centred.y * camera.viewRow1.xyz + centred.z * camera.viewRow2.xyz;
}

/** Texture coordinate of `positionW`, which lies at view depth `depth` > 0; outside [0, 1] when off screen. */
float2 projectPosition(EchoCamera camera, float3 positionW, float depth)
{
    const float2 positionV = float2(
        dot(camera.viewRow0.xyz, positionW) + camera.viewRow0.w,
        dot(camera.viewRow1.xyz, positionW) + camera.viewRow1.w
    );
    const float2 deviceXY = positionV / (depth * camera.tanHalfFov);
    return float2(0.5f + 0.5f * deviceXY.x, 0.5f - 0.5f * deviceXY.y);
}
