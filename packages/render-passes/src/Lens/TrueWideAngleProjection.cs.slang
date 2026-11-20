/**
 * TrueWideAngleProjection kernel: assembles a fisheye or wide rectilinear image from the six cube faces rendered
 * around the camera position (MultiViewSubgraph channel arrays, layer = CubeFace).
 *
 * Each pixel inside the image circle converts to a ray direction through the lens projection and reads the face that
 * sees that direction: color bilinearly (the faces' guard band keeps the taps on rendered texels), world position from
 * the nearest texel (interpolating positions across silhouettes would invent surfaces). Pixels outside the image circle
 * get gOutsideColor and no position.
 */
import RenderPasses.Lens.WideAngleProjection;

cbuffer CB
{
    uint2 gOutputSize;
    uint gProjection;        ///< kProjection* (LensProjection).
    float gHalfFieldOfView;  ///< Radians.
    float gCircleRadius;     ///< Image circle radius in pixels.
    float gFaceTanHalfFov;   ///< tan(fov / 2) of every cube face, guard band included.
    uint gFaceSize;          ///< Cube face resolution in pixels.
    uint gWritePosition;     ///< 1 when the posW output is connected.
    float4 gOutsideColor;
    // Face bases in the camera's frame, from kCubeFaceBases.
    float4 gFaceRight[kCubeFaceCount];
    float4 gFaceUp[kCubeFaceCount];
    float4 gFaceForward[kCubeFaceCount];
};

Texture2DArray<float4> gFaceColor;
Texture2DArray<float4> gFacePosition;
SamplerState gLinearSampler;
RWTexture2D<float4> gOutput;
RWTexture2D<float4> gOutputPosition;

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gOutputSize)) return;

    float3 direction;
    if (!pixelDirection(pixel, float2(gOutputSize), gCircleRadius, gProjection, gHalfFieldOfView, direction))
    {
        gOutput[pixel] = gOutsideColor;
        if (gWritePosition != 0) gOutputPosition[pixel] = float4(0.f);
        return;
    }

    const uint face = selectCubeFace(direction);
    const float2 texCoord = cubeFaceTexCoord(direction, gFaceRight[face].xyz, gFaceUp[face].xyz, gFaceForward[face].xyz, gFaceTanHalfFov);
    gOutput[pixel] = gFaceColor.SampleLevel(gLinearSampler, float3(texCoord, float(face)), 0.f);
    if (gWritePosition != 0)
    {
        const uint2 texel = min(uint2(texCoord * float(gFaceSize)), uint2(gFaceSize - 1));
        gOutputPosition[pixel] = gFacePosition.Load(int4(int2(texel), int(face), 0));
    }
}
