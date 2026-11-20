/**
 * ParticleView: camera projection and scene depth of the emitter-driven particle passes; mirrors ParticleView.ts.
 * View depth is the distance along the camera's forward axis (DepthComposite's posW convention); pixels have y down.
 */

/** Largest float32: the layer depth where no particle is drawn and the scene depth of the sky (DepthComposite's "none"). */
static const float kNoParticleDepth = 3.402823466e+38f;

/** Camera data of one frame (bound by bindParticleView). */
struct ParticleViewParams
{
    uint2 frameDim;
    float focalPixels;         ///< 0.5 * height / tan(0.5 * fovY).
    uint hasPosW;              ///< 0: no scene depth, every particle is in front.
    float3 cameraPosition;
    float3 cameraForward;      ///< Unit view direction.
    float4 viewProjection0;    ///< Rows of the world-to-clip matrix.
    float4 viewProjection1;
    float4 viewProjection2;
    float4 viewProjection3;

    float viewDepth(float3 position)
    {
        return dot(position - cameraPosition, cameraForward);
    }

    /** Pixel coordinates of a world position in front of the camera. */
    float2 toPixel(float3 position)
    {
        const float4 homogeneous = float4(position, 1.f);
        const float4 clip = float4(
            dot(viewProjection0, homogeneous), dot(viewProjection1, homogeneous), dot(viewProjection2, homogeneous),
            dot(viewProjection3, homogeneous));
        return (clip.xy / clip.w * float2(0.5f, -0.5f) + 0.5f) * float2(frameDim);
    }

    /** Scene view depth at a pixel from posW (w = 0: sky), kNoParticleDepth without posW. */
    float sceneDepth(Texture2D<float4> posW, uint2 pixel)
    {
        if (hasPosW == 0u) return kNoParticleDepth;
        const float4 position = posW[pixel];
        return position.w != 0.f ? viewDepth(position.xyz) : kNoParticleDepth;
    }
};

/**
 * Soft depth test of a particle sample against the scene surface: a linear fade over `softDepthFade` world units in
 * front of the surface (soft particles), or a hard test when it is 0.
 */
float softDepthVisibility(float particleDepth, float sceneDepth, float softDepthFade)
{
    if (softDepthFade <= 0.f) return particleDepth < sceneDepth ? 1.f : 0.f;
    return saturate((sceneDepth - particleDepth) / softDepthFade);
}
