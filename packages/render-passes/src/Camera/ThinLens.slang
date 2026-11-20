/**
 * Thin-lens math shared by the camera kernels: view depth from a GBuffer world position and the signed circle of
 * confusion (see ThinLens.ts for the derivation). The struct is filled by ThinLens.ts bindThinLens().
 */

/** The lens in effect for one frame. */
struct ThinLens
{
    float3 cameraPosition;
    float cocScale;       ///< A * H / (2 tan(fovY / 2)): CoC pixels per unit of (focus power - 1 / depth).
    float3 cameraForward; ///< Unit vector along the view axis.
    float focusPower;     ///< 1 / focal distance.
    float farDepth;       ///< View depth of pixels without geometry.
};

// Keeps 1 / depth finite for geometry at (or behind) the camera plane; such pixels get the largest near-field CoC,
// which the passes clamp to maxCoC.
static const float kMinimumDepth = 1e-6f;

/** View depth of a GBuffer posW texel, as DepthOfField measures it; posW.w = 0 marks pixels without geometry. */
float viewDepth(ThinLens lens, float4 positionW)
{
    if (positionW.w == 0.f) return lens.farDepth;
    return max(dot(positionW.xyz - lens.cameraPosition, lens.cameraForward), kMinimumDepth);
}

/** Signed CoC radius in pixels for a focus power: negative in front of the focal plane, positive behind it. */
float signedCircleOfConfusion(ThinLens lens, float focusPower, float depth)
{
    return lens.cocScale * (focusPower - 1.f / depth);
}
