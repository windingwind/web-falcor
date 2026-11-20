/**
 * Focus fields: the focus power (1 / focal distance) of every pixel, for the CoC kernel (BokehCoc.cs.slang). The
 * thin-lens CoC is linear in the focus power (ThinLens.slang), so a focus that varies across the frame is one
 * per-pixel term. Filled by FocusField.ts; ApertureBokeh binds the uniform field (all zeros), SpatialFocusField a
 * tilted and/or split field.
 *
 * Tilted focal plane (Scheimpflug): a plane through the on-axis focus point. With view-space slope t = (x / z, y / z)
 * of a pixel's ray, every plane has 1 / depth linear in t, so the plane's focus power is
 *     basePower + dot(tiltGradient, t).
 * Split-field diopter: a half-lens adds splitPowerDelta of power on one side of an image-space line; across a soft band
 * the added power fades in with a smoothstep (the band models the defocused edge of the diopter glass).
 */

/** Focus field parameters; the uniform field is all zeros. */
struct FocusField
{
    float2 tangentScale;   ///< tan of half the horizontal and vertical field of view: device xy -> view-space slope.
    float2 tiltGradient;   ///< Focus power per unit of view-space slope (0 = untilted).
    float2 imageScale;     ///< Device xy -> image-height units centred on the frame, y up: (W / 2H, 1 / 2).
    float2 splitNormal;    ///< Unit normal of the diopter boundary pointing into the diopter side (image-height units, y up).
    float splitOffset;     ///< splitNormal . (any point of the boundary).
    float splitHalfWidth;  ///< Half the width of the soft band in image heights; 0 = hard edge.
    float splitPowerDelta; ///< Diopter-side focus power minus the base focus power (0 = no diopter).
};

/** Share of the diopter's added power at an image position (image-height units, centred, y up). */
float diopterCoverage(FocusField field, float2 imagePosition)
{
    const float distance = dot(field.splitNormal, imagePosition) - field.splitOffset;
    if (field.splitHalfWidth <= 0.f) return distance >= 0.f ? 1.f : 0.f;
    return smoothstep(-field.splitHalfWidth, field.splitHalfWidth, distance);
}

/**
 * Focus power at a pixel centre given in device coordinates (x right, y up, [-1, 1]). The uniform field returns
 * basePower exactly (every added term is a product with zero). A steep tilt can push the plane behind the camera on
 * one side; the power is clamped at 0 there, i.e. focus at infinity.
 */
float focusPowerAt(FocusField field, float basePower, float2 deviceXY)
{
    const float tilted = basePower + dot(field.tiltGradient, deviceXY * field.tangentScale);
    const float split = diopterCoverage(field, deviceXY * field.imageScale) * field.splitPowerDelta;
    return max(tilted + split, 0.f);
}
