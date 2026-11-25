// Adapted from splashsurf, copyright (c) 2020 Fabian Löschner (MIT).
// See THIRD-PARTY-NOTICES.md and licenses/splashsurf-MIT.txt.

/// Cubic spline with q = 2 * distance / support radius.
/// The common normalization is folded into the surface threshold.
public float splashsurfCubic(float q)
{
    if (q < 1.f) return 1.f - 1.5f * q * q + .75f * q * q * q;
    if (q < 2.f)
    {
        const float x = 2.f - q;
        return .25f * x * x * x;
    }
    return 0.f;
}

/// Derivative of the same spline with respect to q.
public float splashsurfCubicDerivative(float q)
{
    if (q < 1.f) return .75f * (-4.f * q + 3.f * q * q);
    if (q < 2.f)
    {
        const float x = 2.f - q;
        return -.75f * x * x;
    }
    return 0.f;
}
