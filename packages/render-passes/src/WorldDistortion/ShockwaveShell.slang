/**
 * The expanding shell of WorldShockwave, mirrored on the host by ShockwaveShell.ts (the GPU tests compare the two).
 *
 * At the frame's time the shell is the set of points whose distance r from the centre lies within half a thickness of
 * the radius R. Across it the refractive index rises and falls with a smooth compact bump:
 *     n(x) = 1 + amplitude * p(u),  u = (r - R) / halfThickness,  p(u) = (1 - u^2)^2 for |u| < 1, 0 elsewhere,
 * so grad n = amplitude * p'(u) / halfThickness * (x - c) / r points along the radius. The host evaluates R(t) and the
 * fade (ShockwaveShell.ts shockwaveState) and binds them; the kernel sees one frozen shell.
 */
import RenderPasses.WorldDistortion.WorldDistortion;

/** The shell at the frame's time; filled by WorldShockwave.ts bindShockwaveShell. */
struct ShockwaveShell
{
    float3 center;
    float radius;            ///< R(t) = speed (time - startTime)
    float3 ringColour;       ///< glow radiance for a radial crossing at full fade
    float halfThickness;
    float amplitude;         ///< strength x fade: peak refractive-index contrast
    float fade;              ///< (1 - R / maxRadius)^falloff
    float attenuation;       ///< optical depth of a radial crossing at full fade
    uint active;             ///< 0 = before the start, after the fade, or no visible effect: copy every pixel
};

/**
 * Integral of p over the shell along a radial crossing, in units of the half thickness: the integral of (1 - u^2)^2
 * over [-1, 1] is 16 / 15. Path integrals of p are divided by it (times the half thickness), so a radial crossing
 * counts as 1 for the glow, the attenuation and the blur.
 */
static const float kShellProfileIntegral = 16.f / 15.f;

/** The two parts of a ray inside the shell: the front crossing and the back crossing (either may be empty). */
struct ShellCrossings
{
    RayInterval front;
    RayInterval back;
};

/** p(u), the index bump across the shell. */
float shellProfile(float u)
{
    const float inside = max(1.f - u * u, 0.f);
    return inside * inside;
}

/** dp/du; zero outside the shell. */
float shellProfileSlope(float u)
{
    return abs(u) < 1.f ? -4.f * u * (1.f - u * u) : 0.f;
}

/** Signed distance from the shell's mid-surface in half thicknesses, and the outward unit radius direction. */
float shellCoordinate(ShockwaveShell shell, float3 position, out float3 outward)
{
    const float3 fromCenter = position - shell.center;
    const float distance = length(fromCenter);
    outward = distance > 0.f ? fromCenter / distance : float3(0.f);
    return (distance - shell.radius) / shell.halfThickness;
}

/** grad n at a world position. */
float3 shellIndexGradient(ShockwaveShell shell, float3 position)
{
    float3 outward;
    const float u = shellCoordinate(shell, position, outward);
    return (shell.amplitude * shellProfileSlope(u) / shell.halfThickness) * outward;
}

/** p at a world position (the glow and attenuation density). */
float shellDensity(ShockwaveShell shell, float3 position)
{
    float3 outward;
    return shellProfile(shellCoordinate(shell, position, outward));
}

/** The parts of a ray (unit direction) between the inner sphere R - h and the outer sphere R + h, from the camera on. */
ShellCrossings shellCrossings(ShockwaveShell shell, float3 origin, float3 direction)
{
    ShellCrossings crossings;
    crossings.front = intersectSphere(origin, direction, shell.center, shell.radius + shell.halfThickness);
    crossings.back = emptyInterval();
    const float innerRadius = shell.radius - shell.halfThickness;
    if (innerRadius <= 0.f) return crossings;
    const RayInterval inner = intersectSphere(origin, direction, shell.center, innerRadius);
    if (isEmpty(inner)) return crossings;
    crossings.back.enter = inner.exit;
    crossings.back.exit = crossings.front.exit;
    crossings.front.exit = inner.enter;
    return crossings;
}
