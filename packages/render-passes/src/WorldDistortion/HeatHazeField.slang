/**
 * The refractive-index field of WorldHeatHaze, mirrored on the host by HeatHazeField.ts (the GPU tests compare the two).
 *
 * Inside an axis-aligned box or ellipsoid of hot air, n(x) = 1 + strength * envelope(x) * N(x, t), where N is seeded
 * value noise (fractal sum of octaves) advected with the flow velocity: N(x, t) = sum_k gain^k v_k((x - c_k t) f_k).
 * Octave k has frequency f 2^k, its own H09 seeded lattice (stream k) and velocity c (1 + k / 2). The envelope is 1 in
 * the core, ramps smoothly to 0 at the boundary and fades with height above the hot floor of the region. The kernel
 * integrates grad n, where the envelope scales the noise gradient but adds none of its own, so the region boundary
 * does not act as a lens.
 */
import WebFalcor.SeededNoise;
import RenderPasses.WorldDistortion.WorldDistortion;

// Region shapes; mirror HeatHazeShape in WorldHeatHazeSettings.ts.
static const uint kHeatHazeShapeBox = 0;
static const uint kHeatHazeShapeEllipsoid = 1;
// Octave k is twice as fine as octave k - 1 and has half its amplitude (a 1/f spectrum, the usual fractal sum).
static const float kHeatHazeLacunarity = 2.f;
static const float kHeatHazeGain = 0.5f;
// Octave k rises at (1 + k / 2) times the flow velocity: distinct speeds keep the pattern from sliding rigidly, as the
// small eddies of a rising plume churn faster than the large ones.
static const float kHeatHazeOctaveSpeedup = 0.5f;

/** The hot region and its noise; filled by WorldHeatHaze.ts bindHeatHazeField. */
struct HeatHazeField
{
    float3 center;
    uint shape;              ///< kHeatHazeShape*
    float3 halfExtent;
    float edgeSoftness;      ///< share of the normalised radius over which the envelope ramps to 0, in (0, 1]
    float3 flowVelocity;     ///< world units per second
    float verticalFade;      ///< envelope loss from the bottom (0) to the top (1) of the region, in [0, 1]
    float strength;          ///< refractive-index contrast of the noise
    float frequency;         ///< noise cells per world unit of the first octave
    float time;              ///< explicit time in seconds
    uint octaves;
    uint seed;
};

/** Lattice value of octave `octave` at integer cell `cell`: an H09 seeded uniform in [0, 1). */
float latticeValue(int3 cell, uint seed, uint octave)
{
    return seededUniform(seed, uint(cell.x), seededHash(uint(cell.y), uint(cell.z), octave));
}

/** Gradient (per noise cell) of cubic value noise at a noise-space position. */
float3 valueNoiseGradient(float3 position, uint seed, uint octave)
{
    const float3 base = floor(position);
    const int3 cell = int3(base);
    const float3 fraction = position - base;
    const float3 weight = fraction * fraction * (3.f - 2.f * fraction);
    const float3 weightSlope = 6.f * fraction * (1.f - fraction);
    // Corner values, named c<x><y><z>.
    const float c000 = latticeValue(cell + int3(0, 0, 0), seed, octave);
    const float c100 = latticeValue(cell + int3(1, 0, 0), seed, octave);
    const float c010 = latticeValue(cell + int3(0, 1, 0), seed, octave);
    const float c110 = latticeValue(cell + int3(1, 1, 0), seed, octave);
    const float c001 = latticeValue(cell + int3(0, 0, 1), seed, octave);
    const float c101 = latticeValue(cell + int3(1, 0, 1), seed, octave);
    const float c011 = latticeValue(cell + int3(0, 1, 1), seed, octave);
    const float c111 = latticeValue(cell + int3(1, 1, 1), seed, octave);
    // Values interpolated along x on the four x-edges, named a<y><z>.
    const float a00 = lerp(c000, c100, weight.x);
    const float a10 = lerp(c010, c110, weight.x);
    const float a01 = lerp(c001, c101, weight.x);
    const float a11 = lerp(c011, c111, weight.x);
    const float slopeX = lerp(lerp(c100 - c000, c110 - c010, weight.y), lerp(c101 - c001, c111 - c011, weight.y), weight.z);
    const float slopeY = lerp(a10 - a00, a11 - a01, weight.z);
    const float slopeZ = lerp(a01, a11, weight.y) - lerp(a00, a10, weight.y);
    return weightSlope * float3(slopeX, slopeY, slopeZ);
}

/** World-space gradient of the advected fractal noise N(x, t). */
float3 heatHazeNoiseGradient(HeatHazeField field, float3 position)
{
    float3 gradient = float3(0.f);
    float frequency = field.frequency;
    float amplitude = 1.f;
    for (uint octave = 0; octave < field.octaves; octave++)
    {
        const float3 drift = field.flowVelocity * ((1.f + kHeatHazeOctaveSpeedup * float(octave)) * field.time);
        // d/dx of v((x - drift) f) is f v'(...).
        gradient += (amplitude * frequency) * valueNoiseGradient((position - drift) * frequency, field.seed, octave);
        frequency *= kHeatHazeLacunarity;
        amplitude *= kHeatHazeGain;
    }
    return gradient;
}

/** Envelope in [0, 1]: smooth edge falloff times the vertical fade; 0 outside the region. */
float heatHazeEnvelope(HeatHazeField field, float3 position)
{
    const float3 local = (position - field.center) / field.halfExtent;
    const float3 magnitude = abs(local);
    const float radius = field.shape == kHeatHazeShapeBox ? max(magnitude.x, max(magnitude.y, magnitude.z)) : length(local);
    const float edge = saturate((1.f - radius) / field.edgeSoftness);
    const float height = 0.5f * (local.y + 1.f);
    return edge * edge * (3.f - 2.f * edge) * (1.f - field.verticalFade * saturate(height));
}

/** One slab of a ray-box test; a ray parallel to the slab is inside it everywhere or nowhere. */
void clipToSlab(float origin, float direction, float minimum, float maximum, inout RayInterval interval)
{
    if (direction == 0.f)
    {
        if (origin < minimum || origin > maximum) interval.exit = interval.enter;
        return;
    }
    const float first = (minimum - origin) / direction;
    const float second = (maximum - origin) / direction;
    interval.enter = max(interval.enter, min(first, second));
    interval.exit = min(interval.exit, max(first, second));
}

/** The part of a ray (unit direction) inside the region, clipped to start at the camera. */
RayInterval heatHazeRegionInterval(HeatHazeField field, float3 origin, float3 direction)
{
    if (field.shape == kHeatHazeShapeEllipsoid)
    {
        // In coordinates where the ellipsoid is the unit sphere the ray parameter is unchanged, but the direction is
        // no longer unit length: solve |o' + t d'|^2 = 1 directly.
        const float3 localOrigin = (origin - field.center) / field.halfExtent;
        const float3 localDirection = direction / field.halfExtent;
        const float a = dot(localDirection, localDirection);
        const float halfB = dot(localOrigin, localDirection);
        const float c = dot(localOrigin, localOrigin) - 1.f;
        const float discriminant = halfB * halfB - a * c;
        if (!(discriminant > 0.f)) return emptyInterval();
        const float root = sqrt(discriminant);
        RayInterval interval = { max((-halfB - root) / a, 0.f), (-halfB + root) / a };
        return interval;
    }
    const float3 minimum = field.center - field.halfExtent;
    const float3 maximum = field.center + field.halfExtent;
    RayInterval interval = { 0.f, kNoSceneDistance };
    clipToSlab(origin.x, direction.x, minimum.x, maximum.x, interval);
    clipToSlab(origin.y, direction.y, minimum.y, maximum.y, interval);
    clipToSlab(origin.z, direction.z, minimum.z, maximum.z, interval);
    return interval;
}
