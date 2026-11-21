/**
 * CPU reference of the optics GlassRefraction evaluates per transmissive pixel (GlassRefraction.cs.slang mirrors every
 * function here in float32): Snell refraction at a dielectric interface, the exact unpolarised Fresnel reflectance,
 * the lateral shift of a ray through a parallel-sided slab, Beer-Lambert absorption, the weights of the screen-space
 * roughness blur kernel and the fixed ray pattern of the ray-traced rough-glass cone. Callers use it to predict what the pass shows; the CPU and GPU tests use it as their expectation.
 *
 * Conventions: directions are unit vectors; `normal` faces the side the ray comes from (dot(normal, -incident) > 0);
 * `eta` is the ratio of refractive indices n_incident / n_transmitted (1 / 1.5 when entering glass from air).
 * The formulas are the textbook ones (Snell's law in vector form and the Fresnel equations for unpolarised light, e.g.
 * Pharr, Jakob and Humphreys, "Physically Based Rendering", 4th ed., section 9.3; Beer-Lambert from section 11.1).
 */

/** Three-component vector, e.g. a world-space direction or an RGB coefficient. */
export type GlassVector3 = [number, number, number];

/** Result of refracting a direction at an interface. */
export interface Refraction {
    /** Refracted unit direction, or null under total internal reflection. */
    readonly direction: GlassVector3 | null;
    /** Cosine between the refracted direction and the inward normal (0 under total internal reflection). */
    readonly cosTransmitted: number;
}

/** Half-width of the roughness blur kernel in taps: 5 x 5 taps. Mirrors kBlurTapRadius in GlassRefraction.cs.slang. */
export const kBlurTapRadius = 2;
/**
 * Tap spacing in units of the kernel's standard deviation: 0.75 sigma spreads the 5 x 5 taps over +-1.5 sigma, which
 * holds 87% of a 1D Gaussian's weight while bilinear taps stay close enough not to show as separate copies.
 * Mirrors kBlurTapSpacing in GlassRefraction.cs.slang.
 */
export const kBlurTapSpacing = 0.75;

/**
 * Refracts `incident` at an interface with the given `normal` (facing the incident side) and index ratio `eta`.
 * An index-matched interface (eta exactly 1) lets the ray pass unchanged; this keeps that case exact rather than
 * reconstructing the direction through a square root.
 */
export function refractDirection(incident: GlassVector3, normal: GlassVector3, eta: number): Refraction {
    const cosIncident = -dot(incident, normal);
    if (eta === 1) return { direction: [...incident], cosTransmitted: cosIncident };
    const sinTransmittedSquared = eta * eta * (1 - cosIncident * cosIncident);
    if (sinTransmittedSquared > 1) return { direction: null, cosTransmitted: 0 };
    const cosTransmitted = Math.sqrt(1 - sinTransmittedSquared);
    const normalScale = eta * cosIncident - cosTransmitted;
    return {
        direction: [
            eta * incident[0] + normalScale * normal[0],
            eta * incident[1] + normalScale * normal[1],
            eta * incident[2] + normalScale * normal[2],
        ],
        cosTransmitted,
    };
}

/**
 * Exact Fresnel reflectance of a smooth dielectric interface for unpolarised light: the mean of the s- and
 * p-polarised reflectances. `cosIncident` is in (0, 1]; total internal reflection returns 1, an index-matched
 * interface (eta exactly 1) returns 0.
 */
export function fresnelDielectric(cosIncident: number, eta: number): number {
    if (eta === 1) return 0;
    const sinTransmittedSquared = eta * eta * (1 - cosIncident * cosIncident);
    if (sinTransmittedSquared >= 1) return 1;
    const cosTransmitted = Math.sqrt(1 - sinTransmittedSquared);
    const senkrecht = (eta * cosIncident - cosTransmitted) / (eta * cosIncident + cosTransmitted);
    const parallel = (eta * cosTransmitted - cosIncident) / (eta * cosTransmitted + cosIncident);
    return 0.5 * (senkrecht * senkrecht + parallel * parallel);
}

/**
 * How far a parallel-sided slab of `thickness` displaces a ray, measured within any plane parallel to the slab: the
 * ray leaves the back face along its original direction, offset by thickness * (T / cos t - D / cos i), where D is the
 * incident and T the refracted direction. Zero for an index-matched slab.
 */
export function slabLateralShift(incident: GlassVector3, refracted: Refraction, cosIncident: number, thickness: number): GlassVector3 {
    const transmitted = refracted.direction;
    if (!transmitted) return [0, 0, 0];
    const insideLength = thickness / refracted.cosTransmitted;
    const straightLength = thickness / cosIncident;
    return [
        transmitted[0] * insideLength - incident[0] * straightLength,
        transmitted[1] * insideLength - incident[1] * straightLength,
        transmitted[2] * insideLength - incident[2] * straightLength,
    ];
}

/** Beer-Lambert transmittance exp(-absorption * pathLength) per channel; absorption is per scene unit of length. */
export function beerLambert(absorption: GlassVector3, pathLength: number): GlassVector3 {
    return [Math.exp(-absorption[0] * pathLength), Math.exp(-absorption[1] * pathLength), Math.exp(-absorption[2] * pathLength)];
}

/** One tap of the roughness blur: offset in pixels from the refracted sample position and normalised weight. */
export interface BlurTap {
    readonly offsetX: number;
    readonly offsetY: number;
    readonly weight: number;
}

/**
 * The taps of the roughness blur for a Gaussian of standard deviation `sigma` pixels: a (2r + 1)^2 grid spaced
 * kBlurTapSpacing * sigma apart, weighted by the Gaussian at each tap and normalised to sum 1. sigma 0 is one tap.
 */
export function roughnessBlurTaps(sigma: number): BlurTap[] {
    if (sigma <= 0) return [{ offsetX: 0, offsetY: 0, weight: 1 }];
    const taps: BlurTap[] = [];
    let total = 0;
    for (let y = -kBlurTapRadius; y <= kBlurTapRadius; y++) {
        for (let x = -kBlurTapRadius; x <= kBlurTapRadius; x++) {
            const weight = Math.exp(-0.5 * kBlurTapSpacing * kBlurTapSpacing * (x * x + y * y));
            taps.push({ offsetX: x * kBlurTapSpacing * sigma, offsetY: y * kBlurTapSpacing * sigma, weight });
            total += weight;
        }
    }
    return taps.map((tap) => ({ ...tap, weight: tap.weight / total }));
}

/**
 * Golden angle pi (3 - sqrt 5) in radians: successive points of a Vogel spiral turned by it never line up, so any
 * prefix of the spiral covers the disc evenly (H. Vogel, "A better way to construct the sunflower head",
 * Mathematical Biosciences 44, 1979). Mirrors kGoldenAngle in GlassSceneRadiance.slangh.
 */
export const kGoldenAngle = Math.PI * (3 - Math.sqrt(5));

/** Offset of one ray of the rough-glass cone, in units of the GGX alpha, in the plane perpendicular to the ray. */
export interface ConeOffset {
    readonly x: number;
    readonly y: number;
}

/**
 * The offsets of the `count` rays that average rough glass in the ray-traced modes: a Vogel spiral over the unit disc
 * (radius sqrt((k + 0.5) / count), angle k times the golden angle plus `rotation`), evenly spread and centred on the
 * ray. The shader turns the pattern per pixel by a stateless hash (so neighbours sample different directions and the
 * blur dispatch averages them), turns a direction d into normalize(d + alpha (x t + y b)), with alpha = roughness^2
 * (the GGX width) and (t, b) an orthonormal basis of d, and averages the rays with equal weights. One ray is d itself.
 * Mirrors coneRayDirection in GlassSceneRadiance.slangh.
 */
export function roughConeOffsets(count: number, rotation = 0): ConeOffset[] {
    if (count <= 1) return [{ x: 0, y: 0 }];
    const offsets: ConeOffset[] = [];
    for (let k = 0; k < count; k++) {
        const radius = Math.sqrt((k + 0.5) / count);
        const angle = k * kGoldenAngle + rotation;
        offsets.push({ x: radius * Math.cos(angle), y: radius * Math.sin(angle) });
    }
    return offsets;
}

function dot(a: GlassVector3, b: GlassVector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
