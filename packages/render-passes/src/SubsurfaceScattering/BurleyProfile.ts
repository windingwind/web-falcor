/**
 * Burley normalized diffusion profile and the separable screen-space kernel built from it, for SubsurfaceScattering.
 *
 * Christensen and Burley ("Approximate Reflectance Profiles for Efficient Subsurface Scattering", Pixar technical memo
 * 2015) fit the diffuse reflectance profile of a scattering medium with a sum of two exponentials,
 *     R(r) = (exp(-r / d) + exp(-r / (3 d))) / (8 pi d r),
 * which integrates to 1 over the plane for any scatter distance d (the profile's shape parameter, a world length).
 * A 2D radial profile is not separable, so the screen-space pass blurs along x and then along y with a 1D kernel, as in
 * Jimenez et al. ("Separable Subsurface Scattering", Computer Graphics Forum 2015). The 1D kernel used here is the
 * marginal of R (its integral across the blur axis),
 *     M(x) = (K0(|x| / d) + K0(|x| / (3 d))) / (4 pi d)    with K0 the modified Bessel function of the second kind,
 * so the separable product M(x) M(y) keeps the profile's total energy and its variance along each axis.
 *
 * The kernel has `sampleCount` taps at world offsets spaced quadratically (denser near the centre, where the profile
 * peaks), shared by the three colour channels. Each tap weighs the energy of M over its cell (half-way to the
 * neighbouring taps); the outermost cells extend to infinity, so every channel's weights sum to 1 exactly and the
 * truncated tail is not lost. Channels with a smaller scatter distance put more of their weight on the centre tap.
 *
 * Original implementation under the project's licence from the formulas of the two papers above; no code was adapted.
 */

/** Three colour channels (linear RGB). */
export type RgbVector = [number, number, number];

/**
 * Reach of the kernel in units of the largest scatter distance. Beyond 16 d the marginal holds 0.11 % of the energy
 * (1 - 2 P(16) with P the half-line CDF below); the outermost taps absorb that tail.
 */
export const kKernelExtent = 16;

// Quadrature of the Bessel integrals below: the integrands are smooth and even in tau, so the trapezoidal rule converges
// exponentially; a step of 1/32 up to tau = 32 (where 1 / cosh(tau) is 2.5e-14) reaches float64 round-off.
const kQuadratureStep = 1 / 32;
const kQuadratureEnd = 32;

/** The 2D profile R(r) at radius r > 0 for scatter distance d > 0, per unit area. */
export function burleyProfile(radius: number, scatterDistance: number): number {
    const d = scatterDistance;
    return (Math.exp(-radius / d) + Math.exp(-radius / (3 * d))) / (8 * Math.PI * d * radius);
}

/** The 1D marginal M(x) of the profile at a non-zero offset x, per unit length. */
export function burleyMarginal(offset: number, scatterDistance: number): number {
    const d = scatterDistance;
    const t = Math.abs(offset);
    return (besselK0(t / d) + besselK0(t / (3 * d))) / (4 * Math.PI * d);
}

/** Energy of the marginal between 0 and `offset` (odd in the offset; +-1/2 at +-infinity). */
export function burleyMarginalCdf(offset: number, scatterDistance: number): number {
    if (offset === Infinity) return 0.5;
    if (offset === -Infinity) return -0.5;
    const t = Math.abs(offset) / scatterDistance;
    // The integral of K0 from 0 to infinity is pi / 2, so the two terms together reach (pi / 2 + 3 pi / 2) / (4 pi) = 1/2.
    const half = (integralOfK0(t) + 3 * integralOfK0(t / 3)) / (4 * Math.PI);
    return Math.sign(offset) * half;
}

/** One 1D kernel shared by the horizontal and vertical blur of a profile. */
export interface SeparableKernel {
    /** World-space offset of each tap along the blur axis: ascending, symmetric, the centre tap at 0. */
    readonly offsets: readonly number[];
    /** Weight of each tap per colour channel; every channel sums to 1. */
    readonly weights: readonly RgbVector[];
    /** Offset of the outermost tap: the kernel's world-space reach (kKernelExtent x the largest scatter distance). */
    readonly radius: number;
}

/**
 * The separable kernel of a profile with per-channel scatter distances (world units, >= 0) and an odd tap count >= 3.
 * A channel with scatter distance 0 does not scatter: its whole weight is on the centre tap.
 */
export function buildSeparableKernel(scatterDistance: Readonly<RgbVector>, sampleCount: number): SeparableKernel {
    if (!Number.isInteger(sampleCount) || sampleCount < 3 || sampleCount % 2 === 0) {
        throw new Error(`buildSeparableKernel: the sample count must be an odd integer >= 3, got ${sampleCount}`);
    }
    if (!scatterDistance.every((distance) => Number.isFinite(distance) && distance >= 0)) {
        throw new Error(`buildSeparableKernel: scatter distances must be finite and >= 0, got ${JSON.stringify(scatterDistance)}`);
    }
    const largest = Math.max(...scatterDistance);
    const radius = kKernelExtent * largest;
    const offsets = tapPositions(sampleCount).map((position) => position * radius);
    // Cell boundaries half-way between neighbouring taps; the outer cells are open, so each channel's weights telescope
    // to P(+inf) - P(-inf) = 1.
    const boundaries = [-Infinity, ...offsets.slice(1).map((offset, index) => 0.5 * (offset + offsets[index]!)), Infinity];
    const centerTap = (sampleCount - 1) / 2;
    const weights = offsets.map((_, tap): RgbVector => {
        const channelWeight = (distance: number): number => {
            if (distance === 0) return tap === centerTap ? 1 : 0;
            return burleyMarginalCdf(boundaries[tap + 1]!, distance) - burleyMarginalCdf(boundaries[tap]!, distance);
        };
        return [channelWeight(scatterDistance[0]), channelWeight(scatterDistance[1]), channelWeight(scatterDistance[2])];
    });
    return { offsets, weights, radius: largest === 0 ? 0 : radius };
}

/**
 * Tap positions in [-1, 1]: t^2 sign(t) for t evenly spaced over [-1, 1], so taps crowd where the profile peaks (the
 * quadratic spacing Jimenez et al. use for their separable kernels).
 */
function tapPositions(sampleCount: number): number[] {
    const half = (sampleCount - 1) / 2;
    return Array.from({ length: sampleCount }, (_, tap) => {
        const t = (tap - half) / half;
        return Math.sign(t) * t * t;
    });
}

/** K0(t) for t > 0, from K0(t) = integral over tau in [0, inf) of exp(-t cosh tau). */
function besselK0(t: number): number {
    return trapezoid((tau) => Math.exp(-t * Math.cosh(tau)));
}

/**
 * The integral of K0 from 0 to t, written (by swapping the two integrals) as the integral over tau in [0, inf) of
 * (1 - exp(-t cosh tau)) / cosh tau, whose integrand is smooth and bounded where K0 itself has a log singularity.
 */
function integralOfK0(t: number): number {
    if (t <= 0) return 0;
    if (t === Infinity) return 0.5 * Math.PI;
    return trapezoid((tau) => -Math.expm1(-t * Math.cosh(tau)) / Math.cosh(tau));
}

/** Trapezoidal rule over [0, kQuadratureEnd] for an integrand that is even in tau and negligible at the end. */
function trapezoid(integrand: (tau: number) => number): number {
    const steps = Math.round(kQuadratureEnd / kQuadratureStep);
    let sum = 0.5 * integrand(0);
    for (let step = 1; step <= steps; step++) sum += integrand(step * kQuadratureStep);
    return sum * kQuadratureStep;
}
