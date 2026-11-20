/**
 * CPU model of Caustics: where the photons start, how a photon's throughput becomes fixed-point counts, which caustic
 * map cell a receiver point falls into, how counts turn into irradiance, and a reference photon trace through the
 * analytic water surface. CausticPhotons.cs.slang and CausticComposite.cs.slang mirror these functions in float32;
 * the tests use them as the expectation.
 *
 * Photon map estimate (Jensen, "Realistic Image Synthesis Using Photon Mapping", 2001, ch. 7, with a fixed-cell
 * density estimate instead of k nearest neighbours): the emission grid tiles the receiver rectangle (grown by the
 * margin) in the receiver plane, one photon per tile, each aimed along the light direction at its tile. A photon
 * carries the flux E cos(theta_light) A_tile through its tile, where E is the light's irradiance perpendicular to its
 * direction. After refraction it lands on a receiver; the flux landing in a map cell divided by the cell's planar area
 * is the caustic irradiance on a receiver parallel to the plane. The map counts only photons that refracted at least
 * once: direct light is the lighting pass's job.
 *
 * The receiver plane frame is WaterSurface's (waterPlaneBasis), so a y-up receiver has tangent +x and bitangent -z.
 */

import { seededUniform } from "@web-falcor/falcor";
import { fresnelDielectric, refractDirection, type GlassVector3 } from "../Glass/GlassOptics.js";
import type { CausticsSettings, CausticsVector3 } from "./CausticsSettings.js";
import {
    evaluateWaterWaves,
    toPlanar,
    waterPlaneBasis,
    type WaterPlanarVector,
    type WaterPlaneBasis,
    type WaterWave,
} from "../Water/WaterWaves.js";

/**
 * Counts per unit of photon throughput in the fixed-point flux buffer. 2^10 resolves throughput to 1e-3 (the rounding
 * error of one photon) and, with at most kMaxPhotonGrid^2 < 2^22 photons, keeps every 32-bit cell counter from
 * overflowing. Mirrors kFluxFixedPointScale in CausticPhotons.cs.slang.
 */
export const kFluxFixedPointScale = 1024;

// H09 streams of the emission jitter along the tangent and the bitangent. Mirror CausticPhotons.cs.slang.
const kJitterTangentStream = 0;
const kJitterBitangentStream = 1;
// Fixed-point steps of the photon / wave-surface intersection, as WaterSurface's kSurfaceRefinementSteps.
const kSurfaceRefinementSteps = 3;

/** Where the photons start and how the caustic map covers the receiver rectangle, in the receiver plane's frame. */
export interface CausticsLayout {
    readonly basis: WaterPlaneBasis;
    /** Height of the receiver plane along `up` (the photons are aimed at it). */
    readonly planeHeight: number;
    /** Planar corner (smallest tangent and bitangent coordinates) and size of the receiver rectangle. */
    readonly regionMin: WaterPlanarVector;
    readonly regionSize: WaterPlanarVector;
    /** Planar corner and size of the emission rectangle (the receiver rectangle grown by the margin). */
    readonly emissionMin: WaterPlanarVector;
    readonly emissionSize: WaterPlanarVector;
    readonly photonGrid: number;
    readonly resolution: number;
    /** Planar area of one emission tile and of one map cell. */
    readonly tileArea: number;
    readonly cellArea: number;
}

/** A photon traced to the receiver plane. */
export interface PhotonLanding {
    /** Planar position of the landing point. */
    readonly planar: WaterPlanarVector;
    /** Share of the photon's flux that arrives, per channel. */
    readonly throughput: CausticsVector3;
}

/** The analytic water surface a photon refracts through (the WaterSurface settings, resolved). */
export interface PhotonWater {
    readonly basis: WaterPlaneBasis;
    readonly level: number;
    readonly waves: readonly WaterWave[];
    readonly time: number;
    readonly ior: number;
    readonly absorption: CausticsVector3;
}

/** The emission and map layout of a settings record. */
export function causticsLayout(settings: CausticsSettings): CausticsLayout {
    const basis = waterPlaneBasis(settings.upAxis);
    const center = toPlanar(basis, settings.center);
    const [width, depth] = settings.extent;
    const margin = settings.emissionMargin;
    const emissionSize: WaterPlanarVector = [width * (1 + 2 * margin), depth * (1 + 2 * margin)];
    return {
        basis,
        planeHeight: dot(settings.center, basis.up),
        regionMin: [center[0] - 0.5 * width, center[1] - 0.5 * depth],
        regionSize: [width, depth],
        emissionMin: [center[0] - 0.5 * emissionSize[0], center[1] - 0.5 * emissionSize[1]],
        emissionSize,
        photonGrid: settings.photonGrid,
        resolution: settings.resolution,
        tileArea: (emissionSize[0] * emissionSize[1]) / (settings.photonGrid * settings.photonGrid),
        cellArea: (width * depth) / (settings.resolution * settings.resolution),
    };
}

/**
 * Planar point the photon of emission tile (column, row) is aimed at: the tile centre moved by the seeded jitter,
 * (u - 1/2) x jitter of a tile along each axis, with u = seededUniform(seed, row x photonGrid + column, stream).
 */
export function photonAimPlanar(layout: CausticsLayout, column: number, row: number, seed: number, jitter: number): WaterPlanarVector {
    const index = row * layout.photonGrid + column;
    const offsetTangent = jitter > 0 ? jitter * (seededUniform(seed, index, kJitterTangentStream) - 0.5) : 0;
    const offsetBitangent = jitter > 0 ? jitter * (seededUniform(seed, index, kJitterBitangentStream) - 0.5) : 0;
    return [
        layout.emissionMin[0] + ((column + 0.5 + offsetTangent) / layout.photonGrid) * layout.emissionSize[0],
        layout.emissionMin[1] + ((row + 0.5 + offsetBitangent) / layout.photonGrid) * layout.emissionSize[1],
    ];
}

/** Map cell [column along tangent, row along bitangent] of a planar point, or null outside the receiver rectangle. */
export function causticCell(layout: CausticsLayout, planar: WaterPlanarVector): [number, number] | null {
    const u = (planar[0] - layout.regionMin[0]) / layout.regionSize[0];
    const v = (planar[1] - layout.regionMin[1]) / layout.regionSize[1];
    if (!(u >= 0 && u < 1 && v >= 0 && v < 1)) return null;
    const last = layout.resolution - 1;
    return [Math.min(Math.floor(u * layout.resolution), last), Math.min(Math.floor(v * layout.resolution), last)];
}

/** Fixed-point counts one photon adds per channel: its throughput clamped to [0, 1], times the scale, rounded. */
export function quantizeThroughput(throughput: number): number {
    return Math.floor(Math.min(Math.max(throughput, 0), 1) * kFluxFixedPointScale + 0.5);
}

/**
 * Irradiance per count in a map cell: E cos(theta) A_tile / (A_cell x scale), per channel. `irradiance` is the light's
 * irradiance perpendicular to its unit travel `direction`; light from below the plane contributes nothing.
 */
export function irradiancePerCount(layout: CausticsLayout, irradiance: CausticsVector3, direction: CausticsVector3): CausticsVector3 {
    const cosine = Math.max(-dot(direction, layout.basis.up), 0);
    const scale = (cosine * layout.tileArea) / (layout.cellArea * kFluxFixedPointScale);
    return [irradiance[0] * scale, irradiance[1] * scale, irradiance[2] * scale];
}

/**
 * Transmittance of a parallel-sided slab at an incidence cosine (into the slab, then out of it), without the
 * internal reflections that bounce back and forth: (1 - F(cos i, 1/n)) (1 - F(cos t, n)). A pass photon follows the
 * transmitted path only, so this is exactly the share of flux it carries through a flat glass sheet.
 */
export function slabTransmittance(cosIncident: number, ior: number): number {
    // Snell's law: sin t = sin i / n; the ray leaves the back face at the cosine it travelled inside.
    const cosInside = Math.sqrt(1 - (1 - cosIncident * cosIncident) / (ior * ior));
    return (1 - fresnelDielectric(cosIncident, 1 / ior)) * (1 - fresnelDielectric(cosInside, ior));
}

/**
 * Traces one photon, aimed at `aimPlanar` on the receiver plane along the unit `direction`, through the water surface
 * down to the receiver plane: the ray meets the displaced surface (WaterSurface's fixed-point steps), refracts at the
 * Gerstner normal with Snell's law, loses the Fresnel-reflected share, is absorbed by Beer-Lambert over the water path
 * and lands on the plane. Null when it misses the water or the plane. The receiver plane is assumed below the water.
 */
export function traceWaterPhoton(
    layout: CausticsLayout,
    water: PhotonWater,
    aimPlanar: WaterPlanarVector,
    direction: CausticsVector3,
    emissionDistance: number,
): PhotonLanding | null {
    const aim = fromPlane(layout.basis, aimPlanar, layout.planeHeight);
    const origin = add(aim, scale(direction, -emissionDistance));
    const rise = dot(direction, water.basis.up);
    const originHeight = dot(origin, water.basis.up);
    if (rise >= 0 || originHeight <= water.level) return null;
    let distance = (water.level - originHeight) / rise;
    for (let step = 0; step < kSurfaceRefinementSteps; step++) {
        const planar = toPlanar(water.basis, add(origin, scale(direction, distance)));
        const height = evaluateWaterWaves(water.basis, water.waves, planar, water.time).height;
        distance = (water.level + height - originHeight) / rise;
    }
    const hit = add(origin, scale(direction, distance));
    const normal = evaluateWaterWaves(water.basis, water.waves, toPlanar(water.basis, hit), water.time).normal;
    const cosIncident = -dot(direction, normal);
    const refracted = refractDirection(direction as GlassVector3, normal as GlassVector3, 1 / water.ior);
    if (!refracted.direction) return null;
    const transmitted = 1 - fresnelDielectric(cosIncident, 1 / water.ior);
    const down = dot(refracted.direction, layout.basis.up);
    if (!(down < 0)) return null;
    const pathLength = (layout.planeHeight - dot(hit, layout.basis.up)) / down;
    const landing = add(hit, scale(refracted.direction, pathLength));
    return {
        planar: toPlanar(layout.basis, landing),
        throughput: [0, 1, 2].map((channel) => transmitted * Math.exp(-water.absorption[channel]! * pathLength)) as CausticsVector3,
    };
}

/** World point at a planar position and height of the plane frame. */
export function fromPlane(basis: WaterPlaneBasis, planar: WaterPlanarVector, height: number): CausticsVector3 {
    return [0, 1, 2].map(
        (axis) => basis.tangent[axis]! * planar[0] + basis.bitangent[axis]! * planar[1] + basis.up[axis]! * height,
    ) as CausticsVector3;
}

function dot(a: readonly number[], b: readonly number[]): number {
    return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function add(a: CausticsVector3, b: CausticsVector3): CausticsVector3 {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale(a: CausticsVector3, factor: number): CausticsVector3 {
    return [a[0] * factor, a[1] * factor, a[2] * factor];
}
