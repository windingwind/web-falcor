/**
 * Face shadow threshold maps and head-frame math of FaceSdfShadow, on the CPU.
 *
 * Anime faces are not shaded by their normals, which give blotchy shadows around the nose and mouth. A face shadow
 * threshold map (the technique popularised by Genshin-style characters; Guilty Gear Xrd hand-edits normals for the same
 * goal) stores, per point of the face, the horizontal light angle at which the point falls into shadow. Per frame the
 * light direction is expressed in the head frame and turned into a threshold t in [0, 1]; a face point is lit when its
 * map value exceeds t, so the shadow keeps its painted shape however the head turns.
 *
 * Conventions shared with FaceSdfShadow.cs.slang:
 *  - head frame: forward (the face looks along it), up (chin to crown) and side = cross(up, forward), the character's
 *    left, which is the right-hand side of a map painted as seen from the front;
 *  - map coordinates: u from the map's left to right edge (the character's right to left), v from top to bottom, as
 *    for an image; the head origin sits at (0.5, 0.5) and the map square spans `faceSize` node-local units;
 *  - maps are painted for light from the map's right (+side); light from the character's right samples u -> 1 - u;
 *  - t = horizontal angle between the light and forward divided by pi (0 = light from the front, 0.5 = from the side,
 *    1 = from behind), faded towards 0 as the light approaches the vertical (see faceShadowThreshold).
 *
 * The procedural map (generateFaceShadowMap) is a sweep from the map's left edge to its right edge with three painted
 * features; it is strictly increasing along u on every row, so the shadow boundary of each row is a single point that
 * moves monotonically across the face as the light turns.
 */

import { inverse, type float4x4 } from "@web-falcor/falcor";
import type { CharacterHeadBinding } from "./CharacterStyleBindings.js";

/** Three components, e.g. a direction or a point. */
export type Vec3 = [number, number, number];

/** A single-channel threshold map, row-major from the top row; values in [0, 1]. */
export interface FaceShadowMap {
    readonly width: number;
    readonly height: number;
    readonly data: Float32Array;
}

/** A painted feature of the procedural map: a Gaussian bump added to the threshold. */
export interface FaceShadowFeature {
    /** Centre in map coordinates. */
    readonly center: readonly [number, number];
    /** Standard deviations along u and v. */
    readonly width: readonly [number, number];
    /** Height of the bump in threshold units; negative values shadow the area earlier. */
    readonly amount: number;
}

/** Parameters of the procedural threshold map. */
export interface FaceShadowShape {
    /** Smallest map value; above the anti-aliasing band at t = 0, so a frontal light leaves the face lit. */
    readonly minimum: number;
    /** Largest map value; below 1, so light from behind shadows the whole face. */
    readonly maximum: number;
    /** Raises the threshold towards the forehead and the chin by bend * (v - 0.5)^2, bowing the boundary like a jaw line. */
    readonly bend: number;
    readonly features: readonly FaceShadowFeature[];
}

/**
 * The built-in shape. Feature amounts and widths keep the slope of every bump along u below the unit slope of the
 * sweep (|amount| / width * e^-1/2 < 1), so the map stays strictly increasing along u.
 */
export const kDefaultFaceShadowShape: FaceShadowShape = {
    minimum: 0.02,
    maximum: 0.98,
    bend: 0.08,
    features: [
        // The nose casts its shadow onto the far cheek first: just left of the nose ridge, below the eyes.
        { center: [0.46, 0.57], width: [0.04, 0.07], amount: -0.05 },
        // The eye socket on the lit side darkens at grazing light.
        { center: [0.68, 0.45], width: [0.07, 0.05], amount: -0.04 },
        // The lit cheek bulges towards the light and stays lit longest.
        { center: [0.7, 0.66], width: [0.09, 0.08], amount: 0.05 },
    ],
};

// 256 x 256 resolves the painted features (the narrowest is 0.04 wide, ten texels) at 256 KiB as float32.
export const kDefaultFaceShadowMapResolution = 256;
const kRadiansPerDegree = Math.PI / 180;
const kRightAngle = 90;

/** Builds the procedural threshold map; deterministic in its arguments. */
export function generateFaceShadowMap(
    resolution: number = kDefaultFaceShadowMapResolution,
    shape: FaceShadowShape = kDefaultFaceShadowShape,
): FaceShadowMap {
    if (!Number.isInteger(resolution) || resolution < 2)
        throw new Error(`generateFaceShadowMap: resolution must be an integer >= 2, got ${resolution}`);
    const data = new Float32Array(resolution * resolution);
    // The largest value of u + bend term (at u = 1 on the top and bottom rows) maps to `maximum`.
    const sweepRange = 1 + 0.25 * shape.bend;
    for (let row = 0; row < resolution; row++) {
        const v = (row + 0.5) / resolution;
        for (let column = 0; column < resolution; column++) {
            const u = (column + 0.5) / resolution;
            let sweep = u + shape.bend * (v - 0.5) * (v - 0.5);
            for (const feature of shape.features) sweep += featureAt(feature, u, v);
            const normalized = Math.min(Math.max(sweep / sweepRange, 0), 1);
            data[row * resolution + column] = shape.minimum + (shape.maximum - shape.minimum) * normalized;
        }
    }
    return { width: resolution, height: resolution, data };
}

function featureAt(feature: FaceShadowFeature, u: number, v: number): number {
    const du = (u - feature.center[0]) / feature.width[0];
    const dv = (v - feature.center[1]) / feature.width[1];
    return feature.amount * Math.exp(-0.5 * (du * du + dv * dv));
}

/**
 * Bilinear lookup with clamp-to-edge at map coordinates (u, v), texel centres at (i + 0.5) / size. Mirrors
 * sampleThresholdMap in FaceSdfShadow.cs.slang; coordinates outside [0, 1] read the edge texels.
 */
export function sampleFaceShadowMap(map: FaceShadowMap, u: number, v: number): number {
    const x = u * map.width - 0.5;
    const y = v * map.height - 0.5;
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const fx = x - x0;
    const fy = y - y0;
    const texel = (column: number, row: number): number => {
        const c = Math.min(Math.max(column, 0), map.width - 1);
        const r = Math.min(Math.max(row, 0), map.height - 1);
        return map.data[r * map.width + c]!;
    };
    const top = texel(x0, y0) * (1 - fx) + texel(x0 + 1, y0) * fx;
    const bottom = texel(x0, y0 + 1) * (1 - fx) + texel(x0 + 1, y0 + 1) * fx;
    return top * (1 - fy) + bottom * fy;
}

/**
 * Shadow coverage (1 = shadow) of a face point with map value `mapValue` for light threshold `threshold`: lit when the
 * map value exceeds the threshold, with a smoothstep band of total width `softness` for anti-aliasing.
 * Mirrors shadowCoverage in FaceSdfShadow.cs.slang.
 */
export function faceShadowCoverage(mapValue: number, threshold: number, softness: number): number {
    if (softness <= 0) return mapValue > threshold ? 0 : 1;
    const x = Math.min(Math.max((mapValue - (threshold - 0.5 * softness)) / softness, 0), 1);
    return 1 - x * x * (3 - 2 * x);
}

/** Orthonormal head axes in node-local space, rebuilt from the binding (forward kept, up made orthogonal). */
export interface HeadAxes {
    readonly side: Vec3;
    readonly up: Vec3;
    readonly forward: Vec3;
}

/** The head axes of a binding: forward normalised, side = cross(up, forward), up = cross(forward, side). */
export function headAxes(binding: CharacterHeadBinding): HeadAxes {
    const forward = normalize([...binding.forward]);
    const side = normalize(cross([...binding.up], forward));
    return { side, up: cross(forward, side), forward };
}

/** Light threshold of one head for one frame. */
export interface HeadLightThreshold {
    /** Light threshold t in [0, 1]: faded horizontal angle between light and forward over pi. */
    readonly threshold: number;
    /** True when the light comes from the character's right (-side): the map is sampled at u -> 1 - u. */
    readonly mirrored: boolean;
}

/**
 * Threshold and mirroring for a light direction (towards the light) given in the head's node-local space. The
 * horizontal angle phi = atan2(|side component|, forward component) gives t = phi / pi. As the light's elevation above
 * or below the head's horizontal plane rises from `elevationFadeStartDegrees` to 90 deg, t fades smoothly to 0 (no
 * face shadow): the azimuth of a near-vertical light is unstable, and anime face shading keeps overhead and under
 * lights flat rather than painting a side shadow that flips as the light crosses the vertical.
 */
export function faceShadowThreshold(lightLocal: readonly number[], axes: HeadAxes, elevationFadeStartDegrees: number): HeadLightThreshold {
    const length = Math.hypot(lightLocal[0]!, lightLocal[1]!, lightLocal[2]!);
    if (!(length > 0)) return { threshold: 0, mirrored: false };
    const sideComponent = dot(lightLocal, axes.side) / length;
    const upComponent = dot(lightLocal, axes.up) / length;
    const forwardComponent = dot(lightLocal, axes.forward) / length;
    const azimuthThreshold = Math.atan2(Math.abs(sideComponent), forwardComponent) / Math.PI;
    const elevationDegrees = Math.asin(Math.min(Math.abs(upComponent), 1)) / kRadiansPerDegree;
    let fade = 0;
    if (elevationFadeStartDegrees < kRightAngle) {
        const x = Math.min(Math.max((elevationDegrees - elevationFadeStartDegrees) / (kRightAngle - elevationFadeStartDegrees), 0), 1);
        fade = x * x * (3 - 2 * x);
    }
    return { threshold: azimuthThreshold * (1 - fade), mirrored: sideComponent < 0 };
}

/**
 * Head-planar projection of one head for one frame: map coordinates of a world position p are
 * u = dot(uRow, [p, 1]) and v = dot(vRow, [p, 1]).
 */
export interface HeadFrameProjection {
    readonly uRow: [number, number, number, number];
    readonly vRow: [number, number, number, number];
    readonly axes: HeadAxes;
}

/**
 * The projection rows for a head whose node has world matrix `world` (column vectors, world * p). A world point is
 * taken back to node-local space, offset by the head origin, and measured along side (u) and -up (v, image rows run
 * downwards) in units of `faceSize`.
 */
export function headFrameProjection(binding: CharacterHeadBinding, world: float4x4, faceSize: number): HeadFrameProjection {
    const axes = headAxes(binding);
    const worldToLocal = inverse(world);
    const row = (axis: Vec3, sign: number): [number, number, number, number] => {
        const scale = sign / faceSize;
        const result: [number, number, number, number] = [0, 0, 0, 0];
        for (let column = 0; column < 4; column++) {
            let sum = 0;
            for (let k = 0; k < 3; k++) sum += axis[k]! * worldToLocal.get(k, column);
            result[column] = sum * scale;
        }
        result[3] = result[3] - scale * dot(axis, binding.origin) + 0.5;
        return result;
    };
    return { uRow: row(axes.side, 1), vRow: row(axes.up, -1), axes };
}

/** A world direction in the node-local space of `world` (by the inverse of its upper 3 x 3), not normalised. */
export function worldDirectionToLocal(world: float4x4, direction: readonly number[]): Vec3 {
    const worldToLocal = inverse(world);
    const result: Vec3 = [0, 0, 0];
    for (let r = 0; r < 3; r++) {
        result[r] =
            worldToLocal.get(r, 0) * direction[0]! + worldToLocal.get(r, 1) * direction[1]! + worldToLocal.get(r, 2) * direction[2]!;
    }
    return result;
}

/** Map coordinates of world point `position` under a projection. */
export function projectToFace(projection: HeadFrameProjection, position: readonly number[]): [number, number] {
    const apply = (row: readonly number[]): number => row[0]! * position[0]! + row[1]! * position[1]! + row[2]! * position[2]! + row[3]!;
    return [apply(projection.uRow), apply(projection.vRow)];
}

function dot(a: readonly number[], b: readonly number[]): number {
    return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function cross(a: readonly number[], b: readonly number[]): Vec3 {
    return [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
}

function normalize(vector: readonly number[]): Vec3 {
    const length = Math.hypot(vector[0]!, vector[1]!, vector[2]!);
    return [vector[0]! / length, vector[1]! / length, vector[2]! / length];
}
