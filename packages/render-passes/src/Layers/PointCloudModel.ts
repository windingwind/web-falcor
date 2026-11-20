/**
 * PointCloudLayer model: the settings of the PointCloudLayer pass, their validation, the seeded surface sampling that
 * places the points on the scene triangles, and a CPU reference (float64) of the per-point parts of
 * PointCloudPoints.cs.slang and PointCloudSplat.3d.slang (drift and splat size). The pass and the tests use it.
 *
 * Sampling (once per scene, density, seed and point budget; never per frame):
 *  - every triangle mesh instance i gets n_i = floor(d * A_i + u_i) points, with A_i the world-space area of the
 *    instance at build time (bind pose, build transform), d the density (lowered to maxPoints / total area when the
 *    budget would be exceeded) and u_i an H09 seeded uniform, so the expected count is exactly d * A_i;
 *  - point k of instance i picks a triangle with probability proportional to its area (inverse CDF of a seeded
 *    uniform) and a uniform position inside it with the square-root mapping b0 = 1 - sqrt(r1), b1 = sqrt(r1) (1 - r2),
 *    b2 = sqrt(r1) r2 (R. Osada, T. Funkhouser, B. Chazelle and D. Dobkin, "Shape Distributions", ACM TOG 21(4), 2002);
 *  - all numbers of instance i come from its own seed seededHash(seed, i), so editing one instance does not move the
 *    points of another.
 * A point is stored as an anchor (instance, triangle, barycentrics), not as a position: every frame the GPU evaluates
 * the anchor on the current vertex buffer and world matrix, so points stay on animated and CPU-skinned surfaces.
 *
 * Point ID (the optional `pointId` output): 1 + the index of the point in the anchor list, which is ordered by instance
 * and then by k; 0 is the background. IDs depend only on the scene geometry, density, seed and maxPoints.
 *
 * Drift ("dynamic fragmentation"): a point selected with probability fragmentShare is displaced on every axis a by
 *     fragmentation * (2 * noise_a(time * fragmentFrequency + phase) - 1)
 * with noise_a the H09 cubic value noise of the point's own seed and a per-point phase in [0, 1). It is a closed-form
 * function of the explicit time, so any time renders the same whatever was rendered before.
 */

import { seededHash, seededUniform, seededValueNoise1D, type PropertyValue, type SceneMeshDesc } from "@web-falcor/falcor";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** How the splat size is given. Values mirror kSizeMode* in PointCloudSplat.3d.slang. */
export enum PointSizeMode {
    /** Every point is `pixelSize` pixels wide, at any distance. */
    Pixels = 0,
    /** Every point is `worldSize` world units wide: its pixel width falls off with view depth. */
    World = 1,
}

/** Footprint of a splat. Values mirror kShape* in PointCloudSplat.3d.slang. */
export enum PointShape {
    /** A screen-aligned square. */
    Square = 0,
    /** A round dot: the square's inscribed disc. */
    Disc = 1,
}

/** Where a point's colour comes from. Values mirror kColorSource* in PointCloudPoints.cs.slang. */
export enum PointColorSource {
    /** The material's diffuse albedo at the point (the base colour of non-metals, as GBufferRaster diffuseOpacity). */
    Albedo = 0,
    /** Direct light of the scene's analytic lights through the material BSDF, unshadowed, plus emission. */
    Shaded = 1,
}

/** Settings of the PointCloudLayer pass (the pass properties). */
export interface PointCloudSettings {
    /** Points per square world unit of triangle surface. */
    readonly density: number;
    /** Point budget: above it the density is lowered so that the expected point count equals the budget. */
    readonly maxPoints: number;
    /** Seed of the sampling and of the drift (uint32). */
    readonly seed: number;
    readonly sizeMode: PointSizeMode;
    /** Splat width in pixels (sizeMode Pixels). */
    readonly pixelSize: number;
    /** Splat width in world units (sizeMode World). */
    readonly worldSize: number;
    readonly shape: PointShape;
    readonly colorSource: PointColorSource;
    /** Peak drift of a fragmenting point per axis, in world units (0 = points stay on the surface). */
    readonly fragmentation: number;
    /** Share of the points that drift, in [0, 1]. */
    readonly fragmentShare: number;
    /** Drift noise frequency in Hz: lattice values of the drift noise per second. */
    readonly fragmentFrequency: number;
    /** Evaluation time in seconds for the drift; the layer is a pure function of it. */
    readonly time: number;
}

// 1e6 points per square unit is a point every millimetre on a metre-scale scene; finer needs far more than the budget.
const kMaximumDensity = 1e6;
// 4e6 points keep the 64-thread dispatch below WebGPU's 65535 workgroups per dimension, and the 32-byte point records
// (128 MB) inside the default 128 MiB storage-binding limit.
export const kMaximumPointCount = 4_000_000;
const kMaximumSeed = 0xffffffff;
// Wider splats read as tiles, not points; also bounds the overdraw of a near point.
export const kMaximumPixelSize = 64;
// Below half a pixel a square splat covers no pixel centre most of the time.
const kMinimumPixelSize = 0.5;
// 1 micrometre to 1 km covers every scene scale we load.
const kMinimumWorldSize = 1e-6;
const kMaximumWorldSize = 1e3;
const kMaximumFragmentation = 1e3;
const kMaximumFragmentFrequency = 10;
// time * fragmentFrequency + phase must stay inside the H09 noise domain (+/-2^20): 1e5 s * 10 Hz + 1 < 2^20.
const kMaximumTime = 1e5;

// H09 streams of the sampling, addressed by the global seed and the instance index ...
const kInstanceSeedStream = 1;
const kInstanceCountStream = 2;
// ... and by the instance seed and the point's index within the instance.
const kTriangleStream = 3;
const kBarycentricRadiusStream = 4;
const kBarycentricSplitStream = 5;
// Drift streams, addressed by the global seed and the point index; mirror kPoint*Stream in PointCloudPoints.cs.slang.
const kPointSeedStream = 6;
const kPointPhaseStream = 7;
const kPointSelectStream = 8;
// The three axes of the drift noise use streams 0, 1, 2 of the point's own seed.
const kDriftAxisCount = 3;

/** Bytes per anchor in the GPU anchor buffer (PointAnchor in PointCloudPoints.cs.slang). */
export const kAnchorStride = 16;

/** Defaults: 400 points per square unit (a point every 5 cm on a metre-scale scene), 2-pixel squares, albedo colour. */
export const kDefaultPointCloud: PointCloudSettings = {
    density: 400,
    maxPoints: 1_000_000,
    seed: 0,
    sizeMode: PointSizeMode.Pixels,
    pixelSize: 2,
    worldSize: 0.02,
    shape: PointShape.Square,
    colorSource: PointColorSource.Albedo,
    fragmentation: 0,
    fragmentShare: 1,
    fragmentFrequency: 1,
    time: 0,
};

/** Reads one settings update; throws (naming the property) on the first invalid value. */
export function readPointCloudSettings(reader: PropertyReader, current: PointCloudSettings): PointCloudSettings {
    return {
        density: reader.number("density", current.density, 0, kMaximumDensity),
        maxPoints: reader.integer("maxPoints", current.maxPoints, 1, kMaximumPointCount),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        sizeMode: reader.enumeration("sizeMode", current.sizeMode, PointSizeMode),
        pixelSize: reader.number("pixelSize", current.pixelSize, kMinimumPixelSize, kMaximumPixelSize),
        worldSize: reader.number("worldSize", current.worldSize, kMinimumWorldSize, kMaximumWorldSize),
        shape: reader.enumeration("shape", current.shape, PointShape),
        colorSource: reader.enumeration("colorSource", current.colorSource, PointColorSource),
        fragmentation: reader.number("fragmentation", current.fragmentation, 0, kMaximumFragmentation),
        fragmentShare: reader.number("fragmentShare", current.fragmentShare, 0, 1),
        fragmentFrequency: reader.number("fragmentFrequency", current.fragmentFrequency, 0, kMaximumFragmentFrequency),
        time: reader.number("time", current.time, -kMaximumTime, kMaximumTime),
    };
}

/** The settings as pass properties, enums by name. */
export function pointCloudProperties(settings: PointCloudSettings): Record<string, PropertyValue> {
    return {
        density: settings.density,
        maxPoints: settings.maxPoints,
        seed: settings.seed,
        sizeMode: PointSizeMode[settings.sizeMode]!,
        pixelSize: settings.pixelSize,
        worldSize: settings.worldSize,
        shape: PointShape[settings.shape]!,
        colorSource: PointColorSource[settings.colorSource]!,
        fragmentation: settings.fragmentation,
        fragmentShare: settings.fragmentShare,
        fragmentFrequency: settings.fragmentFrequency,
        time: settings.time,
    };
}

/** The parts of the settings the sampling depends on; the anchors are rebuilt only when one of them changes. */
export interface SamplingSettings {
    readonly density: number;
    readonly maxPoints: number;
    readonly seed: number;
}

/** Where a point sits on the scene surface: a position inside one triangle of one mesh instance. */
export interface PointAnchor {
    /** Geometry instance index (= index into Scene.getTriangleMeshSources()). */
    readonly instance: number;
    /** Triangle index within the instance's mesh. */
    readonly triangle: number;
    /** Barycentric weight of the triangle's second vertex (float32). */
    readonly b1: number;
    /** Barycentric weight of the third vertex (float32); the first vertex gets 1 - b1 - b2. */
    readonly b2: number;
}

/** The result of sampling a scene. */
export interface PointSampling {
    /** All points, ordered by instance and then by their index within the instance; point ID = index + 1. */
    readonly anchors: readonly PointAnchor[];
    /** Points per instance (same order as the meshes). */
    readonly instanceCounts: readonly number[];
    /** World-space area per instance at build time. */
    readonly instanceAreas: readonly number[];
    /** The density actually used: the requested one, or lower where the budget applies. */
    readonly effectiveDensity: number;
}

type Point3 = [number, number, number];

/** Seeded, area-weighted sampling of the triangle meshes; see the file comment. */
export function samplePointAnchors(meshes: readonly Readonly<SceneMeshDesc>[], settings: SamplingSettings): PointSampling {
    const cumulativeAreas = meshes.map((mesh) => cumulativeTriangleAreas(mesh));
    const instanceAreas = cumulativeAreas.map((cumulative) => (cumulative.length > 0 ? cumulative[cumulative.length - 1]! : 0));
    const totalArea = instanceAreas.reduce((sum, area) => sum + area, 0);
    const effectiveDensity = totalArea > 0 ? Math.min(settings.density, settings.maxPoints / totalArea) : 0;

    const anchors: PointAnchor[] = [];
    const instanceCounts: number[] = [];
    meshes.forEach((_mesh, instance) => {
        const area = instanceAreas[instance]!;
        const count = area > 0 ? Math.floor(effectiveDensity * area + seededUniform(settings.seed, instance, kInstanceCountStream)) : 0;
        instanceCounts.push(count);
        const instanceSeed = seededHash(settings.seed, instance, kInstanceSeedStream);
        const cumulative = cumulativeAreas[instance]!;
        for (let point = 0; point < count; point++) {
            const triangle = findTriangle(cumulative, seededUniform(instanceSeed, point, kTriangleStream) * area);
            const radius = Math.sqrt(seededUniform(instanceSeed, point, kBarycentricRadiusStream));
            const split = seededUniform(instanceSeed, point, kBarycentricSplitStream);
            anchors.push({ instance, triangle, b1: Math.fround(radius * (1 - split)), b2: Math.fround(radius * split) });
        }
    });
    return { anchors, instanceCounts, instanceAreas, effectiveDensity };
}

/** The anchors packed for the GPU (PointAnchor in PointCloudPoints.cs.slang: uint instance, uint triangle, float2). */
export function packAnchors(anchors: readonly PointAnchor[]): ArrayBuffer {
    const bytes = new ArrayBuffer(anchors.length * kAnchorStride);
    const words = new Uint32Array(bytes);
    const floats = new Float32Array(bytes);
    anchors.forEach((anchor, index) => {
        const base = (index * kAnchorStride) / 4;
        words[base] = anchor.instance;
        words[base + 1] = anchor.triangle;
        floats[base + 2] = anchor.b1;
        floats[base + 3] = anchor.b2;
    });
    return bytes;
}

/**
 * World position of an anchor on the build-time geometry (bind pose, build transform): the CPU reference of the GPU
 * evaluation for meshes that are not animated.
 */
export function anchorWorldPosition(meshes: readonly Readonly<SceneMeshDesc>[], anchor: PointAnchor): Point3 {
    const mesh = meshes[anchor.instance]!;
    const [p0, p1, p2] = triangleWorldPositions(mesh, anchor.triangle);
    const b0 = 1 - anchor.b1 - anchor.b2;
    return [0, 1, 2].map((axis) => b0 * p0[axis]! + anchor.b1 * p1[axis]! + anchor.b2 * p2[axis]!) as Point3;
}

/** Drift of point `pointIndex` at `time` (CPU reference of pointDrift() in PointCloudPoints.cs.slang). */
export function pointDrift(settings: PointCloudSettings, pointIndex: number): Point3 {
    if (settings.fragmentation === 0) return [0, 0, 0];
    if (!(seededUniform(settings.seed, pointIndex, kPointSelectStream) < settings.fragmentShare)) return [0, 0, 0];
    const pointSeed = seededHash(settings.seed, pointIndex, kPointSeedStream);
    // The host passes time * frequency rounded to float32; the shader adds the phase in float32.
    const position = Math.fround(driftNoiseTime(settings) + seededUniform(settings.seed, pointIndex, kPointPhaseStream));
    const drift: Point3 = [0, 0, 0];
    for (let axis = 0; axis < kDriftAxisCount; axis++) {
        drift[axis] = settings.fragmentation * (2 * seededValueNoise1D(position, pointSeed, axis) - 1);
    }
    return drift;
}

/** The drift noise coordinate shared by all points: time * fragmentFrequency in float32 (gNoiseTime). */
export function driftNoiseTime(settings: PointCloudSettings): number {
    return Math.fround(settings.time * settings.fragmentFrequency);
}

/** Camera and viewport quantities that the splat size needs. */
export interface SplatView {
    /** Vertical FOV in radians. */
    readonly fovY: number;
    /** Viewport height in pixels. */
    readonly viewportHeight: number;
}

/**
 * Splat width in pixels at `viewDepth` (CPU reference of splatPixelSize() in PointCloudSplat.3d.slang). A
 * fronto-parallel square of side s at depth z projects to a square of side s / (z * Pz) pixels, Pz = 2 tan(fovY / 2) / H;
 * the result is capped at kMaximumPixelSize.
 */
export function splatPixelSize(settings: PointCloudSettings, view: SplatView, viewDepth: number): number {
    if (settings.sizeMode === PointSizeMode.Pixels) return settings.pixelSize;
    return Math.min(settings.worldSize / (viewDepth * pixelSizePerDepth(view)), kMaximumPixelSize);
}

/** World size of one pixel per unit of view depth: 2 tan(fovY / 2) / viewport height. */
export function pixelSizePerDepth(view: SplatView): number {
    return (2 * Math.tan(0.5 * view.fovY)) / view.viewportHeight;
}

/** Running sum of the world-space triangle areas of a mesh (float64). */
function cumulativeTriangleAreas(mesh: Readonly<SceneMeshDesc>): Float64Array {
    const triangleCount = Math.floor(mesh.indices.length / 3);
    const cumulative = new Float64Array(triangleCount);
    let sum = 0;
    for (let triangle = 0; triangle < triangleCount; triangle++) {
        const [p0, p1, p2] = triangleWorldPositions(mesh, triangle);
        const edge1 = subtract(p1, p0);
        const edge2 = subtract(p2, p0);
        const normal = cross(edge1, edge2);
        sum += 0.5 * Math.hypot(normal[0], normal[1], normal[2]);
        cumulative[triangle] = sum;
    }
    return cumulative;
}

/** First triangle whose running area exceeds `target`: zero-area triangles are never picked. */
function findTriangle(cumulative: Float64Array, target: number): number {
    let low = 0;
    let high = cumulative.length - 1;
    while (low < high) {
        const middle = (low + high) >>> 1;
        if (cumulative[middle]! > target) high = middle;
        else low = middle + 1;
    }
    return low;
}

function triangleWorldPositions(mesh: Readonly<SceneMeshDesc>, triangle: number): [Point3, Point3, Point3] {
    const corner = (offset: number): Point3 => {
        const position = mesh.vertices[mesh.indices[triangle * 3 + offset]!]!.position;
        return transformPoint(mesh, [position.x, position.y, position.z]);
    };
    return [corner(0), corner(1), corner(2)];
}

/** The mesh's build transform (row-major, identity when absent) applied to a point. */
function transformPoint(mesh: Readonly<SceneMeshDesc>, point: Point3): Point3 {
    if (!mesh.transform) return point;
    const m = mesh.transform.data;
    const [x, y, z] = point;
    return [
        m[0]! * x + m[1]! * y + m[2]! * z + m[3]!,
        m[4]! * x + m[5]! * y + m[6]! * z + m[7]!,
        m[8]! * x + m[9]! * y + m[10]! * z + m[11]!,
    ];
}

function subtract(a: Point3, b: Point3): Point3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Point3, b: Point3): Point3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
