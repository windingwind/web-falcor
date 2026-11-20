/**
 * LidarScanModel: the CPU side of the LidarScan sensor model — settings, their validation, the scan pattern (ring
 * elevations, column azimuths) and the sensor frame. LidarScan.ts uploads the beam direction tables built here, and the
 * tests use the same functions for their analytic references, so the GPU and the reference cast identical beams.
 *
 * Conventions (ROS REP 103 for the sensor frame):
 *  - sensor frame: x forward, y left, z up; right-handed;
 *  - elevation: degrees above the sensor's horizontal (x-y) plane, positive up;
 *  - azimuth: degrees around +z from +x, counter-clockwise seen from above (positive = to the left);
 *  - rows (rings) top to bottom in the order of the elevation table; columns left to right as seen from the sensor,
 *    i.e. decreasing azimuth, so a full sweep reads like a panorama.
 */

import { seededHash } from "@web-falcor/falcor";
import type { PropertyReader, Vector3 } from "../Utils/PropertyReader.js";

const kPassName = "LidarScan";

// 256 rings is twice the densest spinning sensors on the market (128 channels, e.g. Ouster OS1-128, Hesai OT128).
export const kMaximumChannels = 256;
// 8192 columns is 0.044 degrees per column over a full sweep, finer than any spinning sensor's horizontal resolution.
// It also stays within WebGPU's guaranteed 8192 texel 2D texture limit.
export const kMaximumColumns = 8192;
// Any finite range is meaningful in some unit system; 1e6 bounds float32 hit distances to about 0.06 units of rounding.
export const kMaximumRange = 1e6;
// One sigma of range noise beyond 1000 units is not a sensor model any more.
export const kMaximumRangeNoise = 1000;
// Position bound for an explicit sensor pose (matches kMaximumRange).
const kMaximumPosition = kMaximumRange;
// A pose direction shorter than this, or forward and up closer to parallel than this sine, has no defined frame.
const kMinimumDirectionLength = 1e-6;
const kMinimumForwardUpSine = 1e-4;
const kUint32Max = 0xffffffff;
const kRadiansPerDegree = Math.PI / 180;
// Independent seededHash stream that turns (seed, sweepIndex) into the per-sweep seed; LidarScan.cs.slang uses
// streams 1 to 3 per beam, so the sweep stream sits apart from them.
const kSweepSeedStream = 0x5eed;

/** Where the sensor sits. Values are read by name. */
export enum LidarPoseSource {
    /** The scene camera's position, view direction (forward) and up vector; follows the camera every frame. */
    Camera = 0,
    /** The `position`, `forward` and `up` properties. */
    Explicit = 1,
}

/** How the ring elevations are given. */
export enum LidarElevationMode {
    /** `channels` rings evenly spaced from `elevationMax` (row 0) down to `elevationMin` (last row), both included. */
    Uniform = 0,
    /** `elevationTable` lists one elevation per ring, in row order (its length must equal `channels`). */
    Table = 1,
}

/** What the intensity image holds. Values mirror kIntensity* in LidarScan.cs.slang. */
export enum LidarIntensityModel {
    /** |cos(incidence)| against the geometric face normal; materials are ignored. */
    Cosine = 0,
    /** |cos(incidence)| x the luminance of the material's diffuse reflection albedo at the hit (Lambertian proxy). */
    CosineAlbedo = 1,
}

/** Frame of the positions in the point buffer. Values mirror kPointFrame* in LidarScan.cs.slang. */
export enum LidarPointFrame {
    /** Sensor frame (x forward, y left, z up, origin at the sensor). */
    Sensor = 0,
    /** World frame of the scene. */
    World = 1,
}

/** Every LidarScan setting; see docs/lidar-scan.md for ranges and defaults. */
export interface LidarScanSettings {
    readonly poseSource: LidarPoseSource;
    readonly position: Vector3;
    readonly forward: Vector3;
    readonly up: Vector3;
    readonly channels: number;
    readonly elevationMode: LidarElevationMode;
    /** Degrees. */
    readonly elevationMin: number;
    /** Degrees. */
    readonly elevationMax: number;
    /** Degrees, one per ring (Table mode). */
    readonly elevationTable: readonly number[];
    readonly columns: number;
    /** Degrees. */
    readonly azimuthMin: number;
    /** Degrees. */
    readonly azimuthMax: number;
    readonly minRange: number;
    readonly maxRange: number;
    readonly dropoutProbability: number;
    readonly rangeNoiseSigma: number;
    readonly seed: number;
    readonly sweepIndex: number;
    readonly intensityModel: LidarIntensityModel;
    readonly pointFrame: LidarPointFrame;
}

/**
 * Defaults: a 32-ring sensor with the vertical field of view of a Velodyne HDL-32E (about +10 to -30 degrees),
 * 1024 columns over a full sweep (an Ouster OS1 mode), 0.5 to 100 units of range, noise and dropout off.
 */
export const kDefaultLidarScanSettings: LidarScanSettings = {
    poseSource: LidarPoseSource.Camera,
    position: [0, 0, 0],
    forward: [0, 0, -1],
    up: [0, 1, 0],
    channels: 32,
    elevationMode: LidarElevationMode.Uniform,
    elevationMin: -30,
    elevationMax: 10,
    elevationTable: [],
    columns: 1024,
    azimuthMin: -180,
    azimuthMax: 180,
    minRange: 0.5,
    maxRange: 100,
    dropoutProbability: 0,
    rangeNoiseSigma: 0,
    seed: 0,
    sweepIndex: 0,
    intensityModel: LidarIntensityModel.CosineAlbedo,
    pointFrame: LidarPointFrame.Sensor,
};

/** Orthonormal sensor frame in world space. */
export interface SensorFrame {
    readonly position: Vector3;
    readonly forward: Vector3;
    readonly left: Vector3;
    readonly up: Vector3;
}

/**
 * Reads a whole LidarScan update and checks the constraints between properties; throws without side effects when any
 * value is invalid. Unknown property names are rejected.
 */
export function readLidarScanSettings(reader: PropertyReader, current: LidarScanSettings): LidarScanSettings {
    const settings: LidarScanSettings = {
        poseSource: reader.enumeration("poseSource", current.poseSource, LidarPoseSource),
        position: reader.vector3("position", current.position, -kMaximumPosition, kMaximumPosition),
        forward: reader.vector3("forward", current.forward, -1, 1),
        up: reader.vector3("up", current.up, -1, 1),
        channels: reader.integer("channels", current.channels, 1, kMaximumChannels),
        elevationMode: reader.enumeration("elevationMode", current.elevationMode, LidarElevationMode),
        elevationMin: reader.number("elevationMin", current.elevationMin, -90, 90),
        elevationMax: reader.number("elevationMax", current.elevationMax, -90, 90),
        elevationTable: reader.numberList("elevationTable", current.elevationTable, -90, 90, 0, kMaximumChannels),
        columns: reader.integer("columns", current.columns, 1, kMaximumColumns),
        azimuthMin: reader.number("azimuthMin", current.azimuthMin, -360, 360),
        azimuthMax: reader.number("azimuthMax", current.azimuthMax, -360, 360),
        minRange: reader.number("minRange", current.minRange, 0, kMaximumRange),
        maxRange: reader.number("maxRange", current.maxRange, 0, kMaximumRange),
        dropoutProbability: reader.number("dropoutProbability", current.dropoutProbability, 0, 1),
        rangeNoiseSigma: reader.number("rangeNoiseSigma", current.rangeNoiseSigma, 0, kMaximumRangeNoise),
        seed: reader.integer("seed", current.seed, 0, kUint32Max),
        sweepIndex: reader.integer("sweepIndex", current.sweepIndex, 0, kUint32Max),
        intensityModel: reader.enumeration("intensityModel", current.intensityModel, LidarIntensityModel),
        pointFrame: reader.enumeration("pointFrame", current.pointFrame, LidarPointFrame),
    };
    reader.rejectUnknown();
    validateConsistency(settings);
    return settings;
}

/** The settings as Properties values, enums by name; feeding them back to readLidarScanSettings is a no-op. */
export function lidarScanProperties(settings: LidarScanSettings): Record<string, number | string | number[]> {
    return {
        poseSource: LidarPoseSource[settings.poseSource]!,
        position: [...settings.position],
        forward: [...settings.forward],
        up: [...settings.up],
        channels: settings.channels,
        elevationMode: LidarElevationMode[settings.elevationMode]!,
        elevationMin: settings.elevationMin,
        elevationMax: settings.elevationMax,
        elevationTable: [...settings.elevationTable],
        columns: settings.columns,
        azimuthMin: settings.azimuthMin,
        azimuthMax: settings.azimuthMax,
        minRange: settings.minRange,
        maxRange: settings.maxRange,
        dropoutProbability: settings.dropoutProbability,
        rangeNoiseSigma: settings.rangeNoiseSigma,
        seed: settings.seed,
        sweepIndex: settings.sweepIndex,
        intensityModel: LidarIntensityModel[settings.intensityModel]!,
        pointFrame: LidarPointFrame[settings.pointFrame]!,
    };
}

/** Elevation of every ring in degrees, in row order. */
export function ringElevations(settings: LidarScanSettings): number[] {
    if (settings.elevationMode === LidarElevationMode.Table) return [...settings.elevationTable];
    if (settings.channels === 1) return [0.5 * (settings.elevationMin + settings.elevationMax)];
    const spacing = (settings.elevationMax - settings.elevationMin) / (settings.channels - 1);
    return Array.from({ length: settings.channels }, (_, ring) => settings.elevationMax - ring * spacing);
}

/**
 * Azimuth of every column in degrees: the azimuth range split into `columns` equal steps, each column at the centre of
 * its step, from azimuthMax (column 0, leftmost) down to azimuthMin.
 */
export function columnAzimuths(settings: LidarScanSettings): number[] {
    const step = (settings.azimuthMax - settings.azimuthMin) / settings.columns;
    return Array.from({ length: settings.columns }, (_, column) => settings.azimuthMax - (column + 0.5) * step);
}

/**
 * Per-ring (cos, sin) of the elevation, as float32 pairs for the shader. The beam of ring r and column c points along
 * (cosE cosA, cosE sinA, sinE) in the sensor frame.
 */
export function ringDirectionTable(settings: LidarScanSettings): Float32Array {
    return cosineSineTable(ringElevations(settings));
}

/** Per-column (cos, sin) of the azimuth, as float32 pairs for the shader. */
export function columnDirectionTable(settings: LidarScanSettings): Float32Array {
    return cosineSineTable(columnAzimuths(settings));
}

/** Beam direction of a ring/column in the sensor frame, from the float32 tables the shader reads. */
export function sensorBeamDirection(ringTable: Float32Array, columnTable: Float32Array, ring: number, column: number): Vector3 {
    const cosElevation = ringTable[2 * ring]!;
    const sinElevation = ringTable[2 * ring + 1]!;
    return [cosElevation * columnTable[2 * column]!, cosElevation * columnTable[2 * column + 1]!, sinElevation];
}

/** World-space direction of a sensor-frame vector. */
export function sensorToWorldDirection(frame: SensorFrame, direction: Vector3): Vector3 {
    const [x, y, z] = direction;
    return [0, 1, 2].map((axis) => frame.forward[axis]! * x + frame.left[axis]! * y + frame.up[axis]! * z) as Vector3;
}

/**
 * Orthonormal sensor frame from a position, a forward direction and an up hint: up is made orthogonal to forward
 * (Gram-Schmidt) and left = up x forward. Throws when forward or up is degenerate or they are parallel.
 */
export function sensorFrame(position: Vector3, forward: Vector3, upHint: Vector3): SensorFrame {
    const forwardUnit = normalized(forward, "forward");
    const upHintUnit = normalized(upHint, "up");
    const along = dot(upHintUnit, forwardUnit);
    const upOrthogonal: Vector3 = [0, 1, 2].map((axis) => upHintUnit[axis]! - along * forwardUnit[axis]!) as Vector3;
    if (Math.hypot(...upOrthogonal) < kMinimumForwardUpSine) {
        throw new Error(`${kPassName}: 'forward' and 'up' must not be parallel`);
    }
    const up = normalized(upOrthogonal, "up");
    return { position: [...position], forward: forwardUnit, left: cross(up, forwardUnit), up };
}

/** Per-sweep seed: one hash of (seed, sweepIndex), so every sweep of a seed draws an independent pattern. */
export function lidarSweepSeed(seed: number, sweepIndex: number): number {
    return seededHash(seed, sweepIndex, kSweepSeedStream);
}

function validateConsistency(settings: LidarScanSettings): void {
    if (settings.elevationMin > settings.elevationMax) {
        throw new Error(`${kPassName}: elevationMin (${settings.elevationMin}) must not exceed elevationMax (${settings.elevationMax})`);
    }
    const azimuthSpan = settings.azimuthMax - settings.azimuthMin;
    if (!(azimuthSpan > 0 && azimuthSpan <= 360)) {
        throw new Error(
            `${kPassName}: azimuthMax - azimuthMin must be in (0, 360] degrees, got ${settings.azimuthMin} to ${settings.azimuthMax}`,
        );
    }
    if (settings.minRange >= settings.maxRange) {
        throw new Error(`${kPassName}: minRange (${settings.minRange}) must be below maxRange (${settings.maxRange})`);
    }
    if (settings.elevationMode === LidarElevationMode.Table && settings.elevationTable.length !== settings.channels) {
        throw new Error(`${kPassName}: elevationTable has ${settings.elevationTable.length} entries but channels is ${settings.channels}`);
    }
    // Throws for a degenerate explicit pose even while the camera drives the sensor, so a later switch cannot fail.
    sensorFrame(settings.position, settings.forward, settings.up);
}

function cosineSineTable(degrees: readonly number[]): Float32Array {
    const table = new Float32Array(2 * degrees.length);
    degrees.forEach((angle, index) => {
        table[2 * index] = Math.cos(angle * kRadiansPerDegree);
        table[2 * index + 1] = Math.sin(angle * kRadiansPerDegree);
    });
    return table;
}

function normalized(vector: Vector3, name: string): Vector3 {
    const length = Math.hypot(...vector);
    if (!(length >= kMinimumDirectionLength)) throw new Error(`${kPassName}: '${name}' must be a non-zero direction`);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function dot(a: Vector3, b: Vector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vector3, b: Vector3): Vector3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
