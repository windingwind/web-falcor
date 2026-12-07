/**
 * FallingSnow model: the settings of the FallingSnow pass, their validation, and a CPU reference (float64) of the
 * per-flake part of FallingSnow.cs.slang: where a flake is at a given time and how it is projected to a sprite. The
 * tests and anyone who wants to predict the layer use it.
 *
 * Flakes live in a cube of edge `volumeSize` centred on the camera. Flake i has a seeded start point b_i in the cube
 * and an unwrapped displacement D_i(t) that is a closed-form function of the explicit time t (no integrated state):
 *     D_i(t) = (wind - up * s_i) * t                                    steady fall and wind
 *            + gust * (1 - cos(2 pi f_g t)) / (2 pi f_g)                  integral of a gust velocity gust * sin(2 pi f_g t)
 *            + A_i * (cos(w_i t + p_i) * t1 + sin(w_i t + p_i) * t2)      per-flake flutter: a horizontal helix
 * with s_i the flake's fall speed, (t1, t2) a horizontal basis of the up axis and A_i, w_i, p_i its flutter amplitude,
 * angular frequency and phase. The position b_i + D_i(t) is wrapped into the camera's cube (modulo the edge on every
 * axis), so the field is stationary in world space and tiles seamlessly while the camera moves; any time can be
 * evaluated directly, in any order. Every per-flake random number is an H09 seeded uniform addressed by
 * (seed, flake index, stream); kStream* name the streams.
 *
 * Sprite of a flake (all in pixels of the output): the head is the projected position at t, the tail the projected
 * position at t - shutter (the same closed form, so the streak follows curved paths' chords exactly); the sprite is a
 * soft disc of radius R = clamp(sqrt(r^2 + c^2), kMinimumSpriteRadius, maxSpriteRadius) swept from head to tail, with
 * r the projected flake radius and c = defocusBlur * |1 - focusDistance / depth| a thin-lens-shaped circle of confusion.
 * Its profile is k(s) = (1 - s^2)^2 for s = distance / R < 1. The peak weight keeps the flake's coverage when the
 * sprite grows: opacity * min(1, r^2 / R^2) * (disc area) / (disc area + streak area) of the profile.
 *
 * Falling flakes only: the reserved V07 SnowAccumulation is not part of this model - there is no ground or surface
 * coverage, no build-up over time and no state that grows with time.
 */

import { seededUniform, type PropertyValue } from "@web-falcor/falcor";
import { enumNames, type PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { planarBasis } from "../Weather/SurfaceWetness.js";

/** Sky occlusion mode. Values mirror kSkyOcclusion* in FallingSnow.cs.slang. */
export enum SnowSkyOcclusion {
    /** Every flake is drawn. */
    None = 0,
    /** One upward visibility ray per flake through the scene BVH; flakes with geometry above them are not drawn. */
    RayTraced = 1,
}

/** Settings of the FallingSnow pass (the pass properties). */
export interface FallingSnowSettings {
    /** Evaluation time in seconds; the layer is a pure function of it (no history). */
    readonly time: number;
    /** Seed of every per-flake random number (uint32). */
    readonly seed: number;
    /** Flakes per cubic metre (world unit^3) of the volume; the flake count is floor(density * volumeSize^3). */
    readonly density: number;
    /** Edge of the camera-centred cube that holds the flakes (world units). */
    readonly volumeSize: number;
    /** Mean fall speed along -upAxis (world units / s). */
    readonly fallSpeed: number;
    /** Relative spread of the per-flake fall speed: s_i = fallSpeed * (1 + fallSpeedVariation * (2u - 1)). */
    readonly fallSpeedVariation: number;
    /** Steady wind velocity (world units / s), added to every flake. */
    readonly wind: Vector3;
    /** Peak gust velocity (world units / s); the gust velocity is gust * sin(2 pi gustFrequency t). */
    readonly gust: Vector3;
    /** Gust frequency in Hz. */
    readonly gustFrequency: number;
    /** Largest flutter (sway) radius of a flake (world units); per flake 50% - 100% of it. */
    readonly flutterAmplitude: number;
    /** Mean flutter frequency in Hz; per flake 50% - 150% of it. */
    readonly flutterFrequency: number;
    /** Median flake diameter (world units). */
    readonly flakeSize: number;
    /** Spread of the log-uniform size distribution in octaves: d_i = flakeSize * 2^(sizeVariation * (2u - 1)). */
    readonly sizeVariation: number;
    /** Peak coverage of a sharp, still flake in [0, 1]. */
    readonly opacity: number;
    /** Linear RGB colour of the flakes. */
    readonly colour: Vector3;
    /** Multiplier of `colour` (emitted / reflected radiance scale of the layer). */
    readonly brightness: number;
    /** Defocus blur in pixels: circle-of-confusion radius of a flake at infinity (0 = all flakes sharp). */
    readonly defocusBlur: number;
    /** View depth of the sharp plane for defocusBlur (world units). */
    readonly focusDistance: number;
    /** Shutter interval in seconds; the flake is swept from its position at time - shutter to time (0 = no motion blur). */
    readonly shutter: number;
    /** Longest streak in pixels; longer streaks are cut at the tail end. */
    readonly maxStreakLength: number;
    /** Largest sprite radius in pixels; bounds the cost of near or strongly defocused flakes. */
    readonly maxSpriteRadius: number;
    /** Depth range (world units) in front of a surface over which flakes fade out; 0 = hard depth test. */
    readonly surfaceFade: number;
    /** Flakes nearer to the camera than this view depth are not drawn (world units). */
    readonly near: number;
    /** World up axis; flakes fall along its negative. Normalised on use. */
    readonly upAxis: Vector3;
    readonly skyOcclusion: SnowSkyOcclusion;
    /** Length of the upward sky-occlusion ray (world units). */
    readonly skyOcclusionDistance: number;
}

/**
 * Defaults: fall speeds of snow aggregates are about 0.5 - 1.5 m/s, nearly independent of size (Locatelli and Hobbs,
 * "Fall speeds and masses of solid precipitation particles", J. Geophys. Res. 1974); flakes of a few millimetres to
 * about two centimetres; a 0.2 flakes/m^3 moderate snowfall in a 20 m volume gives 1600 flakes. The flutter radius and
 * frequency are a visual choice for gently swaying flakes. The shutter is a 180-degree shutter at 24 frames per second.
 */
export const kDefaultFallingSnow: FallingSnowSettings = Object.freeze({
    time: 0,
    seed: 0,
    density: 0.2,
    volumeSize: 20,
    fallSpeed: 1,
    fallSpeedVariation: 0.3,
    wind: [0, 0, 0] as Vector3,
    gust: [0, 0, 0] as Vector3,
    gustFrequency: 0.25,
    flutterAmplitude: 0.05,
    flutterFrequency: 0.5,
    flakeSize: 0.01,
    sizeVariation: 1,
    opacity: 0.8,
    colour: [0.95, 0.97, 1] as Vector3,
    brightness: 1,
    defocusBlur: 0,
    focusDistance: 5,
    shutter: 1 / 48,
    maxStreakLength: 48,
    maxSpriteRadius: 24,
    surfaceFade: 0.1,
    near: 0.1,
    upAxis: [0, 1, 0] as Vector3,
    skyOcclusion: SnowSkyOcclusion.None,
    skyOcclusionDistance: 1e30,
});

// ---- property ranges ----

// One day: the shader evaluates positions in float32, whose spacing at 86400 s of travel is already coarse.
const kMaximumTime = 86400;
const kMaximumSeed = 0xffffffff;
/** Upper bound of the flake count, so the per-flake buffers stay small (4 MiB of sky visibility). */
export const kMaximumFlakeCount = 1 << 20;
// 1000 flakes per m^3 is far denser than a blizzard; the count bound applies on top.
const kMaximumDensity = 1000;
const kMinimumVolumeSize = 0.5;
const kMaximumVolumeSize = 1000;
// 50 m/s covers hail-like speeds; snow itself stays below 2 m/s.
const kMaximumSpeed = 50;
const kMaximumWind = 100;
const kMaximumFrequency = 10;
// A gust frequency of 0 would freeze the gust term (its integral is 0); the smallest accepted value is a 1000 s cycle.
const kMinimumGustFrequency = 1e-3;
const kMaximumFlutterAmplitude = 10;
const kMinimumFlakeSize = 1e-4;
const kMaximumFlakeSize = 1;
// Four octaves either way spans a factor of 256 between the smallest and the largest flake.
const kMaximumSizeVariation = 4;
// Colour x brightness is accumulated in 16.16 fixed point; 64 leaves room for about 1000 full flakes per pixel.
const kMaximumBrightness = 64;
const kMaximumBlurPixels = 64;
const kMinimumFocusDistance = 1e-2;
const kMaximumDistance = 1e30;
const kMaximumShutter = 1;
const kMaximumStreakLength = 128;
const kMinimumSpriteRadiusBound = 1;
const kMaximumSpriteRadiusBound = 32;
const kMaximumSurfaceFade = 100;
const kMinimumNear = 1e-3;
const kMaximumNear = 10;
const kMinimumSkyDistance = 1e-3;
// An up axis shorter than this has no usable direction.
const kMinimumUpAxisLength = 1e-6;

// ---- shared model constants (mirrored in FallingSnow.cs.slang) ----

/** Smallest sprite radius in pixels: a flake narrower than this is drawn at this radius with its coverage scaled down. */
export const kMinimumSpriteRadius = 0.75;
/**
 * Width of the fade at the cube faces as a share of the half edge, so flakes wrapping around the cube never pop:
 * the weight falls linearly to 0 over the outer quarter (1 / 4) of the half edge.
 */
export const kVolumeFadeSharpness = 4;
/** Fixed-point scale of the integer accumulators (16.16): integer atomics keep the sum independent of thread order. */
export const kFixedPointScale = 65536;
/** Layer depth where no flake is drawn (largest float32, DepthComposite's "no layer" depth). */
export const kNoFlakeDepth = 3.402823466e38;
// H09 streams of the per-flake random numbers; mirror kStream* in FallingSnow.cs.slang.
const kStreamStartX = 0;
const kStreamStartY = 1;
const kStreamStartZ = 2;
const kStreamFallSpeed = 3;
const kStreamSize = 4;
const kStreamFlutterPhase = 5;
const kStreamFlutterFrequency = 6;
const kStreamFlutterAmplitude = 7;
// Flutter spread around the mean: frequency 0.5x - 1.5x, amplitude 0.5x - 1x of the settings.
const kFlutterFrequencyMinimumFactor = 0.5;
const kFlutterAmplitudeMinimumFactor = 0.5;
/** Area of the sprite profile (1 - s^2)^2 over a unit disc, pi / 3, and over a unit-width strip, 16 / 15. */
export const kProfileDiscArea = Math.PI / 3;
export const kProfileStripWidth = 16 / 15;

/** Reads every FallingSnow property present in `reader`; the caller assigns the result only if all are valid. */
export function readFallingSnowSettings(reader: PropertyReader, current: FallingSnowSettings): FallingSnowSettings {
    const settings: FallingSnowSettings = {
        time: reader.number("time", current.time, 0, kMaximumTime),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        density: reader.number("density", current.density, 0, kMaximumDensity),
        volumeSize: reader.number("volumeSize", current.volumeSize, kMinimumVolumeSize, kMaximumVolumeSize),
        fallSpeed: reader.number("fallSpeed", current.fallSpeed, 0, kMaximumSpeed),
        fallSpeedVariation: reader.number("fallSpeedVariation", current.fallSpeedVariation, 0, 1),
        wind: reader.vector3("wind", current.wind, -kMaximumWind, kMaximumWind),
        gust: reader.vector3("gust", current.gust, -kMaximumWind, kMaximumWind),
        gustFrequency: reader.number("gustFrequency", current.gustFrequency, kMinimumGustFrequency, kMaximumFrequency),
        flutterAmplitude: reader.number("flutterAmplitude", current.flutterAmplitude, 0, kMaximumFlutterAmplitude),
        flutterFrequency: reader.number("flutterFrequency", current.flutterFrequency, 0, kMaximumFrequency),
        flakeSize: reader.number("flakeSize", current.flakeSize, kMinimumFlakeSize, kMaximumFlakeSize),
        sizeVariation: reader.number("sizeVariation", current.sizeVariation, 0, kMaximumSizeVariation),
        opacity: reader.number("opacity", current.opacity, 0, 1),
        colour: reader.vector3("colour", current.colour, 0, 1),
        brightness: reader.number("brightness", current.brightness, 0, kMaximumBrightness),
        defocusBlur: reader.number("defocusBlur", current.defocusBlur, 0, kMaximumBlurPixels),
        focusDistance: reader.number("focusDistance", current.focusDistance, kMinimumFocusDistance, kMaximumDistance),
        shutter: reader.number("shutter", current.shutter, 0, kMaximumShutter),
        maxStreakLength: reader.number("maxStreakLength", current.maxStreakLength, 0, kMaximumStreakLength),
        maxSpriteRadius: reader.number("maxSpriteRadius", current.maxSpriteRadius, kMinimumSpriteRadiusBound, kMaximumSpriteRadiusBound),
        surfaceFade: reader.number("surfaceFade", current.surfaceFade, 0, kMaximumSurfaceFade),
        near: reader.number("near", current.near, kMinimumNear, kMaximumNear),
        upAxis: reader.vector3("upAxis", current.upAxis, -1, 1),
        skyOcclusion: reader.enumeration("skyOcclusion", current.skyOcclusion, SnowSkyOcclusion),
        skyOcclusionDistance: reader.number("skyOcclusionDistance", current.skyOcclusionDistance, kMinimumSkyDistance, kMaximumDistance),
    };
    validateCombination(settings);
    return settings;
}

/** Checks that span several properties; they throw like a single invalid property. */
function validateCombination(settings: FallingSnowSettings): void {
    if (Math.hypot(...settings.upAxis) < kMinimumUpAxisLength) {
        throw new Error(`FallingSnow: property 'upAxis' must have a direction, got ${JSON.stringify(settings.upAxis)}`);
    }
    const requested = settings.density * settings.volumeSize ** 3;
    if (requested > kMaximumFlakeCount) {
        throw new Error(
            `FallingSnow: density x volumeSize^3 must be at most ${kMaximumFlakeCount} flakes, got ${requested} ` +
                `(density ${settings.density}, volumeSize ${settings.volumeSize})`,
        );
    }
}

/** The settings as pass properties (enums by name); reading them back is a no-op. */
export function fallingSnowProperties(settings: FallingSnowSettings): Record<string, PropertyValue> {
    return {
        time: settings.time,
        seed: settings.seed,
        density: settings.density,
        volumeSize: settings.volumeSize,
        fallSpeed: settings.fallSpeed,
        fallSpeedVariation: settings.fallSpeedVariation,
        wind: [...settings.wind],
        gust: [...settings.gust],
        gustFrequency: settings.gustFrequency,
        flutterAmplitude: settings.flutterAmplitude,
        flutterFrequency: settings.flutterFrequency,
        flakeSize: settings.flakeSize,
        sizeVariation: settings.sizeVariation,
        opacity: settings.opacity,
        colour: [...settings.colour],
        brightness: settings.brightness,
        defocusBlur: settings.defocusBlur,
        focusDistance: settings.focusDistance,
        shutter: settings.shutter,
        maxStreakLength: settings.maxStreakLength,
        maxSpriteRadius: settings.maxSpriteRadius,
        surfaceFade: settings.surfaceFade,
        near: settings.near,
        upAxis: [...settings.upAxis],
        skyOcclusion: SnowSkyOcclusion[settings.skyOcclusion]!,
        skyOcclusionDistance: settings.skyOcclusionDistance,
    };
}

/** Names of the sky occlusion modes, for UIs and error messages. */
export function snowSkyOcclusionNames(): string[] {
    return enumNames(SnowSkyOcclusion);
}

/** Number of flakes in the volume: floor(density * volumeSize^3), at most kMaximumFlakeCount. */
export function flakeCount(settings: FallingSnowSettings): number {
    return Math.min(Math.floor(settings.density * settings.volumeSize ** 3), kMaximumFlakeCount);
}

/** Unit up axis and the horizontal flutter basis (t1, t2) of `upAxis`; the pass binds the same vectors. */
export interface SnowBasis {
    readonly up: Vector3;
    readonly tangent: Vector3;
    readonly bitangent: Vector3;
}

/** The basis of the settings' up axis (SurfaceWetness's planar basis, shared with the rain passes). */
export function snowBasis(settings: FallingSnowSettings): SnowBasis {
    const basis = planarBasis(settings.upAxis);
    return { up: toVector3(basis.up), tangent: toVector3(basis.t1), bitangent: toVector3(basis.t2) };
}

/** The time-independent properties of one flake, all derived from (seed, index). */
export interface FlakeTraits {
    /** Start point inside the cube [0, volumeSize)^3, relative to the cube's corner. */
    readonly start: Vector3;
    /** Fall speed s_i (world units / s). */
    readonly fallSpeed: number;
    /** Diameter d_i (world units). */
    readonly diameter: number;
    /** Flutter radius A_i (world units), angular frequency w_i (rad / s) and phase p_i (rad). */
    readonly flutterAmplitude: number;
    readonly flutterAngularFrequency: number;
    readonly flutterPhase: number;
}

/** The traits of flake `index`. */
export function flakeTraits(settings: FallingSnowSettings, index: number): FlakeTraits {
    const uniform = (stream: number): number => seededUniform(settings.seed, index, stream);
    const frequencyFactor = kFlutterFrequencyMinimumFactor + uniform(kStreamFlutterFrequency);
    const amplitudeFactor = kFlutterAmplitudeMinimumFactor + (1 - kFlutterAmplitudeMinimumFactor) * uniform(kStreamFlutterAmplitude);
    return {
        start: [
            uniform(kStreamStartX) * settings.volumeSize,
            uniform(kStreamStartY) * settings.volumeSize,
            uniform(kStreamStartZ) * settings.volumeSize,
        ],
        fallSpeed: settings.fallSpeed * (1 + settings.fallSpeedVariation * (2 * uniform(kStreamFallSpeed) - 1)),
        diameter: settings.flakeSize * 2 ** (settings.sizeVariation * (2 * uniform(kStreamSize) - 1)),
        flutterAmplitude: settings.flutterAmplitude * amplitudeFactor,
        flutterAngularFrequency: 2 * Math.PI * settings.flutterFrequency * frequencyFactor,
        flutterPhase: 2 * Math.PI * uniform(kStreamFlutterPhase),
    };
}

/** D_i(t): the unwrapped displacement of a flake from its start point at `time` (see the file comment). */
export function flakeDisplacement(settings: FallingSnowSettings, basis: SnowBasis, traits: FlakeTraits, time: number): Vector3 {
    const gustAngularFrequency = 2 * Math.PI * settings.gustFrequency;
    const gustTravel = (1 - Math.cos(gustAngularFrequency * time)) / gustAngularFrequency;
    const flutterAngle = traits.flutterAngularFrequency * time + traits.flutterPhase;
    const flutterTangent = traits.flutterAmplitude * Math.cos(flutterAngle);
    const flutterBitangent = traits.flutterAmplitude * Math.sin(flutterAngle);
    return perAxis(
        (axis) =>
            (settings.wind[axis] - basis.up[axis] * traits.fallSpeed) * time +
            settings.gust[axis] * gustTravel +
            flutterTangent * basis.tangent[axis] +
            flutterBitangent * basis.bitangent[axis],
    );
}

/** World position of a flake and of its streak tail (the position `shutter` seconds earlier, unwrapped). */
export interface FlakeState {
    readonly head: Vector3;
    readonly tail: Vector3;
    readonly traits: FlakeTraits;
}

/**
 * Flake `index` at `settings.time` around a camera at `cameraPosition`: its displaced start point wrapped into the
 * camera-centred cube, and the tail at time - shutter, offset by the same wrap so head and tail stay together.
 */
export function flakeState(settings: FallingSnowSettings, basis: SnowBasis, cameraPosition: Vector3, index: number): FlakeState {
    const traits = flakeTraits(settings, index);
    const now = flakeDisplacement(settings, basis, traits, settings.time);
    const earlier = flakeDisplacement(settings, basis, traits, settings.time - settings.shutter);
    const edge = settings.volumeSize;
    const head = perAxis((axis) => {
        const corner = cameraPosition[axis] - 0.5 * edge;
        const offset = traits.start[axis] + now[axis] - corner;
        return corner + (offset - edge * Math.floor(offset / edge));
    });
    const tail = perAxis((axis) => head[axis] - (now[axis] - earlier[axis]));
    return { head, tail, traits };
}

/** Camera data the sprite projection needs; the pass binds the same values. */
export interface SnowView {
    readonly cameraPosition: Vector3;
    /** Unit view direction; view depth = dot(x - cameraPosition, cameraForward). */
    readonly cameraForward: Vector3;
    /** Rows of the world-to-clip matrix. */
    readonly viewProjectionRows: readonly (readonly number[])[];
    readonly width: number;
    readonly height: number;
    /** Focal length in pixels: 0.5 * height / tan(0.5 * fovY). */
    readonly focalPixels: number;
}

/** A flake's sprite on screen (pixel coordinates, y down; pixel (x, y) has its centre at (x + 0.5, y + 0.5)). */
export interface FlakeSprite {
    readonly head: [number, number];
    /** Tail after the maxStreakLength cut. */
    readonly tail: [number, number];
    readonly headDepth: number;
    readonly tailDepth: number;
    /** Projected flake radius r (pixels), before the minimum and defocus. */
    readonly projectedRadius: number;
    /** Sprite radius R (pixels). */
    readonly radius: number;
    /** Weight at the centre line of the sprite (before the surface fade). */
    readonly peakWeight: number;
}

/**
 * The sprite of flake `index` as FallingSnow.cs.slang draws it, or null when the flake is culled (nearer than `near`,
 * on a cube face, or far off screen). Sky occlusion is not applied here.
 */
export function flakeSprite(settings: FallingSnowSettings, basis: SnowBasis, view: SnowView, index: number): FlakeSprite | null {
    const state = flakeState(settings, basis, view.cameraPosition, index);
    const headDepth = viewDepth(view, state.head);
    let tailDepth = viewDepth(view, state.tail);
    if (headDepth < settings.near || tailDepth < settings.near) return null;
    const fade = volumeFade(settings, view.cameraPosition, state.head);
    if (fade <= 0) return null;

    const head = toPixel(view, state.head);
    let tail = toPixel(view, state.tail);
    let length = Math.hypot(tail[0] - head[0], tail[1] - head[1]);
    if (length > settings.maxStreakLength) {
        const keep = settings.maxStreakLength / length;
        tail = [head[0] + (tail[0] - head[0]) * keep, head[1] + (tail[1] - head[1]) * keep];
        tailDepth = headDepth + (tailDepth - headDepth) * keep;
        length = settings.maxStreakLength;
    }
    const projectedRadius = (0.5 * state.traits.diameter * view.focalPixels) / headDepth;
    const confusion = settings.defocusBlur * Math.abs(1 - settings.focusDistance / headDepth);
    const radius = Math.min(Math.max(Math.hypot(projectedRadius, confusion), kMinimumSpriteRadius), settings.maxSpriteRadius);
    const margin = radius + 1;
    const offScreen =
        Math.max(head[0], tail[0]) < -margin ||
        Math.max(head[1], tail[1]) < -margin ||
        Math.min(head[0], tail[0]) > view.width + margin ||
        Math.min(head[1], tail[1]) > view.height + margin;
    if (offScreen) return null;
    return {
        head,
        tail,
        headDepth,
        tailDepth,
        projectedRadius,
        radius,
        peakWeight: peakWeight(settings, fade, projectedRadius, radius, length),
    };
}

/** Linear fade towards the cube faces: 1 inside, 0 on a face (see kVolumeFadeSharpness). */
export function volumeFade(settings: FallingSnowSettings, cameraPosition: Vector3, position: Vector3): number {
    const relative = perAxis((axis) => Math.abs(position[axis] - cameraPosition[axis]) / (0.5 * settings.volumeSize));
    return clamp01((1 - Math.max(...relative)) * kVolumeFadeSharpness);
}

/**
 * Peak weight of a sprite: opacity x volume fade x min(1, r^2 / R^2) x (profile disc area) / (disc + streak area). A
 * blurred or streaked flake spreads the same coverage over a larger footprint instead of growing brighter.
 */
export function peakWeight(settings: FallingSnowSettings, fade: number, projectedRadius: number, radius: number, length: number): number {
    const sizeRatio = Math.min(1, (projectedRadius * projectedRadius) / (radius * radius));
    const discArea = kProfileDiscArea * radius * radius;
    const streakArea = kProfileStripWidth * radius * length;
    return settings.opacity * fade * sizeRatio * (discArea / (discArea + streakArea));
}

/** Profile k(s) = (1 - s^2)^2 of the sprite at normalised distance s from its centre line; 0 for s >= 1. */
export function spriteProfile(normalisedDistance: number): number {
    if (normalisedDistance >= 1) return 0;
    const falloff = 1 - normalisedDistance * normalisedDistance;
    return falloff * falloff;
}

/** View depth of a world position. */
export function viewDepth(view: SnowView, position: Vector3): number {
    return (
        (position[0] - view.cameraPosition[0]) * view.cameraForward[0] +
        (position[1] - view.cameraPosition[1]) * view.cameraForward[1] +
        (position[2] - view.cameraPosition[2]) * view.cameraForward[2]
    );
}

/** Pixel coordinates of a world position (y down). */
export function toPixel(view: SnowView, position: Vector3): [number, number] {
    const clip = view.viewProjectionRows.map((row) => row[0]! * position[0] + row[1]! * position[1] + row[2]! * position[2] + row[3]!);
    const ndcX = clip[0]! / clip[3]!;
    const ndcY = clip[1]! / clip[3]!;
    return [(ndcX * 0.5 + 0.5) * view.width, (-ndcY * 0.5 + 0.5) * view.height];
}

/** The vector whose component on each axis is `component(axis)`. */
function perAxis(component: (axis: 0 | 1 | 2) => number): Vector3 {
    return [component(0), component(1), component(2)];
}

function clamp01(value: number): number {
    return Math.min(Math.max(value, 0), 1);
}

function toVector3(values: readonly number[]): Vector3 {
    return [values[0]!, values[1]!, values[2]!];
}
