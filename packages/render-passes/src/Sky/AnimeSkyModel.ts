/**
 * AnimeSky model: the settings of the AnimeSky pass, their validation, the camera rays it shades, and a CPU reference of
 * AnimeSky.cs.slang (same formulas in float64), used by the tests to check exact values.
 *
 * The clouds live on a sky plane above the viewer, as in Clouds2D: a view direction d with d.y > 0 (+y up) meets it at
 *     plane(d) = d.xz * scale / (d.y + curvature),   uv = plane(d) - wind * time,
 * so `wind` is the sky-plane velocity of the clouds. The density field on the plane is
 *     F(uv) = (mass(uv) + billowStrength * puffs(uv * billowScale)) / (1 + billowStrength)   in [0, 1),
 * where mass is value-noise fBm (the large cloud masses) and puffs is the largest of overlapping cone-shaped bumps
 * around jittered cell points (the round billows that scallop a cumulus silhouette). Cloud covers F > 1 - coverage.
 *
 * Silhouette: alpha = saturate((F - T) / (2 h) + 1/2) with T = 1 - coverage and the half-width
 *     h = (1 - edgeSharpness) * kSoftEdgeHalfWidth + |dF/dpixel| / 2,
 * where dF/dpixel is the density change per screen pixel (the uv-gradient of F through the pixel footprint of the plane).
 * At edgeSharpness 1 the edge spans one pixel: a hard painted silhouette, anti-aliased rather than stepped.
 *
 * Tones (all sun-synchronised through s, the sun direction projected into the sky plane and normalised):
 *  - lit / shadow side: shade = F(uv - s * toneOffset) - F(uv + s * toneOffset) is positive where density falls
 *    towards the sun (the sun-facing flank of each cloud and billow); litFraction = saturate((shade + litBias) /
 *    (2 toneSoftness) + 1/2) blends shadowColour into litColour;
 *  - rim: within rimWidth (uv) of the silhouette, on edges whose outward normal -grad F faces s, rimColour replaces the
 *    base tone; the band tapers as the edge turns away from the sun (kRimFacingRamp);
 *  - silver lining: silverLining * max(d . sun, 0)^kSilverExponent near the edge (kSilverWidthInRims rim widths), in
 *    rimColour, so cloud edges in front of the sun glow.
 * Background: lerp(color, painted gradient, gradientAmount) with painted = lerp(horizonColour, zenithColour,
 * saturate(d.y)^gradientExponent), plus sunGlow * sunGlowColour * max(d . sun, 0)^sunGlowExponent. The cloud is
 * composited over it: background * (1 - alpha) + cloud * alpha.
 */

import { LightType, type PropertyValue, type Scene } from "@web-falcor/falcor";
import type { PropertyReader, Vector2, Vector3 } from "../Utils/PropertyReader.js";

/** Where the sun direction comes from. */
export enum SunSource {
    /** The scene's first active directional light (towards the light), else `sunDirection`. */
    KeyLight = 0,
    /** Always `sunDirection`. */
    Explicit = 1,
}

/** Settings of the AnimeSky pass (the pass properties). Colours are linear RGB. */
export interface AnimeSkySettings {
    /** Share of the sky the clouds cover; 0 turns the clouds off. */
    readonly coverage: number;
    /** Sky-plane frequency of the cloud masses (larger = smaller clouds). */
    readonly scale: number;
    /** Bends the sky plane down towards the horizon, so the horizon stays at a finite distance. */
    readonly curvature: number;
    /** Value-noise octaves of the cloud masses. */
    readonly octaves: number;
    /** Billows per unit of the mass noise: the size of the scallops on the silhouette. */
    readonly billowScale: number;
    /** Weight of the billows against the masses (0 = smooth noise silhouettes). */
    readonly billowStrength: number;
    /** 0 = soft edges, 1 = hard silhouettes one pixel wide. */
    readonly edgeSharpness: number;
    /** Clouds fade in over this elevation (sine) above the horizon. */
    readonly horizonFade: number;
    /** Sky-plane velocity of the clouds, uv per unit of time. */
    readonly wind: Vector2;
    /** Animation time (the clouds drift by wind * time). */
    readonly time: number;
    /** Noise seed. */
    readonly seed: number;
    readonly sunSource: SunSource;
    /** Towards the sun (normalised internally); used when sunSource is Explicit or the scene has no directional light. */
    readonly sunDirection: Vector3;
    readonly litColour: Vector3;
    readonly shadowColour: Vector3;
    /** Sky-plane distance over which the lit/shadow tone compares density towards and away from the sun. */
    readonly toneOffset: number;
    /** Shifts the tone boundary: positive values grow the lit side. */
    readonly litBias: number;
    /** Half-width of the lit/shadow tone boundary in density units (small = flat painted tones). */
    readonly toneSoftness: number;
    readonly rimColour: Vector3;
    /** Width of the lit rim on sun-facing silhouette edges, in sky-plane units; 0 turns rims and silver lining off. */
    readonly rimWidth: number;
    /** Strength of the silver lining on cloud edges in front of the sun. */
    readonly silverLining: number;
    /** 0 keeps the incoming sky colour, 1 replaces it with the painted zenith-horizon gradient. */
    readonly gradientAmount: number;
    readonly zenithColour: Vector3;
    readonly horizonColour: Vector3;
    /** Shape of the gradient over the elevation sine: below 1 the zenith colour reaches lower. */
    readonly gradientExponent: number;
    /** Strength of the glow around the sun direction (added to the background). */
    readonly sunGlow: number;
    readonly sunGlowColour: Vector3;
    /** Falloff of the glow, the exponent of the cosine to the sun (larger = tighter glow). */
    readonly sunGlowExponent: number;
}

/**
 * Defaults: a late-afternoon anime sky. Tone colours are the warm white, lavender shadow and gold rim of the Your Name /
 * Weathering with You backgrounds, picked by eye and converted to linear RGB. Sizes are sky-plane units (after
 * `scale`): looking straight up, a 45-degree vertical field of view spans about 0.22 units at the default scale, so a
 * billow cell (1 / billowScale = 0.125 units) covers about half the view's height and the rim (0.005 units) is about
 * 25 pixels wide at 1080p.
 */
export const kDefaultAnimeSky: AnimeSkySettings = Object.freeze({
    coverage: 0.5,
    scale: 0.3,
    curvature: 0.06,
    octaves: 3,
    billowScale: 8,
    billowStrength: 0.15,
    edgeSharpness: 0.95,
    horizonFade: 0.15,
    wind: [0.02, 0.005] as Vector2,
    time: 0,
    seed: 0,
    sunSource: SunSource.KeyLight,
    sunDirection: [0.5, 0.35, -0.6] as Vector3,
    litColour: [1.0, 0.96, 0.9] as Vector3,
    shadowColour: [0.42, 0.45, 0.68] as Vector3,
    toneOffset: 0.04,
    litBias: 0.02,
    toneSoftness: 0.006,
    rimColour: [1.0, 0.82, 0.5] as Vector3,
    rimWidth: 0.005,
    silverLining: 0.6,
    gradientAmount: 1,
    zenithColour: [0.05, 0.2, 0.7] as Vector3,
    horizonColour: [0.55, 0.72, 0.92] as Vector3,
    gradientExponent: 0.6,
    sunGlow: 0.4,
    sunGlowColour: [1.0, 0.8, 0.5] as Vector3,
    sunGlowExponent: 32,
});

// ---- property ranges ----

// Scales and sizes span four decades around the defaults; beyond them the noise aliases or turns into a flat fill.
const kMinimumScale = 0.01;
const kMaximumScale = 100;
// The plane formula divides by d.y + curvature; 1e-3 is practically flat, 1 squeezes all clouds to the zenith.
const kMinimumCurvature = 1e-3;
const kMaximumCurvature = 1;
// Mirrors kMaxOctaves in AnimeSky.cs.slang; octaves beyond 8 are finer than a pixel for any sensible scale.
const kMaximumOctaves = 8;
const kMaximumBillowStrength = 4;
const kMinimumHorizonFade = 1e-3;
// Sky-plane units per unit of time; 100 crosses the whole visible plane many times per time unit.
const kMaximumWindSpeed = 100;
// float32 uv loses sub-pixel precision once wind * time grows past about 1e4; this bound keeps time finite and sane.
const kMaximumTime = 1e6;
const kMaximumSeed = 0xffffffff;
// Directions are normalised; the bound only rejects absurd values.
const kMaximumDirectionComponent = 1e6;
const kMinimumDirectionLength = 1e-6;
// Colours are linear HDR; 65504 is the largest half-float value.
const kMaximumColour = 65504;
const kMinimumToneOffset = 1e-3;
const kMaximumToneOffset = 1;
const kMinimumToneSoftness = 1e-4;
const kMaximumRimWidth = 1;
const kMaximumSilverLining = 64;
const kMinimumGradientExponent = 0.05;
const kMaximumGradientExponent = 16;
const kMaximumSunGlow = 65504;
const kMaximumSunGlowExponent = 1e5;

/** Validates the AnimeSky part of a property update; throws on the first invalid value and returns new settings. */
export function readAnimeSkySettings(reader: PropertyReader, passName: string, current: AnimeSkySettings): AnimeSkySettings {
    const colour = (name: string, value: Vector3): Vector3 => reader.vector3(name, value, 0, kMaximumColour);
    const settings: AnimeSkySettings = {
        coverage: reader.number("coverage", current.coverage, 0, 1),
        scale: reader.number("scale", current.scale, kMinimumScale, kMaximumScale),
        curvature: reader.number("curvature", current.curvature, kMinimumCurvature, kMaximumCurvature),
        octaves: reader.integer("octaves", current.octaves, 1, kMaximumOctaves),
        billowScale: reader.number("billowScale", current.billowScale, kMinimumScale, kMaximumScale),
        billowStrength: reader.number("billowStrength", current.billowStrength, 0, kMaximumBillowStrength),
        edgeSharpness: reader.number("edgeSharpness", current.edgeSharpness, 0, 1),
        horizonFade: reader.number("horizonFade", current.horizonFade, kMinimumHorizonFade, 1),
        wind: reader.vector2("wind", current.wind, -kMaximumWindSpeed, kMaximumWindSpeed),
        time: reader.number("time", current.time, -kMaximumTime, kMaximumTime),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        sunSource: reader.enumeration("sunSource", current.sunSource, SunSource),
        sunDirection: reader.vector3("sunDirection", current.sunDirection, -kMaximumDirectionComponent, kMaximumDirectionComponent),
        litColour: colour("litColour", current.litColour),
        shadowColour: colour("shadowColour", current.shadowColour),
        toneOffset: reader.number("toneOffset", current.toneOffset, kMinimumToneOffset, kMaximumToneOffset),
        litBias: reader.number("litBias", current.litBias, -1, 1),
        toneSoftness: reader.number("toneSoftness", current.toneSoftness, kMinimumToneSoftness, 1),
        rimColour: colour("rimColour", current.rimColour),
        rimWidth: reader.number("rimWidth", current.rimWidth, 0, kMaximumRimWidth),
        silverLining: reader.number("silverLining", current.silverLining, 0, kMaximumSilverLining),
        gradientAmount: reader.number("gradientAmount", current.gradientAmount, 0, 1),
        zenithColour: colour("zenithColour", current.zenithColour),
        horizonColour: colour("horizonColour", current.horizonColour),
        gradientExponent: reader.number("gradientExponent", current.gradientExponent, kMinimumGradientExponent, kMaximumGradientExponent),
        sunGlow: reader.number("sunGlow", current.sunGlow, 0, kMaximumSunGlow),
        sunGlowColour: colour("sunGlowColour", current.sunGlowColour),
        sunGlowExponent: reader.number("sunGlowExponent", current.sunGlowExponent, 1, kMaximumSunGlowExponent),
    };
    if (length3(settings.sunDirection) < kMinimumDirectionLength) {
        throw new Error(`${passName}: property 'sunDirection' must be a non-zero vector, got ${JSON.stringify(settings.sunDirection)}`);
    }
    return settings;
}

/** The settings as pass properties (enums by name); feeding them back to readAnimeSkySettings is a no-op. */
export function animeSkyProperties(settings: AnimeSkySettings): Record<string, PropertyValue> {
    return {
        coverage: settings.coverage,
        scale: settings.scale,
        curvature: settings.curvature,
        octaves: settings.octaves,
        billowScale: settings.billowScale,
        billowStrength: settings.billowStrength,
        edgeSharpness: settings.edgeSharpness,
        horizonFade: settings.horizonFade,
        wind: [...settings.wind],
        time: settings.time,
        seed: settings.seed,
        sunSource: SunSource[settings.sunSource]!,
        sunDirection: [...settings.sunDirection],
        litColour: [...settings.litColour],
        shadowColour: [...settings.shadowColour],
        toneOffset: settings.toneOffset,
        litBias: settings.litBias,
        toneSoftness: settings.toneSoftness,
        rimColour: [...settings.rimColour],
        rimWidth: settings.rimWidth,
        silverLining: settings.silverLining,
        gradientAmount: settings.gradientAmount,
        zenithColour: [...settings.zenithColour],
        horizonColour: [...settings.horizonColour],
        gradientExponent: settings.gradientExponent,
        sunGlow: settings.sunGlow,
        sunGlowColour: [...settings.sunGlowColour],
        sunGlowExponent: settings.sunGlowExponent,
    };
}

/** True when the settings leave every pixel unchanged (no clouds, no gradient, no glow). */
export function isAnimeSkyIdentity(settings: AnimeSkySettings): boolean {
    return settings.coverage === 0 && settings.gradientAmount === 0 && settings.sunGlow === 0;
}

/** Unit vector towards the sun for the settings and scene (the key light when sunSource is KeyLight and there is one). */
export function resolveSunDirection(settings: AnimeSkySettings, scene: Scene | null): Vector3 {
    if (settings.sunSource === SunSource.KeyLight) {
        const light = scene?.activeLights.find((candidate) => candidate.type === LightType.Directional && candidate.dirW);
        if (light?.dirW) return normalize3([-light.dirW.x, -light.dirW.y, -light.dirW.z]);
    }
    return normalize3(settings.sunDirection);
}

// ---- camera rays (mirror skyPixelDirection in AnimeSky.cs.slang) ----

// Without a scene the pass looks down -z with Falcor's default 45-degree vertical field of view.
const kDefaultFovY = Math.PI / 4;

/** Camera basis for primary rays: d = normalize(forward + ndc.x * right - ndc.y * up). */
export interface SkyCamera {
    /** Camera right, scaled by tan(fovY / 2) * aspect. */
    readonly right: Vector3;
    /** Camera up, scaled by tan(fovY / 2). */
    readonly up: Vector3;
    /** Unit view direction. */
    readonly forward: Vector3;
}

/** The scene camera's ray basis, or a default camera looking down -z when there is no scene. */
export function skyCamera(scene: Scene | null, width: number, height: number): SkyCamera {
    let forward: Vector3 = [0, 0, -1];
    let upHint: Vector3 = [0, 1, 0];
    let tanHalfFovY = Math.tan(0.5 * kDefaultFovY);
    let aspect = width / height;
    if (scene) {
        const camera = scene.camera;
        const position = camera.getPosition();
        const target = camera.getTarget();
        const up = camera.getUpVector();
        forward = normalize3([target.x - position.x, target.y - position.y, target.z - position.z]);
        upHint = [up.x, up.y, up.z];
        tanHalfFovY = Math.tan(0.5 * camera.getFovY());
        aspect = camera.getAspectRatio();
    }
    const right = normalize3(cross3(forward, upHint));
    const up = cross3(right, forward);
    return {
        right: scale3(right, tanHalfFovY * aspect),
        up: scale3(up, tanHalfFovY),
        forward,
    };
}

/** Unit view direction through the point (x, y) of a width x height frame; pixel (i, j) has its centre at (i, j). */
export function skyPixelDirection(camera: SkyCamera, x: number, y: number, width: number, height: number): Vector3 {
    const ndcX = ((x + 0.5) / width) * 2 - 1;
    const ndcY = ((y + 0.5) / height) * 2 - 1;
    return normalize3([0, 1, 2].map((axis) => camera.forward[axis]! + ndcX * camera.right[axis]! - ndcY * camera.up[axis]!) as Vector3);
}

// ---- CPU reference of AnimeSky.cs.slang ----

// The constants below mirror AnimeSky.cs.slang; each has its reason there.
const kSeedStride = 131;
const kMassSalt = 0;
const kPuffSalt = 64;
const kLacunarity = 2.02;
const kOctaveCos = 0.8;
const kOctaveSin = 0.6;
const kPuffMinimumRadius = 0.6;
const kSoftEdgeHalfWidth = 0.1;
const kGradientStep = 2e-3;
const kMinimumGradient = 1e-6;
const kMinimumSunPlaneLength = 1e-4;
const kRimFacingRamp = 0.3;
const kSilverExponent = 8;
const kSilverWidthInRims = 3;

/** Per-frame values the reference shares between pixels (the pass's constant buffer). */
export interface AnimeSkyFrame {
    readonly settings: AnimeSkySettings;
    /** Unit vector towards the sun. */
    readonly sun: Vector3;
}

/** One shaded background pixel and the parts it is made of. */
export interface AnimeSkySample {
    /** Output colour (rgb). */
    readonly color: Vector3;
    /** Cloud opacity after the horizon fade. */
    readonly cloudAlpha: number;
    /** Cloud density field F at the pixel (0 below the horizon). */
    readonly density: number;
    /** Blend from shadowColour (0) to litColour (1). */
    readonly litFraction: number;
    /** Blend of the base tone into rimColour. */
    readonly rimMask: number;
    /** Silver-lining weight (added in rimColour). */
    readonly silver: number;
}

/** The noise salt of a seed (the shader's gSalt). */
export function animeSkySalt(seed: number): number {
    return Math.imul(seed, kSeedStride) >>> 0;
}

/** The soft part of the silhouette half-width, in density units (the shader's gSoftHalfWidth). */
export function animeSkySoftHalfWidth(edgeSharpness: number): number {
    return (1 - edgeSharpness) * kSoftEdgeHalfWidth;
}

/** The sun direction projected into the sky plane (xz) and normalised; [0, 0] when the sun is at the zenith. */
export function skyPlaneSunDirection(sun: Vector3): Vector2 {
    const length = Math.hypot(sun[0], sun[2]);
    return length > kMinimumSunPlaneLength ? [sun[0] / length, sun[2] / length] : [0, 0];
}

/** The sky-plane point of a view direction before wind: d.xz * scale / (max(d.y, 0) + curvature). */
export function skyPlanePoint(settings: AnimeSkySettings, direction: Vector3): Vector2 {
    const k = settings.scale / (Math.max(direction[1], 0) + settings.curvature);
    return [direction[0] * k, direction[2] * k];
}

/** Density field F at sky-plane uv (wind already applied), in [0, 1). */
export function animeSkyDensity(settings: AnimeSkySettings, u: number, v: number): number {
    const salt = animeSkySalt(settings.seed);
    const mass = fbm(u, v, settings.octaves, (salt + kMassSalt) >>> 0);
    const billows = puffs(u * settings.billowScale, v * settings.billowScale, (salt + kPuffSalt) >>> 0);
    return (mass + settings.billowStrength * billows) / (1 + settings.billowStrength);
}

/**
 * CPU reference of one background pixel: `direction` is its view direction and `rightDirection` / `downDirection` those
 * of the next pixel to the right and below (the pixel footprint on the sky plane); `source` is the input colour.
 */
export function evaluateAnimeSky(
    frame: AnimeSkyFrame,
    direction: Vector3,
    rightDirection: Vector3,
    downDirection: Vector3,
    source: Vector3,
): AnimeSkySample {
    const settings = frame.settings;
    const sun = frame.sun;
    const sunCosine = Math.max(dot3(direction, sun), 0);
    let background: Vector3 = [source[0], source[1], source[2]];
    if (settings.gradientAmount > 0) {
        const t = Math.pow(saturate(direction[1]), settings.gradientExponent);
        const painted = lerp3(settings.horizonColour, settings.zenithColour, t);
        background = lerp3(background, painted, settings.gradientAmount);
    }
    if (settings.sunGlow > 0) {
        const glow = settings.sunGlow * Math.pow(sunCosine, settings.sunGlowExponent);
        background = [0, 1, 2].map((axis) => background[axis]! + glow * settings.sunGlowColour[axis]!) as Vector3;
    }
    const clear: AnimeSkySample = { color: background, cloudAlpha: 0, density: 0, litFraction: 0, rimMask: 0, silver: 0 };
    if (settings.coverage <= 0 || direction[1] <= 0) return clear;

    const plane = skyPlanePoint(settings, direction);
    const footprintX = sub2(skyPlanePoint(settings, rightDirection), plane);
    const footprintY = sub2(skyPlanePoint(settings, downDirection), plane);
    const u = plane[0] - settings.wind[0] * settings.time;
    const v = plane[1] - settings.wind[1] * settings.time;

    const density = animeSkyDensity(settings, u, v);
    const gradient: Vector2 = [
        (animeSkyDensity(settings, u + kGradientStep, v) - density) / kGradientStep,
        (animeSkyDensity(settings, u, v + kGradientStep) - density) / kGradientStep,
    ];
    const perPixel = Math.max(Math.hypot(dot2(gradient, footprintX), dot2(gradient, footprintY)), kMinimumGradient);
    const threshold = 1 - settings.coverage;
    const halfWidth = animeSkySoftHalfWidth(settings.edgeSharpness) + 0.5 * perPixel;
    const cloudAlpha = saturate((density - threshold) / (2 * halfWidth) + 0.5) * smoothstep(0, settings.horizonFade, direction[1]);
    if (cloudAlpha <= 0) return { ...clear, density };

    const sunPlane = skyPlaneSunDirection(sun);
    const offset = settings.toneOffset;
    const shade =
        animeSkyDensity(settings, u - sunPlane[0] * offset, v - sunPlane[1] * offset) -
        animeSkyDensity(settings, u + sunPlane[0] * offset, v + sunPlane[1] * offset);
    const litFraction = saturate((shade + settings.litBias) / (2 * settings.toneSoftness) + 0.5);

    let rimMask = 0;
    let silver = 0;
    if (settings.rimWidth > 0) {
        const gradientLength = Math.max(Math.hypot(gradient[0], gradient[1]), kMinimumGradient);
        const facing = -dot2(gradient, sunPlane) / gradientLength;
        const rimDensity = settings.rimWidth * gradientLength;
        const rimBand = saturate((rimDensity - (density - threshold)) / perPixel + 0.5);
        rimMask = rimBand * saturate(facing / kRimFacingRamp);
        const silverBand = saturate(1 - (density - threshold) / (kSilverWidthInRims * rimDensity));
        silver = settings.silverLining * Math.pow(sunCosine, kSilverExponent) * silverBand;
    }
    const base = lerp3(settings.shadowColour, settings.litColour, litFraction);
    const toned = lerp3(base, settings.rimColour, rimMask);
    const cloud = [0, 1, 2].map((axis) => toned[axis]! + silver * settings.rimColour[axis]!);
    const color = [0, 1, 2].map((axis) => background[axis]! * (1 - cloudAlpha) + cloud[axis]! * cloudAlpha) as Vector3;
    return { color, cloudAlpha, density, litFraction, rimMask, silver };
}

// ---- noise (integer part bit-identical to the shader) ----

/** pcg3d (Jarzynski and Olano 2020, "Hash Functions for GPU Rendering"), 32-bit unsigned arithmetic. */
function pcg3d(x: number, y: number, z: number): Vector3 {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    y = (Math.imul(y, 1664525) + 1013904223) >>> 0;
    z = (Math.imul(z, 1664525) + 1013904223) >>> 0;
    x = (x + Math.imul(y, z)) >>> 0;
    y = (y + Math.imul(z, x)) >>> 0;
    z = (z + Math.imul(x, y)) >>> 0;
    x = (x ^ (x >>> 16)) >>> 0;
    y = (y ^ (y >>> 16)) >>> 0;
    z = (z ^ (z >>> 16)) >>> 0;
    x = (x + Math.imul(y, z)) >>> 0;
    y = (y + Math.imul(z, x)) >>> 0;
    z = (z + Math.imul(x, y)) >>> 0;
    return [x, y, z];
}

/** The top 24 bits of a hash as a float in [0, 1) (exact in float32). */
function unitFloat(hash: number): number {
    return (hash >>> 8) / 16777216;
}

/** Hash of the integer lattice point (x, y) under `salt`. */
function latticeHash(x: number, y: number, salt: number): Vector3 {
    return pcg3d(x >>> 0, y >>> 0, salt);
}

/** 2D value noise in [0, 1) with smoothstep interpolation between lattice values. */
function valueNoise(x: number, y: number, salt: number): number {
    const cellX = Math.floor(x);
    const cellY = Math.floor(y);
    const fx = x - cellX;
    const fy = y - cellY;
    const wx = fx * fx * (3 - 2 * fx);
    const wy = fy * fy * (3 - 2 * fy);
    const corner = (dx: number, dy: number): number => unitFloat(latticeHash(cellX + dx, cellY + dy, salt)[0]);
    return lerp(lerp(corner(0, 0), corner(1, 0), wx), lerp(corner(0, 1), corner(1, 1), wx), wy);
}

/** Fractal sum of value noise, each octave rotated and scaled by kLacunarity, normalised to [0, 1). */
function fbm(x: number, y: number, octaves: number, salt: number): number {
    let sum = 0;
    let amplitude = 0.5;
    let total = 0;
    for (let octave = 0; octave < octaves; octave++) {
        sum += amplitude * valueNoise(x, y, (salt + octave) >>> 0);
        total += amplitude;
        const rotatedX = kLacunarity * (kOctaveCos * x - kOctaveSin * y);
        const rotatedY = kLacunarity * (kOctaveSin * x + kOctaveCos * y);
        x = rotatedX;
        y = rotatedY;
        amplitude *= 0.5;
    }
    return sum / total;
}

/** Largest cone bump 1 - distance / radius over the jittered points of the 3 x 3 neighbouring cells, in [0, 1]. */
function puffs(x: number, y: number, salt: number): number {
    const cellX = Math.floor(x);
    const cellY = Math.floor(y);
    let best = 0;
    for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
            const hash = latticeHash(cellX + dx, cellY + dy, salt);
            const pointX = cellX + dx + unitFloat(hash[0]);
            const pointY = cellY + dy + unitFloat(hash[1]);
            const radius = kPuffMinimumRadius + (1 - kPuffMinimumRadius) * unitFloat(hash[2]);
            best = Math.max(best, 1 - Math.hypot(x - pointX, y - pointY) / radius);
        }
    }
    return best;
}

// ---- small vector helpers ----

function lerp(a: number, b: number, t: number): number {
    return a + (b - a) * t;
}

function lerp3(a: Vector3, b: Vector3, t: number): Vector3 {
    return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function saturate(x: number): number {
    return Math.min(Math.max(x, 0), 1);
}

function smoothstep(edge0: number, edge1: number, x: number): number {
    const t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * (3 - 2 * t);
}

function dot2(a: Vector2, b: Vector2): number {
    return a[0] * b[0] + a[1] * b[1];
}

function sub2(a: Vector2, b: Vector2): Vector2 {
    return [a[0] - b[0], a[1] - b[1]];
}

function dot3(a: Vector3, b: Vector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function length3(v: Vector3): number {
    return Math.hypot(v[0], v[1], v[2]);
}

function scale3(v: Vector3, factor: number): Vector3 {
    return [v[0] * factor, v[1] * factor, v[2] * factor];
}

function cross3(a: Vector3, b: Vector3): Vector3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize3(v: Vector3): Vector3 {
    const length = length3(v) || 1;
    return [v[0] / length, v[1] / length, v[2] / length];
}
