/**
 * LitDustMotes model: the lighting settings of the LitDustMotes pass, their validation, and the CPU reference (float64)
 * of the per-mote lighting in LitDustMotes.cs.slang. The motes are the particles of an emitter-binding hook emitter
 * (ParticleEmitter.ts); this file covers how they scatter light.
 *
 * A mote scatters the light it receives, as a medium particle of FroxelFog would, so it reads the same light data:
 * the visibility light (VisibilityService: the CascadedShadowMap light in ShadowMap mode, else `lightIndex`, -1 = the
 * first directional light), its radiance Li and direction L at the mote from the scene light (a spot light's cone and
 * a point light's falloff included), its visibility at the mote (shadow map or a ray through the scene BVH), a
 * Henyey-Greenstein phase function and lightColor x lightIntensity, plus an isotropic ambient term:
 *     radiance = brightness x albedo x (ambient + V x Li x lightColor x lightIntensity x (HG(dot(v, L), g) + glint x G))
 * with v the unit direction from the camera to the mote. Motes outside the light cone or in shadow keep only the
 * ambient term, so a drifting mote lights up while it crosses a light shaft and goes dark when it leaves it.
 *
 * Twinkle: dust flakes tumble, and a flake flashes when its face mirrors the light towards the camera. Each mote has a
 * unit normal n(a) that tumbles with its age a, polar angle theta_0 + omega_1 a and azimuth phi_0 + omega_2 a with
 * per-mote rates in [0.5, 1.5] x tumbleRate (cycles / s); the glint lobe G = |dot(h, n)|^glintSharpness with
 * h = normalize(L - v), the half vector between the light and camera directions. G only appears where V > 0, so the
 * glints sparkle inside the shafts only.
 *
 * Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. Phase function after
 * Henyey and Greenstein, "Diffuse radiation in the galaxy", ApJ 1941 (the same form as FroxelFog's hgPhase).
 */

import { seededUniform, type PropertyValue } from "@web-falcor/falcor";
import { kFirstRenderStream } from "./ParticleEmitter.js";
import { type PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

/** How the mote's light visibility is computed. Values name the VisibilityService modes. */
export enum DustVisibility {
    /** Always lit (no shadows). */
    None = 0,
    /** The CascadedShadowMap of the visibility light (requires connected shadowMap and cascadeData edges). */
    ShadowMap = 1,
    /** A visibility ray through the scene BVH per mote. */
    RayTraced = 2,
}

/** Lighting and look of the motes (the non-emitter part of the pass properties). */
export interface DustLightingSettings {
    readonly visibility: DustVisibility;
    /** The scene light the motes scatter (-1 = first directional light; ShadowMap mode uses the shadow map's light). */
    readonly lightIndex: number;
    /** Linear RGB tint and scale of the light, as in FroxelFog. */
    readonly lightColor: Vector3;
    readonly lightIntensity: number;
    /** Henyey-Greenstein anisotropy g: > 0 scatters forward, so motes glow when the camera looks towards the light. */
    readonly anisotropy: number;
    /** Isotropic ambient radiance every mote receives. */
    readonly ambient: Vector3;
    /** Scattering albedo of a mote (linear RGB). */
    readonly albedo: Vector3;
    /** Overall radiance multiplier of the layer. */
    readonly brightness: number;
    /** Strength of the tumbling-flake glints (0 = no twinkle). */
    readonly glint: number;
    /** Exponent of the glint lobe; larger = shorter, sharper flashes. */
    readonly glintSharpness: number;
    /** Mean tumbling rate in cycles per second. */
    readonly tumbleRate: number;
    /** World diameter of a mote. */
    readonly size: number;
    /** Octaves of the log-uniform per-mote size spread. */
    readonly sizeVariation: number;
    /** Peak coverage of a mote in [0, 1]. */
    readonly opacity: number;
    /** Depth range (world units) in front of a surface over which motes fade out; 0 = hard depth test. */
    readonly softDepthFade: number;
    /** Largest sprite radius in pixels. */
    readonly maxSpriteRadius: number;
    /** Motes nearer to the camera than this view depth are not drawn (world units). */
    readonly near: number;
}

/**
 * Defaults: forward-scattering dust (g = 0.6), a faint ambient, 3 mm motes, gentle tumbling (one cycle in two seconds)
 * with sharp glints; ray-traced visibility, which works without a shadow map.
 */
export const kDefaultDustLighting: DustLightingSettings = Object.freeze({
    visibility: DustVisibility.RayTraced,
    lightIndex: -1,
    lightColor: [1, 1, 1] as Vector3,
    lightIntensity: 1,
    anisotropy: 0.6,
    ambient: [0.01, 0.01, 0.012] as Vector3,
    albedo: [0.9, 0.85, 0.8] as Vector3,
    brightness: 1,
    glint: 4,
    glintSharpness: 64,
    tumbleRate: 0.5,
    size: 0.003,
    sizeVariation: 0.5,
    opacity: 1,
    softDepthFade: 0.05,
    maxSpriteRadius: 4,
    near: 0.05,
});

// ---- property ranges ----

const kMaximumLightIndex = 255;
const kMaximumLightIntensity = 1000;
// |g| < 1 keeps the phase function finite; 0.95 is already a very narrow forward lobe.
const kMaximumAnisotropy = 0.95;
const kMaximumAmbient = 100;
// Radiance is accumulated in 16.16 fixed point; keep the multipliers well inside it.
const kMaximumBrightness = 64;
const kMaximumGlint = 64;
const kMinimumGlintSharpness = 1;
const kMaximumGlintSharpness = 4096;
const kMaximumTumbleRate = 20;
const kMaximumSize = 1;
const kMaximumSizeVariation = 4;
const kMaximumSoftDepthFade = 100;
const kMinimumSpriteRadiusBound = 1;
const kMaximumSpriteRadiusBound = 32;
const kMinimumNear = 1e-3;
const kMaximumNear = 10;

// ---- shared model constants (mirrored in LitDustMotes.cs.slang) ----

/** Identity streams of the per-mote randoms (sizes, tumble start angles and rates); mirror kStream* in the shader. */
export const kStreamMoteSize = kFirstRenderStream;
const kStreamTumblePolar = kFirstRenderStream + 1;
const kStreamTumbleAzimuth = kFirstRenderStream + 2;
const kStreamTumblePolarRate = kFirstRenderStream + 3;
const kStreamTumbleAzimuthRate = kFirstRenderStream + 4;
// Tumble rates per mote: 0.5x - 1.5x the mean.
const kTumbleRateMinimumFactor = 0.5;
const kTwoPi = 2 * Math.PI;
/** 1 / (4 pi): normalisation of the Henyey-Greenstein phase function. */
const kInverseFourPi = 1 / (4 * Math.PI);

/** Reads every lighting property present in `reader`. */
export function readDustLightingSettings(reader: PropertyReader, current: DustLightingSettings): DustLightingSettings {
    return {
        visibility: reader.enumeration("visibility", current.visibility, DustVisibility),
        lightIndex: reader.integer("lightIndex", current.lightIndex, -1, kMaximumLightIndex),
        lightColor: reader.vector3("lightColor", current.lightColor, 0, 1),
        lightIntensity: reader.number("lightIntensity", current.lightIntensity, 0, kMaximumLightIntensity),
        anisotropy: reader.number("anisotropy", current.anisotropy, -kMaximumAnisotropy, kMaximumAnisotropy),
        ambient: reader.vector3("ambient", current.ambient, 0, kMaximumAmbient),
        albedo: reader.vector3("albedo", current.albedo, 0, 1),
        brightness: reader.number("brightness", current.brightness, 0, kMaximumBrightness),
        glint: reader.number("glint", current.glint, 0, kMaximumGlint),
        glintSharpness: reader.number("glintSharpness", current.glintSharpness, kMinimumGlintSharpness, kMaximumGlintSharpness),
        tumbleRate: reader.number("tumbleRate", current.tumbleRate, 0, kMaximumTumbleRate),
        size: reader.number("size", current.size, 0, kMaximumSize),
        sizeVariation: reader.number("sizeVariation", current.sizeVariation, 0, kMaximumSizeVariation),
        opacity: reader.number("opacity", current.opacity, 0, 1),
        softDepthFade: reader.number("softDepthFade", current.softDepthFade, 0, kMaximumSoftDepthFade),
        maxSpriteRadius: reader.number("maxSpriteRadius", current.maxSpriteRadius, kMinimumSpriteRadiusBound, kMaximumSpriteRadiusBound),
        near: reader.number("near", current.near, kMinimumNear, kMaximumNear),
    };
}

/** The lighting settings as pass properties (enums by name). */
export function dustLightingProperties(settings: DustLightingSettings): Record<string, PropertyValue> {
    return {
        ...settings,
        visibility: DustVisibility[settings.visibility]!,
        lightColor: [...settings.lightColor],
        ambient: [...settings.ambient],
        albedo: [...settings.albedo],
    };
}

/** Henyey-Greenstein phase function; cosTheta = dot(view direction, direction to the light), as FroxelFog's hgPhase. */
export function henyeyGreenstein(cosTheta: number, anisotropy: number): number {
    const denominator = 1 + anisotropy * anisotropy - 2 * anisotropy * cosTheta;
    return (kInverseFourPi * (1 - anisotropy * anisotropy)) / (denominator * Math.sqrt(denominator));
}

/** The tumbling flake normal of a mote with `identity` at age `age`. */
export function tumbleNormal(identity: number, age: number, tumbleRate: number): Vector3 {
    const uniform = (stream: number): number => seededUniform(identity, 0, stream);
    const polar =
        Math.PI * uniform(kStreamTumblePolar) + kTwoPi * tumbleRate * (kTumbleRateMinimumFactor + uniform(kStreamTumblePolarRate)) * age;
    const azimuth =
        kTwoPi * uniform(kStreamTumbleAzimuth) + kTwoPi * tumbleRate * (kTumbleRateMinimumFactor + uniform(kStreamTumbleAzimuthRate)) * age;
    return [Math.sin(polar) * Math.cos(azimuth), Math.sin(polar) * Math.sin(azimuth), Math.cos(polar)];
}

/** Glint lobe |dot(h, n)|^sharpness for the unit view direction v (camera to mote) and light direction L (mote to light). */
export function glintLobe(view: Vector3, toLight: Vector3, normal: Vector3, sharpness: number): number {
    const half = [toLight[0] - view[0], toLight[1] - view[1], toLight[2] - view[2]];
    const length = Math.hypot(half[0]!, half[1]!, half[2]!);
    if (length === 0) return 0;
    const cosine = Math.abs((half[0]! * normal[0] + half[1]! * normal[1] + half[2]! * normal[2]) / length);
    return cosine ** sharpness;
}

/** Light arriving at a point: unit direction to the light and radiance (0 outside a spot cone). */
export interface DustLightSample {
    readonly toLight: Vector3;
    readonly radiance: Vector3;
}

/**
 * Light sample of a directional light (direction `direction`, the way the light travels) or of a point / spot light
 * without penumbra at `lightPosition` (intensity / distance^2, zero outside the cone of half-angle `openingAngle` around
 * `direction`); the scene's evalLightApproximate does the same on the GPU.
 */
export function dustLightSample(
    position: Vector3,
    light: {
        readonly kind: "directional" | "point";
        readonly direction: Vector3;
        readonly intensity: Vector3;
        readonly position?: Vector3;
        readonly openingAngle?: number;
    },
): DustLightSample {
    const directionLength = Math.hypot(...light.direction);
    const direction = light.direction.map((component) => component / directionLength) as Vector3;
    if (light.kind === "directional") return { toLight: [-direction[0], -direction[1], -direction[2]], radiance: [...light.intensity] };
    const offset = [0, 1, 2].map((axis) => light.position![axis]! - position[axis]!);
    const distanceSquared = offset.reduce((sum, component) => sum + component * component, 0);
    const distance = Math.sqrt(distanceSquared);
    const toLight = offset.map((component) => component / distance) as Vector3;
    const cosTheta = -(toLight[0] * direction[0] + toLight[1] * direction[1] + toLight[2] * direction[2]);
    const inside = cosTheta >= Math.cos(light.openingAngle ?? Math.PI);
    return { toLight, radiance: light.intensity.map((component) => (inside ? component / distanceSquared : 0)) as Vector3 };
}

/** Radiance of a mote given its light sample and visibility (the formula of the file comment). */
export function moteRadiance(
    settings: DustLightingSettings,
    identity: number,
    age: number,
    view: Vector3,
    light: DustLightSample,
    visibility: number,
): Vector3 {
    const phase = henyeyGreenstein(dot(view, light.toLight), settings.anisotropy);
    const glint =
        settings.glint * glintLobe(view, light.toLight, tumbleNormal(identity, age, settings.tumbleRate), settings.glintSharpness);
    return [0, 1, 2].map(
        (channel) =>
            settings.brightness *
            settings.albedo[channel]! *
            (settings.ambient[channel]! +
                visibility * light.radiance[channel]! * settings.lightColor[channel]! * settings.lightIntensity * (phase + glint)),
    ) as Vector3;
}

function dot(a: Vector3, b: Vector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
