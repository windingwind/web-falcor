/**
 * GraphicSmokeFire model: the puff settings of the GraphicSmokeFire pass, their validation, and the CPU reference
 * (float64) of the per-pixel puff shape in GraphicSmokeFire.cs.slang. The puffs are the particles of an
 * emitter-binding hook emitter (ParticleEmitter.ts); this file covers how one puff looks.
 *
 * A puff is a procedural, hard-edged, scalloped blob: a sphere of world diameter lerp(sizeStart, sizeEnd, sqrt(life))
 * x 2^(sizeVariation (2u - 1)) (life = age / lifetime) whose screen silhouette, around the projected centre, has the
 * boundary radius
 *     B(theta) = R x (1 - scallop x (1 - |cos(n (theta - phi) / 2)|))
 * - n rounded lobes (n per puff in [lobesMin, lobesMax]) meeting in sharp inward cusps, the classic drawn cloud edge,
 * turning with phi = phi_0 + spin x age, so silhouettes keep changing. Coverage is hard with a one-pixel ramp,
 * saturate(B(theta) - d + 0.5) at pixel distance d. The puff bulges towards the camera like a sphere impostor, depth
 * z(d) = depth - (world radius) x sqrt(1 - (d / B)^2), so overlapping puffs cut each other along curved, moving
 * silhouettes and the scene cuts them where it is in front (per-pixel depth test against posW, a hard test).
 *
 * Fill (flat graphic colours, no lighting): an outline band of outlineWidth pixels inside the silhouette in
 * outlineColour; while life < smokeStart the puff is fire - bodyColour with a core of coreColour inside
 * d / B < coreSize x (1 - life / smokeStart), shrinking to nothing as the fire turns to smoke - and smokeColour after.
 * Where puffs overlap the nearest one wins the pixel (ties go to the lower slot), so the layer is an opaque union of
 * drawn shapes, not a soft additive sum.
 *
 * Hand-drawn timing: with drawingRate > 0 the emitter and every puff are evaluated at floor(time x drawingRate) /
 * drawingRate, the way hand-drawn effects animate "on twos"; the drawings hold between those times.
 *
 * Reserved neighbours: no comic glyph or burst shapes (G01) and no cel or toon lighting of any kind (A01); the fill is
 * flat colour by life, not shading.
 *
 * Licence: original implementation under the project's licence; procedural own-work shapes, no atlases, no Shadertoy
 * or NC source adapted.
 */

import { seededUniform, type PropertyValue } from "@web-falcor/falcor";
import { kFirstRenderStream } from "./ParticleEmitter.js";
import { type PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

/** The look of the puffs (the non-emitter part of the pass properties). */
export interface GraphicPuffSettings {
    /** World diameter at birth and at the end of the life. */
    readonly sizeStart: number;
    readonly sizeEnd: number;
    /** Octaves of the log-uniform per-puff size spread. */
    readonly sizeVariation: number;
    /** Range of lobes per puff silhouette. */
    readonly lobesMin: number;
    readonly lobesMax: number;
    /** Depth of the cusps between lobes as a share of the radius (0 = round). */
    readonly scallop: number;
    /** Turning rate of the lobes in radians per second (per puff in [-1, 1] x spin). */
    readonly spin: number;
    /** Fill colours (linear RGB). */
    readonly coreColour: Vector3;
    readonly bodyColour: Vector3;
    readonly smokeColour: Vector3;
    readonly outlineColour: Vector3;
    /** Core radius as a share of the silhouette at birth. */
    readonly coreSize: number;
    /** Share of the life after which a fire puff has become smoke (0 = smoke only, 1 = fire only). */
    readonly smokeStart: number;
    /** Outline band width in pixels (0 = none). */
    readonly outlineWidth: number;
    /** Drawings per second; 0 = continuous. */
    readonly drawingRate: number;
    /** Coverage scale in [0, 1]. */
    readonly opacity: number;
    /** Largest puff radius in pixels (cost bound). */
    readonly maxRadius: number;
    /** Puffs nearer to the camera than this view depth are not drawn (world units). */
    readonly near: number;
}

/**
 * Defaults: fire puffs of 15 cm growing to 45 cm, 5-8 lobes with cusps at 25% of the radius, a yellow core in an orange
 * body turning into grey-violet smoke halfway through the life, a dark two-pixel outline, drawn on twos at 12 drawings
 * per second (24 fps film).
 */
export const kDefaultGraphicPuff: GraphicPuffSettings = Object.freeze({
    sizeStart: 0.15,
    sizeEnd: 0.45,
    sizeVariation: 0.3,
    lobesMin: 5,
    lobesMax: 8,
    scallop: 0.25,
    spin: 1.5,
    coreColour: [1, 0.85, 0.3] as Vector3,
    bodyColour: [0.95, 0.35, 0.08] as Vector3,
    smokeColour: [0.35, 0.32, 0.4] as Vector3,
    outlineColour: [0.08, 0.04, 0.06] as Vector3,
    coreSize: 0.6,
    smokeStart: 0.5,
    outlineWidth: 2,
    drawingRate: 12,
    opacity: 1,
    maxRadius: 64,
    near: 0.05,
});

// ---- property ranges ----

const kMaximumSize = 100;
const kMaximumSizeVariation = 4;
/** Mirrors kMinimumLobes / kMaximumLobes in GraphicSmokeFire.cs.slang. */
export const kMinimumLobes = 3;
export const kMaximumLobes = 16;
// Cusps deeper than 90% of the radius split a puff into separate petals.
const kMaximumScallop = 0.9;
const kMaximumSpin = 20;
const kMaximumOutlineWidth = 16;
const kMaximumDrawingRate = 60;
const kMinimumRadiusBound = 1;
const kMaximumRadiusBound = 256;
const kMinimumNear = 1e-3;
const kMaximumNear = 10;

// ---- shared model constants (mirrored in GraphicSmokeFire.cs.slang) ----

/** Identity streams of the per-puff randoms; mirror kStream* in the shader. */
const kStreamPuffSize = kFirstRenderStream;
const kStreamLobes = kFirstRenderStream + 1;
const kStreamLobePhase = kFirstRenderStream + 2;
const kStreamSpin = kFirstRenderStream + 3;
const kTwoPi = 2 * Math.PI;

/** Reads every puff property present in `reader`. */
export function readGraphicPuffSettings(reader: PropertyReader, current: GraphicPuffSettings): GraphicPuffSettings {
    const settings: GraphicPuffSettings = {
        sizeStart: reader.number("sizeStart", current.sizeStart, 0, kMaximumSize),
        sizeEnd: reader.number("sizeEnd", current.sizeEnd, 0, kMaximumSize),
        sizeVariation: reader.number("sizeVariation", current.sizeVariation, 0, kMaximumSizeVariation),
        lobesMin: reader.integer("lobesMin", current.lobesMin, kMinimumLobes, kMaximumLobes),
        lobesMax: reader.integer("lobesMax", current.lobesMax, kMinimumLobes, kMaximumLobes),
        scallop: reader.number("scallop", current.scallop, 0, kMaximumScallop),
        spin: reader.number("spin", current.spin, -kMaximumSpin, kMaximumSpin),
        coreColour: reader.vector3("coreColour", current.coreColour, 0, 1),
        bodyColour: reader.vector3("bodyColour", current.bodyColour, 0, 1),
        smokeColour: reader.vector3("smokeColour", current.smokeColour, 0, 1),
        outlineColour: reader.vector3("outlineColour", current.outlineColour, 0, 1),
        coreSize: reader.number("coreSize", current.coreSize, 0, 1),
        smokeStart: reader.number("smokeStart", current.smokeStart, 0, 1),
        outlineWidth: reader.number("outlineWidth", current.outlineWidth, 0, kMaximumOutlineWidth),
        drawingRate: reader.number("drawingRate", current.drawingRate, 0, kMaximumDrawingRate),
        opacity: reader.number("opacity", current.opacity, 0, 1),
        maxRadius: reader.number("maxRadius", current.maxRadius, kMinimumRadiusBound, kMaximumRadiusBound),
        near: reader.number("near", current.near, kMinimumNear, kMaximumNear),
    };
    if (settings.lobesMin > settings.lobesMax) {
        throw new Error(`GraphicSmokeFire: lobesMin must not exceed lobesMax, got ${settings.lobesMin} > ${settings.lobesMax}`);
    }
    return settings;
}

/** The puff settings as pass properties. */
export function graphicPuffProperties(settings: GraphicPuffSettings): Record<string, PropertyValue> {
    return {
        ...settings,
        coreColour: [...settings.coreColour],
        bodyColour: [...settings.bodyColour],
        smokeColour: [...settings.smokeColour],
        outlineColour: [...settings.outlineColour],
    };
}

/** The time a drawing shows: floor(time x drawingRate) / drawingRate, or time itself when drawingRate is 0. */
export function drawingTime(time: number, drawingRate: number): number {
    return drawingRate > 0 ? Math.floor(time * drawingRate) / drawingRate : time;
}

/** The time-dependent shape of one puff. */
export interface PuffShape {
    /** World radius of the puff sphere. */
    readonly worldRadius: number;
    /** Number of lobes n. */
    readonly lobes: number;
    /** Lobe phase phi (radians). */
    readonly phase: number;
    /** Life share in [0, 1]. */
    readonly life: number;
}

/** The shape of a puff with `identity` at `age` of `lifetime`. */
export function puffShape(settings: GraphicPuffSettings, identity: number, age: number, lifetime: number): PuffShape {
    const uniform = (stream: number): number => seededUniform(identity, 0, stream);
    const life = Math.min(Math.max(age / lifetime, 0), 1);
    const sizeFactor = 2 ** (settings.sizeVariation * (2 * uniform(kStreamPuffSize) - 1));
    const diameter = (settings.sizeStart + (settings.sizeEnd - settings.sizeStart) * Math.sqrt(life)) * sizeFactor;
    const lobeChoices = settings.lobesMax - settings.lobesMin + 1;
    const lobes = settings.lobesMin + Math.min(Math.floor(uniform(kStreamLobes) * lobeChoices), lobeChoices - 1);
    const phase = kTwoPi * uniform(kStreamLobePhase) + settings.spin * (2 * uniform(kStreamSpin) - 1) * age;
    return { worldRadius: 0.5 * diameter, lobes, phase, life };
}

/** Boundary radius B(theta) of a silhouette of radius `radius` (pixels) at screen angle `theta`. */
export function scallopBoundary(radius: number, scallop: number, lobes: number, phase: number, theta: number): number {
    return radius * (1 - scallop * (1 - Math.abs(Math.cos((lobes * (theta - phase)) / 2))));
}

/** Hard coverage with a one-pixel ramp at pixel distance `distance` from the centre. */
export function puffCoverage(boundary: number, distance: number): number {
    return Math.min(Math.max(boundary - distance + 0.5, 0), 1);
}

/** Which fill a pixel of a puff gets. Values mirror kFill* in GraphicSmokeFire.cs.slang. */
export enum PuffFill {
    Outline = 0,
    Core = 1,
    Body = 2,
    Smoke = 3,
}

/** The fill at pixel distance `distance` inside a silhouette whose boundary there is `boundary` (pixels). */
export function puffFill(settings: GraphicPuffSettings, life: number, boundary: number, distance: number): PuffFill {
    if (boundary - distance < settings.outlineWidth) return PuffFill.Outline;
    if (life >= settings.smokeStart) return PuffFill.Smoke;
    const coreRadius = settings.coreSize * (1 - life / settings.smokeStart);
    return distance < coreRadius * boundary ? PuffFill.Core : PuffFill.Body;
}

/** Colour of a fill. */
export function puffFillColour(settings: GraphicPuffSettings, fill: PuffFill): Vector3 {
    return [settings.outlineColour, settings.coreColour, settings.bodyColour, settings.smokeColour][fill]!;
}

/** View depth of the puff surface at normalised distance d / B (the sphere impostor bulge). */
export function puffDepth(centerDepth: number, worldRadius: number, normalisedDistance: number): number {
    return centerDepth - worldRadius * Math.sqrt(Math.max(1 - normalisedDistance * normalisedDistance, 0));
}
