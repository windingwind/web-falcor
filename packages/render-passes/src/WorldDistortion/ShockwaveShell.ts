/**
 * The shell of WorldShockwave as a function of explicit time, and the host mirror of ShockwaveShell.slang and of the
 * pass's ray integrals. `shockwaveState` is the one place where the radius and the fade are computed: the pass binds
 * its result, and particle emitters or lights synced to the same event can call it with the same settings and time
 * (e.g. a ShotTimeline frame's presentationTime). The mirror computes in double precision, so it matches the kernel to
 * float32 rounding, not bit for bit.
 */

import type { WorldVector3 } from "./WorldDistortion.js";
import type { WorldShockwaveSettings } from "./WorldShockwaveSettings.js";

/** Integral of the profile (1 - u^2)^2 over [-1, 1]; mirrors kShellProfileIntegral in ShockwaveShell.slang. */
export const kShellProfileIntegral = 16 / 15;

/** The shell at one time. */
export interface ShockwaveState {
    /** Whether the shell exists: time at or after startTime and radius below maxRadius. */
    readonly active: boolean;
    /** speed x (time - startTime); negative before the start. */
    readonly radius: number;
    /** (1 - radius / maxRadius)^falloff while active, 0 otherwise. */
    readonly fade: number;
}

/** A ray interval [enter, exit]; empty when exit <= enter. */
export interface ShellInterval {
    readonly enter: number;
    readonly exit: number;
}

/** WorldShockwave's integrals along one ray. */
export interface ShockwaveRaySample {
    /** World-space change of the ray direction, radians (the `deflection` output's xyz). */
    readonly deflection: WorldVector3;
    /** Integral of the profile along the visible crossings, 1 for a radial crossing (drives glow, dimming, blur). */
    readonly density: number;
    /** Length of the visible ray inside the shell (the `deflection` output's w). */
    readonly length: number;
    /** Distance at which the ray first enters the visible shell; Infinity when it misses. */
    readonly entry: number;
}

const kEmptyInterval: ShellInterval = { enter: 0, exit: 0 };

/** Radius of the shell at `time`: it starts as a point at startTime and grows at `speed`. */
export function shockwaveRadius(settings: WorldShockwaveSettings, time: number): number {
    return settings.speed * (time - settings.startTime);
}

/** The shell at `time` (defaults to the settings' own time). */
export function shockwaveState(settings: WorldShockwaveSettings, time = settings.time): ShockwaveState {
    const radius = shockwaveRadius(settings, time);
    const active = radius >= 0 && radius < settings.maxRadius;
    const fade = active ? (1 - radius / settings.maxRadius) ** settings.falloff : 0;
    return { active, radius, fade };
}

/** True when the shell at the settings' time changes any pixel (it exists and bends, glows or dims). */
export function shockwaveIsVisible(settings: WorldShockwaveSettings): boolean {
    const hasEffect = settings.strength !== 0 || settings.ringColour.some((value) => value > 0) || settings.attenuation > 0;
    const state = shockwaveState(settings);
    return hasEffect && state.active && state.fade > 0;
}

/** The front and back crossings of a ray (unit direction) through the shell, from the origin on (mirrors shellCrossings). */
export function shellCrossings(
    settings: WorldShockwaveSettings,
    origin: WorldVector3,
    direction: WorldVector3,
): { front: ShellInterval; back: ShellInterval } {
    const { radius } = shockwaveState(settings);
    const halfThickness = 0.5 * settings.thickness;
    const outer = sphereInterval(origin, direction, settings.center, radius + halfThickness);
    const innerRadius = radius - halfThickness;
    if (innerRadius <= 0) return { front: outer, back: kEmptyInterval };
    const inner = sphereInterval(origin, direction, settings.center, innerRadius);
    if (!(inner.exit > inner.enter)) return { front: outer, back: kEmptyInterval };
    return { front: { enter: outer.enter, exit: inner.enter }, back: { enter: inner.exit, exit: outer.exit } };
}

/**
 * WorldShockwave's integrals along one ray (unit direction) that reaches the visible surface at `visibleDistance`
 * (Infinity without geometry): the midpoint rule with `composite.stepCount` samples per visible crossing.
 */
export function integrateShockwave(
    settings: WorldShockwaveSettings,
    origin: WorldVector3,
    direction: WorldVector3,
    visibleDistance: number,
): ShockwaveRaySample {
    let deflection: WorldVector3 = [0, 0, 0];
    let density = 0;
    let length = 0;
    let entry = Infinity;
    if (!shockwaveIsVisible(settings)) return { deflection, density, length, entry };
    const state = shockwaveState(settings);
    const amplitude = settings.strength * state.fade;
    const halfThickness = 0.5 * settings.thickness;
    const crossings = shellCrossings(settings, origin, direction);
    for (const crossing of [crossings.front, crossings.back]) {
        const interval = { enter: crossing.enter, exit: Math.min(crossing.exit, visibleDistance) };
        if (!(interval.exit > interval.enter)) continue;
        entry = Math.min(entry, interval.enter);
        const steps = settings.composite.stepCount;
        const stepLength = (interval.exit - interval.enter) / steps;
        for (let step = 0; step < steps; step++) {
            const distance = interval.enter + (step + 0.5) * stepLength;
            const position: WorldVector3 = [
                origin[0] + distance * direction[0],
                origin[1] + distance * direction[1],
                origin[2] + distance * direction[2],
            ];
            const fromCenter: WorldVector3 = [
                position[0] - settings.center[0],
                position[1] - settings.center[1],
                position[2] - settings.center[2],
            ];
            const radialDistance = Math.hypot(...fromCenter);
            const u = (radialDistance - state.radius) / halfThickness;
            const slope = Math.abs(u) < 1 ? -4 * u * (1 - u * u) : 0;
            const scale = radialDistance > 0 ? (amplitude * slope) / halfThickness / radialDistance : 0;
            const gradient: WorldVector3 = [scale * fromCenter[0], scale * fromCenter[1], scale * fromCenter[2]];
            const along = gradient[0] * direction[0] + gradient[1] * direction[1] + gradient[2] * direction[2];
            deflection = [
                deflection[0] + (gradient[0] - along * direction[0]) * stepLength,
                deflection[1] + (gradient[1] - along * direction[1]) * stepLength,
                deflection[2] + (gradient[2] - along * direction[2]) * stepLength,
            ];
            density += Math.max(1 - u * u, 0) ** 2 * stepLength;
        }
        length += interval.exit - interval.enter;
    }
    return { deflection, density: density / (kShellProfileIntegral * halfThickness), length, entry };
}

/** Mirrors intersectSphere in WorldDistortion.slang: the part of a ray inside a sphere, clipped to start at the origin. */
function sphereInterval(origin: WorldVector3, direction: WorldVector3, center: WorldVector3, radius: number): ShellInterval {
    const toOrigin: WorldVector3 = [origin[0] - center[0], origin[1] - center[1], origin[2] - center[2]];
    const halfB = toOrigin[0] * direction[0] + toOrigin[1] * direction[1] + toOrigin[2] * direction[2];
    const c = toOrigin[0] ** 2 + toOrigin[1] ** 2 + toOrigin[2] ** 2 - radius * radius;
    const discriminant = halfB * halfB - c;
    if (!(discriminant > 0)) return kEmptyInterval;
    const root = Math.sqrt(discriminant);
    return { enter: Math.max(-halfB - root, 0), exit: -halfB + root };
}
