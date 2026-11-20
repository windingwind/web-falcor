/**
 * ParticleEmitter: settings, validation and CPU reference (float64) of the emitter-binding hook shared by the
 * emitter-driven particle passes (ParticleEmitterBindings and the effects built on it). ParticleEmitter.slang is the GPU
 * mirror of every formula here; ParticleEmitterEvaluate.cs.slang evaluates it per particle slot.
 *
 * Emitter state is a pure function of the explicit time t and the seeds: there is no integrated state and no history.
 *
 * Emission events. A continuous stream emits `rate` particles per second: particle k (k = 0, 1, ...) is born at
 *     b_k = (k + u_k) / rate,  u_k = H09 uniform(seed, k, kStreamBirthJitter),
 * and lives L_k = lifetime * (1 - lifetimeVariation * u) seconds. At time t only the particles k = n - j for
 * j = 0 .. ceil(rate * lifetime) can be alive (n = floor(t * rate)), so slot j of the stream holds particle n - j. On top
 * of the stream, every burst e at burstTimes[e] emits burstCount particles at once; burst e draws its random numbers
 * with its own event seed burstSeeds[e] (default: H09 hash(seed, e)), so re-seeding one burst leaves every other
 * particle unchanged. A particle's random numbers are H09 uniforms addressed by (event seed, index within the event,
 * stream); its identity hash (seededHash of the same address) keys the per-particle randoms of the render passes.
 *
 * Emission shapes (in the emitter frame: world space, or the world transform of scene instance `instance`, which binds
 * the emitter to that node and follows its animation):
 *   Point       : at `position`;
 *   Box         : uniform in the box position +/- boxHalfExtent;
 *   MeshSurface : uniform over the surface of mesh instance `instance` - a triangle is picked with probability
 *                 proportional to its world-space area (inverse CDF over the instance's triangles), then a uniform
 *                 point in it (Turk, "Generating Random Points in Triangles", Graphics Gems, 1990): barycentrics
 *                 (1 - sqrt(r1), sqrt(r1) (1 - r2), sqrt(r1) r2).
 * The launch direction is uniform in the cone of half-angle spreadAngle around the emitter axis (Point, Box) or the
 * triangle's face normal (MeshSurface); the speed is speed * (1 + speedVariation * (2u - 1)).
 *
 * Motion of a particle of age a (closed form of dv/dt = g + k (w - v), the emitter's local wind w pulling the
 * particle with drag rate k, plus a bounded per-particle turbulence wobble):
 *     x(a) = x0 + v0 T(a) + w (a - T(a)) + g S(a) + A (sin(omega_c a + phi_c) - sin(phi_c))   (per axis c)
 *     v(a) = v0 E(a) + w (1 - E(a)) + g T(a) + A omega_c cos(omega_c a + phi_c)
 *     E(a) = exp(-k a), T(a) = (1 - E(a)) / k, S(a) = (a - T(a)) / k
 * with the series of T and S for small k a (both tend to a and a^2 / 2 as k -> 0, so drag 0 is ballistic motion).
 * omega_c = 2 pi turbulenceFrequency (0.5 + u_c), phi_c = 2 pi u'_c from the particle's identity hash.
 *
 * Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. The triangle
 * sampling follows Turk (1990) and the orthonormal basis follows Duff et al., "Building an Orthonormal Basis,
 * Revisited", JCGT 2017 (algorithm references only).
 */

import { seededHash, seededUniform, type PropertyValue } from "@web-falcor/falcor";
import { type PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

/** Where particles are born. Values mirror kEmitterShape* in ParticleEmitter.slang. */
export enum EmitterShape {
    /** At the emitter position. */
    Point = 0,
    /** Uniformly inside the box position +/- boxHalfExtent. */
    Box = 1,
    /** Uniformly over the surface of mesh instance `instance` (area-weighted triangles). */
    MeshSurface = 2,
}

/** The emitter-binding settings (the emitter part of a pass's properties). */
export interface ParticleEmitterSettings {
    /** Evaluation time in seconds; the emitter state is a pure function of it. */
    readonly time: number;
    /** Seed of the continuous stream and of the default burst seeds (uint32). */
    readonly seed: number;
    readonly shape: EmitterShape;
    /** Scene instance whose world transform is the emitter frame (node binding); -1 = world space. Required by MeshSurface. */
    readonly instance: number;
    /** Emitter origin in the emitter frame (Point, Box). */
    readonly position: Vector3;
    /** Half extent of the Box shape in the emitter frame. */
    readonly boxHalfExtent: Vector3;
    /** Launch axis in the emitter frame (Point, Box); normalised on use. MeshSurface launches along the face normal. */
    readonly axis: Vector3;
    /** Half-angle of the launch cone in degrees (0 = along the axis, 180 = every direction). */
    readonly spreadAngle: number;
    /** Mean launch speed (world units / s). */
    readonly speed: number;
    /** Relative spread of the launch speed in [0, 1]. */
    readonly speedVariation: number;
    /** Continuous emission rate (particles / s); 0 = bursts only. */
    readonly rate: number;
    /** Longest particle lifetime (seconds). */
    readonly lifetime: number;
    /** Lifetimes are lifetime * (1 - lifetimeVariation * u), u uniform in [0, 1). */
    readonly lifetimeVariation: number;
    /** Times (seconds) of the burst events, at most kMaximumBursts. */
    readonly burstTimes: readonly number[];
    /** One uint32 seed per burst event, or empty for the default per-event seeds hash(seed, event). */
    readonly burstSeeds: readonly number[];
    /** Particles per burst event. */
    readonly burstCount: number;
    /** Constant acceleration (world units / s^2). */
    readonly gravity: Vector3;
    /** The emitter's local wind velocity (world units / s) that drag pulls the particles towards. */
    readonly wind: Vector3;
    /** Drag rate k (1 / s): the velocity relaxes towards the wind as exp(-k a). */
    readonly drag: number;
    /** Amplitude of the per-particle turbulence wobble (world units). */
    readonly turbulence: number;
    /** Mean frequency of the turbulence wobble (Hz); per particle and axis 0.5x - 1.5x of it. */
    readonly turbulenceFrequency: number;
}

/**
 * Defaults: a small fountain-like point emitter, 64 particles per second living two seconds, launched upwards in a
 * 20-degree cone at 1.5 m/s under Earth gravity (9.81 m/s^2) with mild drag.
 */
export const kDefaultParticleEmitter: ParticleEmitterSettings = Object.freeze({
    time: 0,
    seed: 0,
    shape: EmitterShape.Point,
    instance: -1,
    position: [0, 0, 0] as Vector3,
    boxHalfExtent: [0.5, 0.5, 0.5] as Vector3,
    axis: [0, 1, 0] as Vector3,
    spreadAngle: 20,
    speed: 1.5,
    speedVariation: 0.2,
    rate: 64,
    lifetime: 2,
    lifetimeVariation: 0.3,
    burstTimes: [] as number[],
    burstSeeds: [] as number[],
    burstCount: 0,
    gravity: [0, -9.81, 0] as Vector3,
    wind: [0, 0, 0] as Vector3,
    drag: 0.5,
    turbulence: 0,
    turbulenceFrequency: 1,
});

// ---- property ranges ----

// One day: the shader evaluates ages in float32 relative to the newest stream particle, but the stream index
// floor(time * rate) must stay below 2^32 (86400 s x 10000 / s = 8.6e8).
const kMaximumTime = 86400;
const kMaximumSeed = 0xffffffff;
// Scene instance indices; the pass checks the upper bound against the scene at execute time.
const kMaximumInstance = 1 << 24;
const kMaximumExtent = 1e4;
const kMaximumSpreadDegrees = 180;
// 1000 m/s covers bullets and sparks from grinders; everything visible on screen is slower.
const kMaximumSpeed = 1000;
const kMaximumRate = 10000;
// A lifetime below a millisecond is shorter than any frame; 100 s covers slow ambient dust.
const kMinimumLifetime = 1e-3;
const kMaximumLifetime = 100;
/** Most burst events per emitter; mirrors kMaximumBursts in ParticleEmitter.slang (two float4 / uint4 constants). */
export const kMaximumBursts = 8;
const kMaximumBurstCount = 65536;
const kMaximumAcceleration = 1000;
const kMaximumWind = 100;
const kMaximumDrag = 100;
const kMaximumTurbulence = 10;
const kMaximumTurbulenceFrequency = 20;
/** Most particle slots of one emitter (stream + bursts): 16 MiB of 64-byte records. */
export const kMaximumParticleSlots = 1 << 18;
// An axis shorter than this has no usable direction.
const kMinimumAxisLength = 1e-6;

// ---- shared model constants (mirrored in ParticleEmitter.slang) ----

/** Bytes per particle record (four float4); see ParticleRecord in ParticleEmitter.slang. */
export const kParticleRecordBytes = 64;
/** Below this k a the drag terms T and S use their series to the cubic term (relative error below 1e-10). */
export const kDragSeriesThreshold = 1e-2;
// H09 streams of the per-particle random numbers; mirror kStream* in ParticleEmitter.slang.
const kStreamBirthJitter = 0;
const kStreamLifetime = 1;
const kStreamSpeed = 2;
const kStreamDirectionCos = 3;
const kStreamDirectionAngle = 4;
const kStreamPositionX = 5;
const kStreamPositionY = 6;
const kStreamPositionZ = 7;
const kStreamIdentity = 8;
const kStreamBurstSeed = 9;
/** Streams 16+ of uniform(identity, 0, stream) are free for render passes; 16-21 are the turbulence wobble's. */
export const kStreamTurbulenceFrequency = 16;
export const kStreamTurbulencePhase = 19;
/** First identity stream that render passes may use for their own per-particle randoms. */
export const kFirstRenderStream = 32;
const kTwoPi = 2 * Math.PI;
const kRadiansPerDegree = Math.PI / 180;
// Turbulence frequency spread around the mean: 0.5x - 1.5x.
const kTurbulenceFrequencyMinimumFactor = 0.5;

/** Reads every emitter property present in `reader`; the caller assigns the result only if all are valid. */
export function readParticleEmitterSettings(reader: PropertyReader, current: ParticleEmitterSettings): ParticleEmitterSettings {
    const settings: ParticleEmitterSettings = {
        time: reader.number("time", current.time, 0, kMaximumTime),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        shape: reader.enumeration("shape", current.shape, EmitterShape),
        instance: reader.integer("instance", current.instance, -1, kMaximumInstance),
        position: reader.vector3("position", current.position, -kMaximumExtent, kMaximumExtent),
        boxHalfExtent: reader.vector3("boxHalfExtent", current.boxHalfExtent, 0, kMaximumExtent),
        axis: reader.vector3("axis", current.axis, -1, 1),
        spreadAngle: reader.number("spreadAngle", current.spreadAngle, 0, kMaximumSpreadDegrees),
        speed: reader.number("speed", current.speed, 0, kMaximumSpeed),
        speedVariation: reader.number("speedVariation", current.speedVariation, 0, 1),
        rate: reader.number("rate", current.rate, 0, kMaximumRate),
        lifetime: reader.number("lifetime", current.lifetime, kMinimumLifetime, kMaximumLifetime),
        lifetimeVariation: reader.number("lifetimeVariation", current.lifetimeVariation, 0, 1),
        burstTimes: reader.numberList("burstTimes", current.burstTimes, 0, kMaximumTime, 0, kMaximumBursts),
        burstSeeds: reader.numberList("burstSeeds", current.burstSeeds, 0, kMaximumSeed, 0, kMaximumBursts),
        burstCount: reader.integer("burstCount", current.burstCount, 0, kMaximumBurstCount),
        gravity: reader.vector3("gravity", current.gravity, -kMaximumAcceleration, kMaximumAcceleration),
        wind: reader.vector3("wind", current.wind, -kMaximumWind, kMaximumWind),
        drag: reader.number("drag", current.drag, 0, kMaximumDrag),
        turbulence: reader.number("turbulence", current.turbulence, 0, kMaximumTurbulence),
        turbulenceFrequency: reader.number("turbulenceFrequency", current.turbulenceFrequency, 0, kMaximumTurbulenceFrequency),
    };
    validateEmitterCombination(settings);
    return settings;
}

/** Checks that span several properties; they throw like a single invalid property. */
function validateEmitterCombination(settings: ParticleEmitterSettings): void {
    if (Math.hypot(...settings.axis) < kMinimumAxisLength) {
        throw new Error(`ParticleEmitter: property 'axis' must have a direction, got ${JSON.stringify(settings.axis)}`);
    }
    if (settings.burstSeeds.some((seed) => !Number.isInteger(seed))) {
        throw new Error(`ParticleEmitter: property 'burstSeeds' must hold uint32 integers, got ${JSON.stringify(settings.burstSeeds)}`);
    }
    if (settings.burstSeeds.length !== 0 && settings.burstSeeds.length !== settings.burstTimes.length) {
        throw new Error(
            `ParticleEmitter: property 'burstSeeds' must be empty or hold one seed per burst time ` +
                `(${settings.burstTimes.length}), got ${settings.burstSeeds.length}`,
        );
    }
    if (settings.shape === EmitterShape.MeshSurface && settings.instance < 0) {
        throw new Error("ParticleEmitter: shape 'MeshSurface' needs a mesh instance (property 'instance' >= 0)");
    }
    const slots = particleSlotCount(settings);
    if (slots > kMaximumParticleSlots) {
        throw new Error(
            `ParticleEmitter: rate x lifetime + burstTimes x burstCount must give at most ${kMaximumParticleSlots} particle slots, ` +
                `got ${slots}`,
        );
    }
}

/** The emitter settings as pass properties (enums by name); reading them back is a no-op. */
export function particleEmitterProperties(settings: ParticleEmitterSettings): Record<string, PropertyValue> {
    return {
        time: settings.time,
        seed: settings.seed,
        shape: EmitterShape[settings.shape]!,
        instance: settings.instance,
        position: [...settings.position],
        boxHalfExtent: [...settings.boxHalfExtent],
        axis: [...settings.axis],
        spreadAngle: settings.spreadAngle,
        speed: settings.speed,
        speedVariation: settings.speedVariation,
        rate: settings.rate,
        lifetime: settings.lifetime,
        lifetimeVariation: settings.lifetimeVariation,
        burstTimes: [...settings.burstTimes],
        burstSeeds: [...settings.burstSeeds],
        burstCount: settings.burstCount,
        gravity: [...settings.gravity],
        wind: [...settings.wind],
        drag: settings.drag,
        turbulence: settings.turbulence,
        turbulenceFrequency: settings.turbulenceFrequency,
    };
}

/** Slots of the continuous stream: every particle that can be alive at one time, ceil(rate * lifetime) + 1 (0 without a stream). */
export function streamSlotCount(settings: ParticleEmitterSettings): number {
    return settings.rate > 0 ? Math.ceil(settings.rate * settings.lifetime) + 1 : 0;
}

/** All particle slots: the stream's plus burstCount per burst event. */
export function particleSlotCount(settings: ParticleEmitterSettings): number {
    return streamSlotCount(settings) + settings.burstTimes.length * settings.burstCount;
}

/** The seed of burst event `event`: burstSeeds[event], or hash(seed, event) when burstSeeds is empty. */
export function burstSeed(settings: ParticleEmitterSettings, event: number): number {
    return settings.burstSeeds.length > 0 ? settings.burstSeeds[event]! : seededHash(settings.seed, event, kStreamBurstSeed);
}

/**
 * Per-frame timing of the stream, computed in float64 so the shader only sees small numbers: the newest stream particle
 * n = floor(time * rate) and the time since its slot opened, time - n / rate, in [0, 1 / rate).
 */
export interface EmitterClock {
    readonly newestIndex: number;
    readonly phase: number;
    /** time - burstTimes[e] for every burst event (negative before the burst). */
    readonly burstAges: readonly number[];
}

/** The clock of `settings` at its time. */
export function emitterClock(settings: ParticleEmitterSettings): EmitterClock {
    const newestIndex = settings.rate > 0 ? Math.floor(settings.time * settings.rate) : 0;
    return {
        newestIndex,
        phase: settings.rate > 0 ? settings.time - newestIndex / settings.rate : 0,
        burstAges: settings.burstTimes.map((burstTime) => settings.time - burstTime),
    };
}

/** Which particle a slot holds at the current time; `alive` is false for an empty slot. */
export interface SlotParticle {
    readonly alive: boolean;
    /** Seed of the particle's emission event (the stream seed or the burst's seed). */
    readonly eventSeed: number;
    /** Index of the particle within its event (k for the stream, 0 .. burstCount - 1 for a burst). */
    readonly index: number;
    /** 0 for the stream, 1 + e for burst e. */
    readonly event: number;
    /** Age in seconds at the current time. */
    readonly age: number;
    readonly lifetime: number;
}

/** The particle in slot `slot` (see the file comment: stream slots first, then burstCount slots per burst). */
export function slotParticle(settings: ParticleEmitterSettings, clock: EmitterClock, slot: number): SlotParticle {
    const streamSlots = streamSlotCount(settings);
    if (slot < streamSlots) {
        const index = clock.newestIndex - slot;
        const lifetime = particleLifetime(settings, settings.seed, Math.max(index, 0));
        if (index < 0) return { alive: false, eventSeed: settings.seed, index: 0, event: 0, age: 0, lifetime };
        const age = clock.phase + (slot - seededUniform(settings.seed, index, kStreamBirthJitter)) / settings.rate;
        return { alive: age >= 0 && age < lifetime, eventSeed: settings.seed, index, event: 0, age, lifetime };
    }
    const burstSlot = slot - streamSlots;
    const event = Math.floor(burstSlot / settings.burstCount);
    const index = burstSlot - event * settings.burstCount;
    const eventSeed = burstSeed(settings, event);
    const lifetime = particleLifetime(settings, eventSeed, index);
    const age = clock.burstAges[event]!;
    return { alive: age >= 0 && age < lifetime, eventSeed, index, event: 1 + event, age, lifetime };
}

function particleLifetime(settings: ParticleEmitterSettings, eventSeed: number, index: number): number {
    return settings.lifetime * (1 - settings.lifetimeVariation * seededUniform(eventSeed, index, kStreamLifetime));
}

/** A 3 x 4 affine transform (rows) from the emitter frame to world space; the identity for world-space emitters. */
export type EmitterFrame = readonly [readonly number[], readonly number[], readonly number[]];

/** The identity emitter frame. */
export const kWorldFrame: EmitterFrame = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
];

/** A world-space triangle of a MeshSurface emitter, in the instance's index order. */
export type SurfaceTriangle = readonly [Vector3, Vector3, Vector3];

/** Birth state of a particle: where it is born and how it is launched. */
export interface ParticleBirth {
    readonly position: Vector3;
    readonly velocity: Vector3;
    /** Triangle of a MeshSurface emitter (-1 otherwise). */
    readonly triangle: number;
}

/**
 * Birth of the particle (eventSeed, index). `frame` is the emitter frame; MeshSurface emitters need the instance's
 * world-space triangles and their inclusive area prefix sums (surfaceCdf).
 */
export function particleBirth(
    settings: ParticleEmitterSettings,
    eventSeed: number,
    index: number,
    frame: EmitterFrame = kWorldFrame,
    triangles: readonly SurfaceTriangle[] = [],
    cdf: readonly number[] = [],
): ParticleBirth {
    const uniform = (stream: number): number => seededUniform(eventSeed, index, stream);
    let position: Vector3;
    let axis: Vector3;
    let triangle = -1;
    if (settings.shape === EmitterShape.MeshSurface) {
        triangle = sampleSurfaceCdf(cdf, uniform(kStreamPositionX));
        const [a, b, c] = triangles[triangle]!;
        const root = Math.sqrt(uniform(kStreamPositionY));
        const second = uniform(kStreamPositionZ);
        const weights = [1 - root, root * (1 - second), root * second] as const;
        position = perAxis((axisIndex) => weights[0] * a[axisIndex] + weights[1] * b[axisIndex] + weights[2] * c[axisIndex]);
        axis = normalize(cross(subtract(b, a), subtract(c, a)));
    } else {
        let local: Vector3 = [...settings.position];
        if (settings.shape === EmitterShape.Box) {
            const unit: Vector3 = [uniform(kStreamPositionX), uniform(kStreamPositionY), uniform(kStreamPositionZ)];
            local = perAxis((axisIndex) => settings.position[axisIndex] + (2 * unit[axisIndex] - 1) * settings.boxHalfExtent[axisIndex]);
        }
        position = emitterTransformPoint(frame, local);
        axis = normalize(emitterTransformVector(frame, normalize(settings.axis)));
    }
    const direction = emitterConeDirection(axis, settings.spreadAngle, uniform(kStreamDirectionCos), uniform(kStreamDirectionAngle));
    const speed = settings.speed * (1 + settings.speedVariation * (2 * uniform(kStreamSpeed) - 1));
    return { position, velocity: scale(direction, speed), triangle };
}

/** The identity hash of particle (eventSeed, index): the seed of its render-side randoms uniform(identity, 0, stream). */
export function particleIdentity(eventSeed: number, index: number): number {
    return seededHash(eventSeed, index, kStreamIdentity);
}

/** Position and velocity of a particle at age `age`. */
export interface ParticleKinematics {
    readonly position: Vector3;
    readonly velocity: Vector3;
}

/** The closed-form motion of the file comment for a particle with `birth` and `identity` at age `age`. */
export function particleMotion(settings: ParticleEmitterSettings, birth: ParticleBirth, identity: number, age: number): ParticleKinematics {
    const { decay, travel, fall } = particleDragTerms(settings.drag, age);
    const position = perAxis((axis) => {
        const wobble = turbulenceWave(settings, identity, axis);
        return (
            birth.position[axis] +
            birth.velocity[axis] * travel +
            settings.wind[axis] * (age - travel) +
            settings.gravity[axis] * fall +
            settings.turbulence * (Math.sin(wobble.angularFrequency * age + wobble.phase) - Math.sin(wobble.phase))
        );
    });
    const velocity = perAxis((axis) => {
        const wobble = turbulenceWave(settings, identity, axis);
        return (
            birth.velocity[axis] * decay +
            settings.wind[axis] * (1 - decay) +
            settings.gravity[axis] * travel +
            settings.turbulence * wobble.angularFrequency * Math.cos(wobble.angularFrequency * age + wobble.phase)
        );
    });
    return { position, velocity };
}

/** E(a) = exp(-k a), T(a) and S(a) of the closed-form drag motion (series below kDragSeriesThreshold). */
export function particleDragTerms(drag: number, age: number): { decay: number; travel: number; fall: number } {
    const product = drag * age;
    const decay = Math.exp(-product);
    if (product < kDragSeriesThreshold) {
        return {
            decay,
            travel: age * (1 - product / 2 + (product * product) / 6 - (product * product * product) / 24),
            fall: age * age * (0.5 - product / 6 + (product * product) / 24 - (product * product * product) / 120),
        };
    }
    const travel = (1 - decay) / drag;
    return { decay, travel, fall: (age - travel) / drag };
}

function turbulenceWave(settings: ParticleEmitterSettings, identity: number, axis: number): { angularFrequency: number; phase: number } {
    const frequencyFactor = kTurbulenceFrequencyMinimumFactor + seededUniform(identity, 0, kStreamTurbulenceFrequency + axis);
    return {
        angularFrequency: kTwoPi * settings.turbulenceFrequency * frequencyFactor,
        phase: kTwoPi * seededUniform(identity, 0, kStreamTurbulencePhase + axis),
    };
}

/** One evaluated slot: the CPU counterpart of a ParticleRecord. */
export interface EvaluatedParticle {
    readonly slot: SlotParticle;
    readonly birth: ParticleBirth;
    readonly identity: number;
    readonly now: ParticleKinematics;
}

/** Every slot of `settings` at its time (empty slots included, with alive = false). */
export function evaluateParticles(
    settings: ParticleEmitterSettings,
    frame: EmitterFrame = kWorldFrame,
    triangles: readonly SurfaceTriangle[] = [],
): EvaluatedParticle[] {
    const clock = emitterClock(settings);
    const cdf = surfaceCdf(triangles);
    const particles: EvaluatedParticle[] = [];
    for (let slot = 0; slot < particleSlotCount(settings); slot++) {
        const particle = slotParticle(settings, clock, slot);
        const birth = particleBirth(settings, particle.eventSeed, particle.index, frame, triangles, cdf);
        const identity = particleIdentity(particle.eventSeed, particle.index);
        particles.push({ slot: particle, birth, identity, now: particleMotion(settings, birth, identity, particle.age) });
    }
    return particles;
}

/** Inclusive prefix sums of the triangle areas (the unnormalised CDF of the area-weighted triangle choice). */
export function surfaceCdf(triangles: readonly SurfaceTriangle[]): number[] {
    let total = 0;
    return triangles.map(([a, b, c]) => (total += 0.5 * length(cross(subtract(b, a), subtract(c, a)))));
}

/** The first triangle whose inclusive prefix sum exceeds u * total (binary search, as the shader does). */
export function sampleSurfaceCdf(cdf: readonly number[], u: number): number {
    const target = u * cdf[cdf.length - 1]!;
    let low = 0;
    let high = cdf.length - 1;
    while (low < high) {
        const middle = (low + high) >> 1;
        if (cdf[middle]! > target) high = middle;
        else low = middle + 1;
    }
    return low;
}

/**
 * A direction uniform in the cone of half-angle `spreadDegrees` around the unit `axis`: cos(theta) uniform in
 * [cos(spread), 1], phi = 2 pi uAngle, in the orthonormal basis of `axis`.
 */
export function emitterConeDirection(axis: Vector3, spreadDegrees: number, uCos: number, uAngle: number): Vector3 {
    const cosSpread = Math.cos(spreadDegrees * kRadiansPerDegree);
    const cosTheta = 1 - uCos * (1 - cosSpread);
    const sinTheta = Math.sqrt(Math.max(1 - cosTheta * cosTheta, 0));
    const phi = kTwoPi * uAngle;
    const [tangent, bitangent] = emitterOrthonormalBasis(axis);
    return perAxis(
        (index) => axis[index] * cosTheta + tangent[index] * sinTheta * Math.cos(phi) + bitangent[index] * sinTheta * Math.sin(phi),
    );
}

/** Tangent and bitangent of a unit normal, branchless up to the sign (Duff et al. 2017). */
export function emitterOrthonormalBasis(normal: Vector3): [Vector3, Vector3] {
    const sign = normal[2] >= 0 ? 1 : -1;
    const a = -1 / (sign + normal[2]);
    const b = normal[0] * normal[1] * a;
    return [
        [1 + sign * normal[0] * normal[0] * a, sign * b, -sign * normal[0]],
        [b, sign + normal[1] * normal[1] * a, -normal[1]],
    ];
}

/** The point `local` of the emitter frame in world space. */
export function emitterTransformPoint(frame: EmitterFrame, local: Vector3): Vector3 {
    return perAxis((row) => frame[row]![0]! * local[0] + frame[row]![1]! * local[1] + frame[row]![2]! * local[2] + frame[row]![3]!);
}

/** The direction `local` of the emitter frame in world space (not normalised). */
export function emitterTransformVector(frame: EmitterFrame, local: Vector3): Vector3 {
    return perAxis((row) => frame[row]![0]! * local[0] + frame[row]![1]! * local[1] + frame[row]![2]! * local[2]);
}

/** The vector whose component on each axis is `component(axis)`. */
function perAxis(component: (axis: 0 | 1 | 2) => number): Vector3 {
    return [component(0), component(1), component(2)];
}

function subtract(a: Vector3, b: Vector3): Vector3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale(a: Vector3, factor: number): Vector3 {
    return [a[0] * factor, a[1] * factor, a[2] * factor];
}

function cross(a: Vector3, b: Vector3): Vector3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function length(a: Vector3): number {
    return Math.hypot(a[0], a[1], a[2]);
}

function normalize(a: Vector3): Vector3 {
    return scale(a, 1 / length(a));
}

/** A particle record as read back from the GPU record buffer (ParticleRecord in ParticleEmitter.slang). */
export interface ParticleRecordData {
    readonly birthPosition: Vector3;
    readonly age: number;
    readonly birthVelocity: Vector3;
    /** 0 for an empty slot. */
    readonly lifetime: number;
    readonly position: Vector3;
    readonly identity: number;
    readonly velocity: Vector3;
    /** 0 = stream, 1 + e = burst e. */
    readonly event: number;
}

// uint32 words per record: four uint4.
const kRecordWords = kParticleRecordBytes / 4;

/** Decodes `slots` records from the raw bits of a record buffer. */
export function decodeParticleRecords(bits: Uint32Array, slots: number): ParticleRecordData[] {
    const floats = new Float32Array(bits.buffer, bits.byteOffset, bits.length);
    const vector = (word: number): Vector3 => [floats[word]!, floats[word + 1]!, floats[word + 2]!];
    const records: ParticleRecordData[] = [];
    for (let slot = 0; slot < slots; slot++) {
        const base = slot * kRecordWords;
        records.push({
            birthPosition: vector(base),
            age: floats[base + 3]!,
            birthVelocity: vector(base + 4),
            lifetime: floats[base + 7]!,
            position: vector(base + 8),
            identity: bits[base + 11]!,
            velocity: vector(base + 12),
            event: bits[base + 15]!,
        });
    }
    return records;
}
