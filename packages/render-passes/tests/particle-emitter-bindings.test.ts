/**
 * ParticleEmitter (the emitter-binding hook) on the CPU: settings validation, which particles the slots hold at a
 * time, per-event seeds, the closed-form motion against a numerical integration, cone launch directions, node frames
 * and area-weighted mesh-surface emission. Read as usage examples of ParticleEmitter.ts.
 */

import { Properties, seededUniform } from "@web-falcor/falcor";
import { describe, expect, it } from "vitest";
import {
    EmitterShape,
    PropertyReader,
    emitterClock,
    emitterConeDirection,
    evaluateParticles,
    kDefaultParticleEmitter,
    kDefaultParticleSprite,
    kMaximumParticleSlots,
    particleBirth,
    particleDragTerms,
    particleEmitterProperties,
    particleLifeFade,
    particleMotion,
    particleSlotCount,
    readParticleEmitterSettings,
    readParticleSpriteSettings,
    sampleSurfaceCdf,
    slotParticle,
    surfaceCdf,
    type EmitterFrame,
    type ParticleEmitterSettings,
    type SurfaceTriangle,
    type Vector3,
} from "../src/index.js";

/** Reads `properties` on top of the defaults, as the passes do. */
function emitterOf(properties: Record<string, unknown>): ParticleEmitterSettings {
    const reader = new PropertyReader("Test", new Properties(properties as never));
    const settings = readParticleEmitterSettings(reader, kDefaultParticleEmitter);
    reader.rejectUnknown();
    return settings;
}

/** Two triangles of very different areas (2 and 0.125) in the plane y = 1. */
const kTriangles: SurfaceTriangle[] = [
    [
        [0, 1, 0],
        [2, 1, 0],
        [0, 1, -2],
    ],
    [
        [3, 1, 0],
        [3.5, 1, 0],
        [3, 1, -0.5],
    ],
];

describe("ParticleEmitter settings", () => {
    it("reads emitters with enums by name and round-trips through its properties", () => {
        const settings = emitterOf({ shape: "Box", boxHalfExtent: [1, 0.5, 1], rate: 10, burstTimes: [0.5, 1], burstCount: 4 });
        expect(settings.shape).toBe(EmitterShape.Box);
        expect(particleSlotCount(settings)).toBe(Math.ceil(10 * 2) + 1 + 2 * 4);
        expect(emitterOf(particleEmitterProperties(settings))).toEqual(settings);
    });

    it("rejects invalid combinations as a whole update", () => {
        expect(() => emitterOf({ shape: "MeshSurface" })).toThrow(/needs a mesh instance/);
        expect(() => emitterOf({ shape: 2, instance: 0 })).toThrow(/one of Point, Box, MeshSurface/);
        expect(() => emitterOf({ axis: [0, 0, 0] })).toThrow(/must have a direction/);
        expect(() => emitterOf({ burstTimes: [1, 2], burstSeeds: [5] })).toThrow(/one seed per burst time/);
        expect(() => emitterOf({ burstTimes: [1], burstSeeds: [0.5] })).toThrow(/uint32 integers/);
        expect(() => emitterOf({ rate: 10000, lifetime: 100 })).toThrow(new RegExp(`at most ${kMaximumParticleSlots}`));
        expect(() => emitterOf({ time: -1 })).toThrow(/'time' must be a finite number/);
        expect(() => emitterOf({ emitterSpeed: 1 })).toThrow(/unknown property 'emitterSpeed'/);
    });

    it("validates the sprite fades together", () => {
        const reader = new PropertyReader("Test", new Properties({ fadeIn: 0.6, fadeOut: 0.6 }));
        expect(() => readParticleSpriteSettings(reader, kDefaultParticleSprite)).toThrow(/fadeIn \+ fadeOut must be at most 1/);
        expect(particleLifeFade({ ...kDefaultParticleSprite, fadeIn: 0.2, fadeOut: 0.5 }, 0.1)).toBeCloseTo(0.5, 12);
        expect(particleLifeFade({ ...kDefaultParticleSprite, fadeIn: 0.2, fadeOut: 0.5 }, 0.75)).toBeCloseTo(0.5, 12);
    });
});

describe("ParticleEmitter slots", () => {
    it("holds exactly the stream particles that are alive at the time", () => {
        const settings = emitterOf({ rate: 7, lifetime: 1.3, lifetimeVariation: 0.5, time: 5.37, seed: 9 });
        const clock = emitterClock(settings);
        const fromSlots = new Set<number>();
        for (let slot = 0; slot < particleSlotCount(settings); slot++) {
            const particle = slotParticle(settings, clock, slot);
            if (particle.alive) fromSlots.add(particle.index);
        }
        // Brute force from the definition: particle k is born at (k + u_k) / rate and lives lifetime (1 - variation u'_k);
        // u_k and u'_k are the H09 streams 0 (birth jitter) and 1 (lifetime) of ParticleEmitter.ts.
        const alive = new Set<number>();
        for (let index = 0; index <= Math.ceil(settings.time * settings.rate); index++) {
            const birth = (index + seededUniform(settings.seed, index, 0)) / settings.rate;
            const lifetime = settings.lifetime * (1 - settings.lifetimeVariation * seededUniform(settings.seed, index, 1));
            if (birth <= settings.time && settings.time < birth + lifetime) alive.add(index);
        }
        expect(fromSlots.size).toBeGreaterThan(3);
        expect([...fromSlots].sort()).toEqual([...alive].sort());
    });

    it("has no stream particle before time 0 and burst particles only within their lifetime", () => {
        const settings = emitterOf({ rate: 0, burstTimes: [1, 2.5], burstCount: 16, lifetime: 1, lifetimeVariation: 0 });
        const aliveAt = (time: number): number[] => {
            const timed = { ...settings, time };
            const clock = emitterClock(timed);
            return Array.from({ length: particleSlotCount(timed) }, (_, slot) => slotParticle(timed, clock, slot)).flatMap((particle) =>
                particle.alive ? [particle.event] : [],
            );
        };
        expect(aliveAt(0.5)).toEqual([]);
        expect(aliveAt(1.5)).toEqual(Array(16).fill(1));
        expect(aliveAt(2.6)).toEqual(Array(16).fill(2));
        expect(aliveAt(4)).toEqual([]);
    });

    it("re-seeds one burst event without touching the others", () => {
        const base = emitterOf({ rate: 20, burstTimes: [0.2, 0.4], burstSeeds: [11, 12], burstCount: 8, time: 0.5, spreadAngle: 60 });
        const reseeded = { ...base, burstSeeds: [11, 99] };
        const before = evaluateParticles(base);
        const after = evaluateParticles(reseeded);
        before.forEach((particle, slot) => {
            const changed = JSON.stringify(particle) !== JSON.stringify(after[slot]);
            expect(changed).toBe(particle.slot.event === 2);
        });
    });
});

describe("ParticleEmitter motion", () => {
    it("matches a fine numerical integration of dv/dt = g + k (w - v) plus the turbulence wobble", () => {
        const settings = emitterOf({ drag: 1.7, wind: [2, 0, -1], gravity: [0, -9.81, 0], turbulence: 0.05, turbulenceFrequency: 3 });
        const birth = particleBirth(settings, 3, 7);
        const identity = 12345;
        const age = 1.25;
        // Explicit midpoint integration of the drag ODE; the turbulence displacement is added analytically.
        const steps = 200000;
        const step = age / steps;
        const position = [...birth.position];
        const velocity = [...birth.velocity];
        for (let index = 0; index < steps; index++) {
            const half = velocity.map((v, axis) => v + 0.5 * step * (settings.gravity[axis]! + settings.drag * (settings.wind[axis]! - v)));
            for (let axis = 0; axis < 3; axis++) {
                position[axis]! += step * half[axis]!;
                velocity[axis]! += step * (settings.gravity[axis]! + settings.drag * (settings.wind[axis]! - half[axis]!));
            }
        }
        const withoutTurbulence = particleMotion({ ...settings, turbulence: 0 }, birth, identity, age);
        withoutTurbulence.position.forEach((value, axis) => expect(value).toBeCloseTo(position[axis]!, 6));
        withoutTurbulence.velocity.forEach((value, axis) => expect(value).toBeCloseTo(velocity[axis]!, 6));
        // The wobble is bounded by twice its amplitude and starts at zero.
        const withTurbulence = particleMotion(settings, birth, identity, age);
        withTurbulence.position.forEach((value, axis) =>
            expect(Math.abs(value - withoutTurbulence.position[axis]!)).toBeLessThanOrEqual(2 * settings.turbulence + 1e-12),
        );
        expect(particleMotion(settings, birth, identity, 0).position).toEqual(birth.position);
    });

    it("is continuous across the drag series threshold and ballistic without drag", () => {
        // Just below the threshold (k a = 0.01) the series agrees with the exact closed form evaluated in float64.
        const age = 0.5;
        const drag = 0.0199999;
        const series = particleDragTerms(drag, age);
        const exactTravel = (1 - Math.exp(-drag * age)) / drag;
        expect(Math.abs(series.travel / exactTravel - 1)).toBeLessThan(1e-10);
        expect(Math.abs(series.fall / ((age - exactTravel) / drag) - 1)).toBeLessThan(1e-7);
        const ballistic = emitterOf({ drag: 0, wind: [5, 0, 0], gravity: [0, -2, 0] });
        const birth = particleBirth(ballistic, 1, 2);
        const motion = particleMotion(ballistic, birth, 0, 2);
        [0, 1, 2].forEach((axis) =>
            expect(motion.position[axis]).toBeCloseTo(birth.position[axis]! + 2 * birth.velocity[axis]! + 2 * ballistic.gravity[axis]!, 12),
        );
    });
});

describe("ParticleEmitter emission", () => {
    it("launches inside the spread cone at the requested speeds", () => {
        const axis: Vector3 = [0, 0.6, 0.8];
        for (let index = 0; index < 200; index++) {
            const direction = emitterConeDirection(axis, 25, (index * 0.618) % 1, (index * 0.377) % 1);
            expect(Math.hypot(...direction)).toBeCloseTo(1, 12);
            const cosine = direction[0] * axis[0] + direction[1] * axis[1] + direction[2] * axis[2];
            expect(cosine).toBeGreaterThanOrEqual(Math.cos((25 * Math.PI) / 180) - 1e-12);
        }
        const settings = emitterOf({ speed: 4, speedVariation: 0.25 });
        for (let index = 0; index < 100; index++) {
            const speed = Math.hypot(...particleBirth(settings, 5, index).velocity);
            expect(speed).toBeGreaterThanOrEqual(3 - 1e-9);
            expect(speed).toBeLessThanOrEqual(5 + 1e-9);
        }
    });

    it("follows the node frame of an instance-bound emitter", () => {
        // Rotation by 90 degrees about z, then a translation by (10, 0, 0).
        const frame: EmitterFrame = [
            [0, -1, 0, 10],
            [1, 0, 0, 0],
            [0, 0, 1, 0],
        ];
        const settings = emitterOf({ instance: 3, position: [1, 0, 0], axis: [1, 0, 0], spreadAngle: 0 });
        const birth = particleBirth(settings, 0, 0, frame);
        expect(birth.position).toEqual([10, 1, 0]);
        const speed = Math.hypot(...birth.velocity);
        [0, 1, 0].forEach((component, axis) => expect(birth.velocity[axis]! / speed).toBeCloseTo(component, 12));
    });

    it("emits from mesh triangles in proportion to their area, on the surface", () => {
        const settings = emitterOf({ shape: "MeshSurface", instance: 0, seed: 4 });
        const cdf = surfaceCdf(kTriangles);
        expect(cdf).toEqual([2, 2.125]);
        expect(sampleSurfaceCdf(cdf, 0)).toBe(0);
        expect(sampleSurfaceCdf(cdf, 0.95)).toBe(1);
        const samples = 20000;
        let onSmall = 0;
        for (let index = 0; index < samples; index++) {
            const birth = particleBirth(settings, settings.seed, index, undefined, kTriangles, cdf);
            expect(birth.position[1]).toBeCloseTo(1, 12);
            if (birth.triangle === 1) {
                onSmall++;
                // Inside the small right triangle: x >= 3, z <= 0 and (x - 3) - z <= 0.5.
                expect(birth.position[0] - 3 - birth.position[2]).toBeLessThanOrEqual(0.5 + 1e-12);
            }
        }
        // Binomial share 0.125 / 2.125 = 0.0588 with standard deviation 0.0017 at 20000 samples: allow 4 sigma.
        expect(Math.abs(onSmall / samples - 0.125 / 2.125)).toBeLessThan(0.007);
    });
});
