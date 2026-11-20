/** Counter sampling must survive replay, stream changes and uint32 overflow. */
import { describe, expect, it } from "vitest";
import { seededHash, seededUniform, seededValueNoise1D } from "../src/Utils/Sampling/SeededNoise.js";

describe("seeded samples", () => {
    it("matches a BigInt modulo-2^32 arithmetic reference at overflow boundaries", () => {
        const mask = 0xffffffffn;
        const referencePermutation = (value: bigint): bigint => {
            const state = (value * 747796405n + 2891336453n) & mask;
            const word = (((state >> ((state >> 28n) + 4n)) ^ state) * 277803737n) & mask;
            return (word >> 22n) ^ word;
        };
        for (const seed of [0, 1, 0x7fffffff, 0xffffffff]) {
            for (const index of [0, 7, 0x80000000, 0xffffffff]) {
                const stream = 0xfffffffe;
                const reference = referencePermutation(
                    BigInt(seed) ^ referencePermutation(BigInt(index) ^ referencePermutation(BigInt(stream))),
                );
                expect(seededHash(seed, index, stream)).toBe(Number(reference));
            }
        }
    });

    it("is order-independent, keeps streams distinct and never returns one", () => {
        const forward = Array.from({ length: 128 }, (_, index) => seededUniform(17, index, 3));
        for (let index = 127; index >= 0; index--) {
            expect(seededUniform(17, index, 3)).toBe(forward[index]);
            expect(forward[index]).toBeGreaterThanOrEqual(0);
            expect(forward[index]).toBeLessThan(1);
        }
        expect(forward).not.toEqual(forward.map((_, index) => seededUniform(17, index, 4)));
    });

    it("is continuous across positive and negative lattice boundaries", () => {
        for (const boundary of [-9, -1, 0, 1, 8]) {
            const center = seededValueNoise1D(boundary, 7);
            expect(center).toBe(seededUniform(7, boundary >>> 0));
            expect(Math.abs(seededValueNoise1D(boundary - 0.0001, 7) - center)).toBeLessThan(1e-6);
            expect(Math.abs(seededValueNoise1D(boundary + 0.0001, 7) - center)).toBeLessThan(1e-6);
        }
    });

    it("rejects invalid seeds, counters and noise coordinates", () => {
        for (const value of [-1, 0.5, Infinity, NaN, 0x100000000]) {
            expect(() => seededHash(value, 0)).toThrow("seed");
            expect(() => seededHash(0, value)).toThrow("index");
        }
        expect(() => seededValueNoise1D(Infinity, 0)).toThrow("position");
        expect(() => seededValueNoise1D(1048577, 0)).toThrow("position");
    });
});
