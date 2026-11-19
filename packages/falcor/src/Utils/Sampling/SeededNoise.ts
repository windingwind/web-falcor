/**
 * Stateless seeded samples shared with WebFalcor/Utils/SeededNoise.slang.
 * These are counter-based utilities for authored animation and VFX controls;
 * they do not replace Falcor's path-tracing SampleGenerator or use Math.random.
 */

// PCG RXS-M-XS 32-bit permutation constants, as used for GPU hashing by
// Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020.
const kPcgMultiplier = 747796405;
const kPcgIncrement = 2891336453;
const kPcgOutputMultiplier = 277803737;
// Fixed bit positions in the PCG RXS-M-XS permutation.
const kPcgStateShift = 28;
const kPcgMinimumShift = 4;
const kPcgOutputShift = 22;
// Use the high 24 bits so conversion is exactly representable in shader float.
const kUniformDiscardBits = 8;
const kUnitFloatScale = 1 / 16777216;
const kUint32Max = 0xffffffff;
// Bound float32 lattice coordinates to retain useful fractional resolution and
// avoid undefined out-of-range float-to-int conversions in the shader.
const kMaxNoiseCoordinate = 1048576;

/** Deterministic uint32 sample addressed by seed, index and independent stream. */
export function seededHash(seed: number, index: number, stream = 0): number {
    validateUint32(seed, "seed");
    validateUint32(index, "index");
    validateUint32(stream, "stream");
    return pcgHash(seed ^ pcgHash(index ^ pcgHash(stream)));
}

/** Uniform sample in [0,1), bit-identical to the matching Slang function. */
export function seededUniform(seed: number, index: number, stream = 0): number {
    return (seededHash(seed, index, stream) >>> kUniformDiscardBits) * kUnitFloatScale;
}

/**
 * Smooth one-dimensional value noise in [0,1), suitable for authored time.
 * Position is rounded to float32 to match a shader parameter. CPU/GPU blends
 * may differ by a few ulps because shaders may contract floating-point math;
 * lattice hashes and integer positions are exact across both implementations.
 */
export function seededValueNoise1D(position: number, seed: number, stream = 0): number {
    if (!Number.isFinite(position) || Math.abs(position) > kMaxNoiseCoordinate) {
        throw new Error(`SeededNoise position must be finite and within +/-${kMaxNoiseCoordinate}`);
    }
    const rounded = Math.fround(position);
    const lattice = Math.floor(rounded);
    const fraction = rounded - lattice;
    const weight = fraction * fraction * (3 - 2 * fraction);
    const start = seededUniform(seed, lattice >>> 0, stream);
    const end = seededUniform(seed, (lattice + 1) >>> 0, stream);
    return start + (end - start) * weight;
}

/** Unsigned arithmetic must wrap after every multiply, as Slang uint does. */
function pcgHash(value: number): number {
    const state = (Math.imul(value, kPcgMultiplier) + kPcgIncrement) >>> 0;
    const shift = (state >>> kPcgStateShift) + kPcgMinimumShift;
    const word = Math.imul((state >>> shift) ^ state, kPcgOutputMultiplier) >>> 0;
    return ((word >>> kPcgOutputShift) ^ word) >>> 0;
}

/** Reject implicit coercion: a fractional seed would silently alias an integer. */
function validateUint32(value: number, name: string): void {
    if (!Number.isInteger(value) || value < 0 || value > kUint32Max) {
        throw new Error(`SeededNoise ${name} must be an unsigned 32-bit integer`);
    }
}
