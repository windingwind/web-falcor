# Stateless seeded controls

TypeScript exports `seededHash(seed, index, stream)`, `seededUniform(...)` and
`seededValueNoise1D(position, seed, stream)`. Slang callers import
`WebFalcor.SeededNoise` and use the same names. All integer inputs are
uint32. A stream is an independent control channel; a sample index can be a
presentation-frame index, emitter ID or other stable counter.

The PCG uint32 permutation is implemented with explicit wrapping arithmetic on
the CPU. Hashes and [0,1) uniforms match GPU bits exactly. Noise smoothly blends
lattice uniforms and accepts finite positions within +/-2^20; the host rounds
the position to float32 first. Interpolated CPU/GPU noise can differ by a few
ulps because GPU math may contract multiply/add. It is deterministic on the
same tested GPU stack, not a claim of bitwise floating-point portability across
all devices.

```ts
const flicker = seededValueNoise1D(presentationTime * 4, shotSeed, 2);
const eventChoice = seededHash(shotSeed, eventIndex, 3);
```

Use a fixed shot seed and stable stream IDs; do not derive them from wall time,
history-reset count or render order. The utilities have no global state, GPU
allocations, hidden timestep or effect implementation. They complement the
existing path-tracing `SampleGenerator`. All code is original under the project's
licence; the cited PCG paper is an algorithm reference, not copied source.

The module lives directly under `WebFalcor`: a local `WebFalcor/Utils` directory
would hide the native `Utils` import root used by other shader probes.
