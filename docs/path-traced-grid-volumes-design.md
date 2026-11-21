# Path-traced grid volumes: design note

Status: design accepted (go), batch 7 item 7-5. This note records how Falcor's PathTracer traces paths in web-falcor,
where heterogeneous media fit in, which estimators are used, and why the change stays local.

## 1. How the PathTracer traces a path today

The pass runs two kernels per frame (spp is fixed):

1. **GeneratePaths** (`Overrides/RenderPasses/PathTracer/GeneratePaths.cs.slang`) reads the V-buffer. Pixels whose
   camera ray hits no surface get the background (env map) written directly and are never traced.
2. **TracePass** (`Overrides/RenderPasses/PathTracer/TracePass.rt.slang`, a compute megakernel over `SceneRayQuery`).
   For each sample, `tracePath` calls `PathTracer::generatePath` (primary hit from the V-buffer), handles the primary
   hit, then loops `nextHit` until the path terminates. `nextHit` traces one surface ray and dispatches to
   `PathTracer::handleHit` (shading, emission with MIS, NEE through an `IVisibilityQuery`, BSDF sampling, bounce
   limits) or `PathTracer::handleMiss` (env map with MIS).

Grid volumes are not in the ray-query BVH, so a ray through a `GridVolume` just continues to the next surface: the
volume is invisible. The only participating media the PathTracer knows are homogeneous material interiors
(`HomogeneousVolumeSampler`, applied in `handleHit` as Beer-Lambert absorption between dielectric surfaces).

## 2. Where a medium goes

Every path segment is a ray from `path.origin` along `path.dir` to the next surface hit at distance `hitT` (or to
infinity on a miss). A heterogeneous medium acts **on that segment, between the surface query and the hit/miss
handler**:

- the segment is clipped to the volume's world bounds; if the clipped interval is empty nothing changes;
- free-flight sampling picks either a real collision at `t < hitT` (the path scatters inside the medium and the
  surface hit is discarded) or no collision (the surface hit or miss is handled as before);
- emission met along the tracked part of the segment is added to the path.

Three places need the hook:

| Segment | Where | Change |
|---|---|---|
| camera → primary hit | `TracePass::tracePath`, before the primary `handleHit` | track `[0, |posW − origin|]` |
| camera → nothing (primary miss) | `GeneratePaths` skips the background write when the camera ray meets the volume bounds; `TracePass::tracePath` traces those pixels | track `[0, ∞)`, then `handleMiss` |
| any later segment | `TracePass::nextHit`, after the surface query | track `[tMin, hitT]` |
| NEE shadow ray from a surface | `TracePass::VisibilityQuery` | surface visibility × volume visibility |
| NEE shadow ray from a volume vertex | the new scatter handler | surface visibility × ratio-tracked transmittance |

A volume scatter vertex is handled in TracePass (it needs `gPathTracer`'s light sampling and MIS): NEE to one light
sample with the phase function as the "BSDF", then phase-function sampling for the next direction. It updates the
same `PathState` fields `handleHit` does (`origin`, `dir`, `pdf`, `normal`, light-sampled flags, bounce counter), so a
later emissive hit or env miss evaluates its MIS weight against the phase pdf exactly as it does against a BSDF pdf.

## 3. Estimators

Medium model (per volume, `GridVolumeData`): extinction `σt(x) = densityScale · density(x)` per world unit, single
scattering albedo `albedo` (RGB), Henyey-Greenstein anisotropy `g`, emitted radiance `Le(x) = emissionScale ·
emission(x)` (emission mode Direct, the only mode the scene upload writes). Emission follows the radiative transfer
source term `σa · Le` with `σa = (1 − albedo) · σt` (as in pbrt-v4 and Mitsuba), so a purely scattering medium
does not glow and an emission grid without density is invisible.

- **Majorant.** A global majorant `σ̄ = densityScale · maxValue(densityGrid)` (the grid header's maximum).
  Stochastic trilinear lookups return a voxel value, so they never exceed it and the majorant is exact (no
  clamping, no bias). Per-brick majorants need the BC4 bricked grid, which is lossy; they are a later optimisation
  (see §6).
- **Free flight: delta tracking (Woodcock).** Step `t += −ln(1 − u) / σ̄` from the near bound; at each tentative
  collision, look up `σt` (stochastic trilinear, one voxel read) and accept a real collision with probability
  `σt / σ̄`. At a real collision the path scatters and its throughput is multiplied by `albedo` (absorption folded
  into the weight, as native `GridVolumeSampler::sampleDistance`). This is unbiased for the trilinear density
  field because the stochastic lookup is an unbiased estimate of it.
- **Emission: collision estimator.** At every tentative collision the path reaches (the real one included), add
  `thp · σa(x) · Le(x) / σ̄`. Tentative collisions reached form a point process of density `σ̄ · T(t)`, so the sum
  estimates `∫ T(t) σa Le dt` without waiting for an absorption event (lower variance than analog absorption
  emission). The emission grid is read with deterministic trilinear filtering in its own index space.
- **Shadow rays from volume vertices: ratio tracking.** `Tr = Π (1 − σt / σ̄)` over tentative collisions, with
  Russian roulette once `Tr < 0.1` (the same scheme as native `GridVolumeSampler`). The result multiplies the
  NEE contribution.
- **Shadow rays from surfaces: delta tracking.** `IVisibilityQuery::traceVisibilityRay` returns a boolean, so the
  volume part is a Bernoulli trial with success probability `T` (delta-tracking transmittance). Under a boolean
  interface this has the same variance as ratio tracking followed by Russian roulette, and it keeps
  `PathTracer.slang` untouched. Its random numbers come from a `TinyUniformSampleGenerator` seeded with one draw
  from the path's generator before `handleHit`.
- **Phase function.** Falcor's `HenyeyGreensteinPhaseFunction` (`Rendering/Volumes/PhaseFunction.slang`) for
  sampling and evaluation; directions follow its convention (both pointing away from the vertex).

All random numbers come from the path's own sample generator (`path.sg`, seeded by pixel, sample index and frame
seed), so a fixed seed gives the same image cold or after any number of frames, and fresh graphs repeat bit for bit.

## 4. Gating, defaults and identity

- A shader define `USE_GRID_VOLUMES` is set by the host only when the scene has a grid volume with a density grid
  and the new PathTracer property `useGridVolumes` (default true) is on. Without the define every added line is
  removed by the preprocessor, and the define list itself is unchanged, so **every PathTracer render of a scene
  without grid volumes compiles to the same kernels and stays bit-identical**. The existing PathTracer suites run
  unchanged.
- `useGridVolumes: false` restores the old behaviour (volumes invisible) for volume scenes.
- `getProperties` lists `useGridVolumes` only when it is false, so default configurations serialize exactly as
  native's PathTracer does.
- The delta-reflection / delta-transmission NRD trace variants are not changed.

## 5. Interaction with existing tests

No existing PathTracer test renders a scene with grid volumes (the smoke-scene tests use loaders, probes and the
MinimalPathTracer, which is untouched). Scenes without volumes cannot change (§4). The new suite
`PathTracedGridVolume.` covers: homogeneous-slab transmittance against Beer-Lambert, a two-step slab against the
analytic piecewise transmittance, surface NEE shadowing through the slab, emission of an absorbing slab against
`Le (1 − T)`, the off switch, bit identity of a volume-free scene with the property on and off, cold vs consecutive,
fresh-graph repeat, and atomic property rejection.

## 6. Cost and limits

- A segment that misses the volume bounds costs one ray/box test. A segment through the volume costs about
  `σ̄ · L + 1` tentative collisions, one NanoVDB voxel read each, plus a trilinear emission read (8 voxels) per
  collision when an emission grid is present. Shadow rays cost the same again. The global majorant is pessimistic
  in sparse grids (smoke plumes): per-brick majorants with DDA (as `GridVolumeSampler`'s local-majorant modes) would
  cut the collision count where the maximum density is local; that needs a lossless bricked grid and is left out.
- Only the scene's first grid volume is traced (as native `GridVolumeSampler`, "uses the first volume in the
  scene"). Several overlapping volumes would need summed densities.
- Emission mode Blackbody (temperature grids) is not rendered: the scene upload writes Direct for every volume and
  the shader reads the emission grid as radiance.
- Volume vertices count as diffuse bounces (`maxDiffuseBounces` / `maxSurfaceBounces` bound volume scattering);
  Russian roulette is not applied at volume vertices.
- Guide and NRD data are not written for volume vertices; RTXDI assumes a surface primary vertex, so grid volumes are
  switched off (with a warning) when RTXDI is on.
- Grid volumes inside dielectric interiors combine multiplicatively with the homogeneous interior absorption; the
  interior list is not consulted for the grid medium.

## 7. Decision

**Go.** The change is local: one new Slang module (`RenderPasses/PathTracer/PathTracedGridVolume.slang`), guarded
blocks in the two web overrides of TracePass and GeneratePaths, and one host property plus a define in
`PathTracer.ts`. `PathTracer.slang`, the material system and the scene upload are unchanged. Estimated effort: one
working day including tests; the risk is variance (noisy thin media at low spp), not correctness.

Licence: Original implementation under the project's licence. References: E. Woodcock et al. 1965 (delta
tracking); J. Novák, A. Selle, W. Jarosz, "Residual ratio tracking for estimating attenuation in participating
media", SIGGRAPH Asia 2014 (ratio tracking); J. Novák et al., "Monte Carlo methods for volumetric light transport
simulation", Eurographics STAR 2018 (collision estimators); Pharr, Jakob, Humphreys, *Physically Based Rendering*, 4th
ed., ch. 11 and 14 (emission source term, null-scattering path integral). No Shadertoy or NC source adapted.
