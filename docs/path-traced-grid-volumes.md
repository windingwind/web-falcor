# Path-traced grid volumes (PathTracer)

**Purpose.** The PathTracer renders the scene's first `GridVolume` as a participating medium: smoke, fog and fire
volumes absorb and scatter light, cast soft shadows on surfaces and glow where they carry an emission grid. Native
Falcor's PathTracer ignores grid volumes; this is a web addition. Design and estimators:
[path-traced-grid-volumes-design.md](path-traced-grid-volumes-design.md).

```python
volume = GridVolume('smoke')
volume.loadGrid(GridVolume.GridSlot.Density, 'smoke.vdb', 'density')
volume.densityScale = 0.5          # extinction per world unit per unit density
volume.albedo = float3(0.9)        # single-scattering albedo
volume.anisotropy = 0.3            # Henyey-Greenstein g
sceneBuilder.addGridVolume(volume)
# The PathTracer traces it by default; PathTracer({'useGridVolumes': False}) restores the old (invisible) behaviour.
```

**Inputs / outputs.** None new: the PathTracer's `vbuffer` input and `color` output (and its guide outputs) as
before. The medium comes from the scene (`GridVolumeData`: placement transform, bounds, `densityScale`, `albedo`,
`anisotropy`, `emissionScale`, density and emission grids).

**Parameters.**

| Property | Type | Default | Meaning |
|---|---|---|---|
| `useGridVolumes` | bool | `true` | Trace the scene's first grid volume. Serialized only when `false`. |

The medium is traced only when the scene has a grid volume with a density grid, the scene's render settings keep
`useGridVolumes` on, the property is on, and RTXDI is off. Otherwise no define is added and the kernels are exactly
the ones built before this feature (a GPU test pins a volume-free render to a hash recorded on the previous engine).

**What is rendered.**
- Extinction `σt = densityScale · density` (stochastic trilinear lookups), free flights by delta tracking with the
  majorant `densityScale · maxValue`.
- Scattering at real collisions with throughput × `albedo`; NEE to one light sample with MIS against the phase pdf
  (ratio-tracked transmittance on the shadow ray), then Henyey-Greenstein sampling of the next direction. Volume
  vertices use the diffuse bounce budget (`maxDiffuseBounces`, `maxSurfaceBounces`).
- NEE from surfaces is shadowed by the medium (delta-tracked visibility).
- Emission (mode Direct): `Le = emissionScale · emission`, with the source term `(1 − albedo) · σt · Le`, gathered
  by a collision estimator. A purely scattering medium does not glow.
- Camera rays through the medium over empty background are traced too (GeneratePaths leaves them to TracePass).

**Colour and setup (fire).** Native `GridVolume` has no emission colour: in mode Direct the emission grid is a
scalar radiance (`emissionScale · emission`, grey). The medium's colour comes from `albedo` in two opposite ways:
emission is weighted by `1 − albedo` per channel (absorption emits), while light scattered in the medium is weighted by
`albedo`. An albedo such as `(0, 0.4, 0.75)` therefore makes the emission orange but every scattered light cyan, and in
a scene with bright lights inside or near the volume (e.g. emissive flame meshes in a fire pit) the cyan in-scattering
wins. For fire use a near-zero albedo (fire hardly scatters): `albedo = float3(0)` gives grey emission `Le (1 − T)`
and blocks what lies behind; a warm tint needs `albedo` low in red and still small overall (e.g. `(0, 0.1, 0.25)`),
and emissive meshes inside the medium should be removed or dimmed so the volume is the light. Blackbody colour from
`emissionTemperature` is not rendered (see Limits).

**Determinism.** All random numbers come from the path's sample generator (pixel, sample index, frame seed). With a
fixed seed a frame is bit-identical cold or after earlier frames, and across fresh scenes and graphs. No wall clock,
no accumulated state.

**Cost.** One ray/box test per path segment that misses the volume. A segment through the volume costs about
`σ̄ · L + 1` NanoVDB voxel reads (`σ̄` the global majorant, `L` the clipped length), plus an 8-voxel trilinear emission
read per tentative collision when an emission grid is present; each NEE shadow ray costs the same again. Sparse,
peaky grids pay for the global majorant (many null collisions).

**Limits.**
- Only the first grid volume is traced (as native `GridVolumeSampler`); a warning names the rest.
- Emission mode Blackbody is not rendered (the scene upload writes Direct; temperature grids are read as radiance).
- No per-brick majorants (the BC4 bricked grid is lossy); no Russian roulette at volume vertices.
- Guide and NRD data are not written at volume vertices; with RTXDI on, volumes are not traced (warning).
- Grid media inside dielectric interiors combine with the homogeneous interior absorption; the interior list does not
  know the grid medium.
- Thin media at low spp are noisy (binary visibility for surface NEE); accumulate frames for clean images.

Licence: Original implementation under the project's licence; no Shadertoy or NC source adapted. References: Woodcock
et al. 1965 (delta tracking); Novák, Selle, Jarosz 2014 (ratio tracking); Novák et al., Eurographics STAR 2018
(collision estimators); Pharr, Jakob, Humphreys, *Physically Based Rendering* 4th ed. (emission source term). Falcor's
`HenyeyGreensteinPhaseFunction` and grid lookups (BSD-3, NVIDIA) are used unmodified.
