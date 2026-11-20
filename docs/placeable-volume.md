# Placeable volume (smoke and fire)

`PlaceableVolume` places a volume of smoke or fire in the scene and ray-marches it per pixel over the lit colour,
depth-tested against the scene. It gives the raster and stylised pipelines local volumetric smoke (catalogue V04
LocalSmokeSimulation) and fire (V03 VolumetricFire): a campfire, a smoking chimney, an exhaust plume. Unlike
`FroxelFog`'s analytic box / sphere media, it marches an explicit voxel field, which can be

- **Procedural**: built on the GPU every frame from a seed and the explicit `time` (a smoke puff or a flame cone);
- **Field**: voxels set from script or test with `setField()` (`VolumeField`, below);
- **GridVolume**: the density (and emission) grid of a scene `GridVolume`, e.g. an imported VDB, placed where the
  scene put it, including a node transform (`sceneBuilder.addGridVolume(volume, nodeID)`, see
  [grid-volume-transform.md](grid-volume-transform.md)).

Place it after lighting and before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear HDR | Lit colour to composite over |
| `posW` | RGBA32Float | World position from GBufferRaster; `w = 0` where there is no geometry |
| `dst` | RGBA32Float | `color · T + L`; alpha = `color` alpha |

| Property | Range / default | Meaning |
|---|---|---|
| source | Procedural, Field, GridVolume / Procedural | Where the voxels come from |
| medium | Smoke, Fire / Smoke | Smoke scatters only; fire also emits from its temperature |
| gridVolume | integer ≥ 0 / 0 | Scene GridVolume index (GridVolume source) |
| center | ±1e4 m / (0, 0.5, 0) | Box centre (Procedural, Field) |
| size | 0.001–1e4 m / (1, 1, 1) | Box edge lengths (Procedural, Field) |
| rotation | ±360° / (0, 0, 0) | Euler XYZ in degrees, as a pyscene `Transform.rotationEulerDeg`; the field's +y is the box's up |
| resolution | 8–128 / 48 | Procedural field voxels per edge |
| densityScale | 0–1000 / 4 | Extinction per metre at density 1 (times a GridVolume's own densityScale) |
| albedo | [0, 1]³ / 0.9 | Single-scattering albedo |
| anisotropy | −0.95–0.95 / 0.2 | Henyey–Greenstein g (positive = forward scattering) |
| lightType | Directional, Point / Directional | The one light the volume scatters |
| lightDirection | non-zero vector / (0.4, −1, 0.3) | Direction the directional light travels |
| lightPosition | ±1e4 m / (0, 3, 0) | Point light position |
| lightIntensity | [0, 1e6]³ / 3 | Irradiance (directional) or intensity, divided by distance² (point) |
| ambient | [0, 1e6]³ / 0.05 | Isotropic ambient radiance, scattered with the albedo, unshadowed |
| emissionStrength | 0–1e4 / 8 | Scales the fire ramp (Fire only) |
| steps | 4–512 / 64 | Primary march samples per pixel |
| shadowSteps | 0–128 / 16 | Self-shadow samples towards the light per primary sample; 0 = no self-shadowing |
| noiseFrequency | 0.5–64 / 4 | Procedural noise cells per box edge |
| riseSpeed | 0–100 / 0.3 | Procedural upward drift in noise cells per second |
| seed | 0–2³²−1 / 1 | Procedural noise seed |
| time | 0–1e6 s / 0 | Explicit frame time; the only source of animation |

```ts
const fire = new PlaceableVolume(device, new Properties({ medium: "Fire", center: [2, 0.4, -1], size: [0.6, 0.8, 0.6] }));
graph.addPass(fire, "Fire");
graph.addEdge("Lighting.color", "Fire.color");
graph.addEdge("GBuffer.posW", "Fire.posW");
graph.addEdge("Fire.dst", "ToneMapper.src");
// Per frame, for a clip: fire.setProperties(new Properties({ time: frameIndex / fps }));
```

**Placement.** A Procedural or Field volume fills the box `translate(center) · rotate(rotation) · scale(size)` applied
to the cube [−0.5, 0.5]³; the field's unit cube is that cube shifted by +0.5. A GridVolume volume uses the grid's
index → world map composed with the volume transform, over the grid's index bounding box.

**Field layout (`VolumeField`).** `width × height × depth` voxels (each ≤ 256), x fastest:
`index = x + width (y + height z)`. `density` (≥ 0) and optional `temperature` ([0, 1]) per voxel. Voxel (x, y, z)
covers `[x, x + 1) / width` etc. of the unit cube; the shader interpolates trilinearly between voxel centres and
clamps at the faces. A GridVolume is converted once per grid (a sequence frame is a new grid): densities are the grid
values; an emission grid, times `emissionScale` and clamped to [0, 1], becomes the temperature.

**Procedural media.** Seeded value-noise fBm (four octaves, the H09 lattice hash) in a domain advected upwards by
`riseSpeed · time`, so the pattern rises through a fixed envelope:

- *Smoke*: a soft puff, `density = (1 − smoothstep(0.3, 1, r)) · smoothstep(0.35, 0.7, fbm)`, r the distance from the
  box centre in half-extents.
- *Fire*: a cone standing on the box's bottom face, base radius 0.8 half-extents tapering to the top; the noise
  displaces the radius and modulates the temperature, `temperature = core · (1 − height) · (0.4 + 1.2 fbm)`, and a thin
  soot density (0.15 · core) darkens what lies behind the flame.

**Shading.** Between the camera (or the box face) and the scene surface from `posW`, `steps` midpoint samples each
add, with `σt = density · densityScale` and `σs = σt · albedo`,
`S = σs · (HG(cos θ, g) · E_light · T_shadow + ambient) + emissionStrength · ramp(temperature)` (ramp for fire only),
integrated over the step as `L += T · S · (1 − e^(−σt dt)) / σt` (S · dt where σt = 0), then `T *= e^(−σt dt)`
(Beer–Lambert). `T_shadow` marches `shadowSteps` samples towards the light inside the box. The fire ramp is piecewise
linear through black, deep red, orange, yellow and pale white (`kFireRamp`), authored after the colour sequence of a
blackbody from about 800 K to 2000 K with brightness rising steeply with temperature; it is not a measured spectrum.

**Depth.** Geometry in front of the volume hides it completely (bit-identical colour); a surface inside the box ends
the march there.

**Determinism.** No jitter, no history, no wall clock: a frame depends only on its properties, inputs, camera and (for
GridVolume) the scene's grid, so it is bit-identical across fresh graphs and cold vs consecutive renders. With
`densityScale` 0 and no emission the output is the input colour bit for bit (also where the ray misses the box).

**Cost.** Per pixel whose ray crosses the box: `steps` trilinear samples (eight texel loads each), plus
`steps · shadowSteps` shadow samples where the density is non-zero (64 · 16 = 1024 at the defaults; set shadowSteps
to 0 for unshadowed, much cheaper smoke). Pixels that miss the box cost one slab test. The procedural field costs one
fBm (32 lattice hashes) per voxel per frame: 110 592 voxels at resolution 48. The field texture is RGBA32Float (16 B
per voxel: 1.7 MiB at 48³, 32 MiB at 128³).

**Limits.** One light; the scene does not shadow the volume and the volume does not shadow the scene or receive
scene GI. The march has a fixed sample count, so a very thin, dense layer can alias (raise `steps`). Grid volumes larger
than 256 voxels on an axis are rejected (TODO: resample). Volumes on animated nodes are rejected by the engine.
Several volumes need several passes in a chain (each composites over the previous).

The path tracer does not render grid volumes: Falcor's PathTracer has no heterogeneous-volume sampling (its trace pass
treats `HitType::Volume` as a miss), so this pass is the way to see smoke and fire in the raster pipelines; the
engine fix only makes placed grids correct for the consumers that exist (GridVolumeSampler, SceneDebugger).

Licence: Original implementation under the project's licence; no Shadertoy or NC source adapted. Single scattering,
the Henyey–Greenstein phase function and the energy-conserving step integration follow the standard textbook
formulation (Pharr, Jakob and Humphreys, *Physically Based Rendering*, 4th ed., ch. 11; Hillaire, "Physically Based and
Unified Volumetric Rendering in Frostbite", SIGGRAPH 2015 course). The value noise uses the H09 seeded hash
(Jarzynski and Olano, JCGT 2020).
