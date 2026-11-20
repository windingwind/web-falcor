# Caustics

`Caustics` adds the light that glass and water focus onto diffuse surfaces below them. It is a lighting effect, not a
stylisation: photons from the scene's directional light are traced from compute with inline ray queries. They refract
through `StandardMaterial` surfaces with `specularTransmission` > 0 and through the analytic `WaterSurface` waves, and
are gathered in a world-space caustic map. A screen-space composite then adds the map's irradiance × albedo / π on the
receiving pixels. Direct light is not in the map, so place the pass after lighting (which provides the shadows of the
refractors) and before `WaterSurface` and tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear | Lit scene colour |
| `posW` | RGBA32Float | Scene world position from GBufferRaster; `w = 0` where there is no geometry |
| `albedo` | RGBA | Diffuse albedo in rgb (GBufferRaster `diffuseOpacity`) |
| `dst` | RGBA32Float | `color` plus the caustic radiance; alpha = `color` alpha |
| `causticMap` (optional) | RGBA32Float, resolution² | Caustic irradiance per map cell (rgb), a = 1. Texel (i, j) is the i-th cell along the plane tangent and the j-th along the bitangent (y up: +x and −z) |
| `irradiance` (optional) | RGBA32Float | Caustic irradiance looked up per pixel (rgb); 0 outside receivers |

| Property | Range / default | Meaning |
|---|---|---|
| strength | 0–1000 / 1 | Multiplies the added radiance; 0 = bypass (`dst` = `color` bit for bit) |
| upAxis | 3-vector in [−1, 1], non-zero / [0, 1, 0] | Normal of the receiver plane; planar axes are WaterSurface's basis for it |
| center | 3-vector / [0, 0, 0] | A point of the receiver plane and the centre of the receiver rectangle |
| extent | 2 × (0.001–1e6) / [10, 10] | Edge lengths of the receiver rectangle along the tangent and bitangent |
| receiverRange | 2 × (0–1e6) / [0.1, 0.1] | Distances below and above the plane within which surfaces receive |
| emissionMargin | 0–4 / 0.25 | Photons are aimed at the rectangle grown by this fraction of the extent on each side |
| lightIndex | −1–1023 / −1 | Index into the scene's active lights; −1 = the first directional or distant light |
| photonGrid | 1–2047 / 1024 | Photons per side (photonGrid² per frame) |
| resolution | 1–2048 / 512 | Map cells per side |
| maxSpecularEvents | 1–16 / 8 | Most refractions or total internal reflections per photon |
| jitter | 0–1 / 1 | Share of an emission tile the H09 seeded jitter spans; 0 = tile centres |
| seed | uint32 / 0 | H09 seed of the jitter |
| time | ±1e6 s / 0 | Explicit time of the water waves (`setTime(seconds)` does the same) |
| waterEnabled | bool / false | Photons also refract through the water described by `water` |
| water | WaterSurface record / WaterSurface defaults | The WaterSurface properties of that water (`WaterSurface.getProperties()`); its `time` is replaced by `time` |

```ts
const water = new WaterSurface(device, new Properties({ height: 0.6, windSpeed: 3, seed: 7 }));
const caustics = new Caustics(device, new Properties({ center: [0, 0, 0], extent: [8, 8], waterEnabled: true, water: water.getProperties().toJSON() }));
graph.addPass(caustics, "Caustics");
graph.addEdge("Lighting.color", "Caustics.color");
graph.addEdge("GBuffer.posW", "Caustics.posW");
graph.addEdge("GBuffer.diffuseOpacity", "Caustics.albedo");
graph.addEdge("Caustics.dst", "Water.color");
// Per frame of a clip, one clock for both passes:
water.setTime(frameIndex / 24);
caustics.setTime(frameIndex / 24);
```

**Emission.** The receiver rectangle lies in the plane through `center` perpendicular to `upAxis`. The emission grid
tiles it, grown by `emissionMargin`, into photonGrid × photonGrid tiles. The photon of tile (c, r) is aimed at the tile
centre moved by `jitter` × (u − ½) of a tile per axis, u = `seededUniform(seed, r × photonGrid + c, axis)`. It starts
far enough before that point along the light direction to lie outside the scene bounds and above the water's crests.
Each photon carries the flux E cos θ A_tile through its tile; E is the light's intensity (Falcor's directional-light
irradiance) and θ the angle between the light and `upAxis`.

**Tracing.** A photon is a closest-hit ray through the scene's software BVH (`SceneRayQuery`, as LidarScan), compared
with the analytic water plane (WaterSurface's fixed-point intersection with the Gerstner height at `time`):
- water first: Snell refraction at the Gerstner normal (air → `water.ior`); the photon keeps 1 − F (exact unpolarised
  Fresnel). Below the water its path is absorbed by `water.absorption` (Beer–Lambert), except inside glass;
- a StandardMaterial with `specularTransmission` > 0: Snell refraction at the interpolated vertex normal, against air or
  against the water when the photon is under it. The photon keeps 1 − F; entering also keeps `specularTransmission`
  × `transmission`. Leaving applies `volumeAbsorption` over the path inside. Total internal reflection reflects;
- any other surface ends the photon. If it refracted at least once and the hit lies in the receiver slab, its throughput
  (clamped to [0, 1]) is added to the map cell under the hit.
A photon is dropped when it leaves the scene, hits a non-triangle primitive or needs more than `maxSpecularEvents`.
The interface formulas are GlassOptics' (`refractDirection`, `fresnelDielectric`), the ones GlassRefraction uses.

**Map.** The counters are 32-bit fixed point, 1024 counts per unit of throughput (`kFluxFixedPointScale`). At most
2047² < 2²² photons × 2¹⁰ counts cannot overflow a cell. Integer atomics make the sum independent of thread order.
The resolve gives E_cell = counts × E cos θ A_tile / (A_cell × 1024): irradiance on a receiver parallel to the plane.
A flat glass sheet under an oblique light gives E cos θ × (1 − F_in)(1 − F_out) on every cell of its patch.

**Composite.** A pixel whose posW lies in the receiver slab (planar position inside the rectangle, height within
`receiverRange`) looks the map up bilinearly between cell centres, clamped at the edge. It gets `color + strength ×
albedo × E / π`, the Lambertian radiance with DeferredLighting's normalisation. Pixels without geometry, outside the
slab or with zero irradiance, and every pixel at strength 0, copy `color` bit for bit.

**Determinism and cost.** The pass keeps no state. The map is rebuilt every frame from the scene, the light and the
properties, `time` included; seeds come only from H09. Cold, consecutive and fresh-graph renders are bit-identical.
Per frame it runs three dispatches: photonGrid² photon threads with up to maxSpecularEvents + 1 BVH ray queries each,
one thread per map cell, and one per pixel. It owns a counter buffer of 12 × resolution² bytes (3 MB at the default
512²), and a resolution² RGBA32Float map when `causticMap` is not connected. On vp11 (NVIDIA Ampere, 48 GB), one
compiled frame of 1024² photons through a water plane into 256² cells over a one-quad scene took 24 ms wall clock,
including a map readback (logged by `Caustics.waterWavesFocusAtPredictedCells`). BVH depth, refractor coverage and
bounce count scale it in real scenes.

**Limits.**
- One planar map: surfaces stacked above each other inside the receiver slab share cells. Keep `receiverRange` tight
  around the floor; refractors inside the slab would receive their own caustics.
- Irradiance is per unit of planar area: exact on receivers parallel to the plane, not on walls.
- Directional and distant lights only (a distant light's angular size does not soften the caustics); point and spot
  lights give no photons.
- Refraction caustics only: the Fresnel-reflected share is dropped, so there are no reflection caustics.
- Glass uses the interpolated vertex normal and the constant transmission colour: normal maps and transmission textures
  are ignored. Rough glass refracts as smooth glass.
- Water: no ripples input, no horizontal Gerstner displacement (as WaterSurface), photons enter it from above only.
- Photon noise: with jitter and few photons per cell the map is noisy; there is no filtering beyond the bilinear lookup.
- The composite adds caustic light on top of `color`; the shadow of the refractor comes from the lighting pass.

Original implementation under the project's licence; no Shadertoy or NC source adapted. References: photon tracing and
density estimation after H. W. Jensen, "Realistic Image Synthesis Using Photon Mapping" (2001); interface optics after
Pharr, Jakob and Humphreys, "Physically Based Rendering", 4th ed. (2023), sections 9.3 and 11.1 (via GlassOptics.ts);
Gerstner waves as in WaterSurface (Finch, GPU Gems, 2004, ch. 1).
