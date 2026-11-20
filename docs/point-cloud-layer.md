# Point cloud layer

`PointCloudLayer` renders the scene as a cloud of world-space points instead of triangles: the look of Radiohead's
"House of Cards" video (2008) and of point-cloud title sequences. The points are seeded samples of the scene's triangle
surfaces, drawn as depth-tested splats, with an optional time-driven fragmentation that lets a share of them drift away.
It is a stylised rendering of the surface, not a sensor model: it does not claim to simulate a lidar scan (`LidarScan`
does that).

| Output | Format | Meaning |
|---|---|---|
| `color` | RGBA32Float | rgb = colour of the visible point, a = 1 where a point covers the pixel, 0 elsewhere |
| `depth` | R32Float | View depth of the visible point (distance along the camera's forward axis); `kNoPointDepth` (largest float32) elsewhere |
| `pointId` | R32Uint, optional | 1 + index of the visible point; 0 = background |

There are no texture inputs; the pass reads the scene. `color` + `depth` follow DepthComposite's layer convention
(premultiplied colour, posW-style depth), so the cloud composites over or into a triangle render:

```ts
const cloud = new PointCloudLayer(device, new Properties({ density: 2000, pixelSize: 2, colorSource: "Shaded",
    fragmentation: 0.05, fragmentShare: 0.3, fragmentFrequency: 1.5, seed: 7 }));
graph.addPass(cloud, "Cloud");
graph.addEdge("Cloud.color", "Composite.layer");
graph.addEdge("Cloud.depth", "Composite.layerDepth");
cloud.setTime(shotTime); // per frame: the drift is a function of this explicit time
```

| Property | Range / default | Meaning |
|---|---|---|
| density | 0–1e6 / 400 | Points per square world unit of triangle surface |
| maxPoints | 1–4 000 000 / 1 000 000 | Point budget: above it the density is lowered so the expected count equals the budget |
| seed | uint32 / 0 | Seed of the sampling and of the drift |
| sizeMode | Pixels, World / Pixels | Splat width in pixels, or in world units (falls off with depth) |
| pixelSize | 0.5–64 / 2 | Splat width in pixels (Pixels) |
| worldSize | 1e-6–1000 / 0.02 | Splat width in world units (World); the pixel width is capped at 64 |
| shape | Square, Disc / Square | Screen-aligned square, or its inscribed disc |
| colorSource | Albedo, Shaded / Albedo | Material diffuse albedo, or unshadowed direct light + emission (below) |
| fragmentation | 0–1000 / 0 | Peak drift per axis in world units; 0 = every point stays on the surface |
| fragmentShare | 0–1 / 1 | Share of the points that drift |
| fragmentFrequency | 0–10 / 1 | Lattice values of the drift noise per second (0 = a frozen scatter) |
| time | ±1e5 / 0 | Drift evaluation time in seconds (`setTime`) |

Enums are given by name. Invalid updates are rejected as a whole and leave the previous settings in place; unknown names
are rejected.

**Sampling.** Once per scene, density, seed and point budget, from the build-time geometry
(`Scene.getTriangleMeshSources()`: bind pose, build transform). Mesh instance i gets `floor(d · A_i + u_i)` points, A_i
its world-space area, d the (budgeted) density and u_i a seeded uniform, so the expected count is exactly d · A_i. Each
point picks a triangle with probability proportional to its area and a uniform position in it by the square-root
mapping of Osada et al. (2002). Every number of instance i comes from its own seed `seededHash(seed, i)`, so changing
one instance does not move the points of another. A point is stored as an anchor (instance, triangle, barycentrics)
and evaluated every frame on the current vertex buffer and world matrix: the cloud follows rigid animation and the
CPU-skinned vertices that `Scene.animate` writes into the vertex buffer, without resampling or popping.

**Point IDs.** `pointId = 1 + point index`, the index in the anchor list, which is ordered by instance and then by the
point's index within the instance. IDs depend only on the geometry, density, seed and maxPoints, not on the camera, the
time or the frame. The pass exposes the anchors (`sampling`) and the evaluated points (`points`, below) for consumers that
map an ID back to its instance and surface position.

**Point buffer.** `points` (a structured buffer, overwritten every frame) holds one 32-byte record per point, in ID order:

| Offset | Field | Meaning |
|---|---|---|
| 0 | float x, y, z | World position, drift included |
| 12 | uint id | 1 + point index |
| 16 | float r, g, b | Linear colour |
| 28 | uint flags | bit 0 = drawn (cleared where the material's alpha test discards the point) |

**Splats.** One instanced, screen-aligned quad per point (six vertices, no vertex buffer). Pixels: `pixelSize` wide at
any distance. World: `worldSize / (z · 2 tan(fovY / 2) / H)` pixels, exactly the projection of a fronto-parallel square of
side `worldSize` at view depth z. The corners move in clip space with z and w untouched, so all fragments of a splat
have its point's depth; the hardware depth test (less, write) keeps the nearest point per pixel, and at equal depth the
lower ID (drawn first). Points behind the near plane and alpha-tested points are not drawn. A square of integer width
w covers exactly w × w pixels.

**Colour.** Albedo: the material's diffuse reflection albedo at the point (texture level 0) — the base colour of
non-metallic materials, as GBufferRaster's `diffuseOpacity`. Shaded: emission plus, for every analytic light, the
material BSDF times the light's radiance, without shadows and without env lighting — what DeferredLighting gives with
`shadowMode: "None"` and `envLighting: false`, evaluated at the point and seen from the camera.

**Fragmentation.** A point drifts when `seededUniform(seed, index, 8) < fragmentShare`, by
`fragmentation · (2 · noise_a(time · fragmentFrequency + phase) − 1)` on each axis a, with `noise_a` the H09 cubic value
noise of the point's own seed (streams 0, 1, 2) and a per-point phase in [0, 1). The drift is bounded by `fragmentation`,
smooth in time, and a closed-form function of the explicit time: there is no simulation state.

**Determinism.** No history, no wall clock, no atomics: one compute thread per point writing only its record, and a
depth-tested draw whose ties resolve by primitive order. A frame is a pure function of the settings (time and seed
included), the scene geometry and the camera; fresh graphs and repeated executions give the same bits, and an explicit
time renders the same cold or after any other times, so there is nothing to reset at camera cuts. Density 0, a budget
that rounds every instance to 0, or a scene without triangles gives the empty layer (rgb 0, alpha 0, far depth, ID 0).

**Cost.** Sampling runs on the CPU only when the scene, density, seed or budget changes: linear in triangles plus
points · log(triangles per instance), roughly a second for a million points (not measured on the gallery stack). Per
frame: one compute thread per point (a vertex fetch, a material lookup, and one BSDF evaluation per analytic light when
Shaded) and one six-vertex instance per point; the fill cost is the splat area times the overdraw. Memory: 16 bytes
(anchor) + 32 bytes (record) per point, 48 MB at the default budget, plus a D32 depth buffer the size of the frame.

**Limits.** Triangle meshes only (curves, SDF grids and grid volumes get no points; displaced meshes are sampled on their
base triangles). Counts and the area weighting come from the bind pose: a mesh scaled or stretched by animation keeps
its point count. No lighting between points and no shadows in Shaded. Splats are flat-coloured (no per-splat shading,
no soft edges or blending), sub-pixel World splats may cover no pixel centre, and one cloud per pass (no per-instance
selection). Geometry edits through `Scene.setMeshVertices` are not resampled.

**Licence.** Original implementation under the project's licence; no Shadertoy or NC source adapted, and no film or
music-video point-cloud data reused (the scene's own geometry is sampled). References: R. Osada, T. Funkhouser,
B. Chazelle and D. Dobkin, "Shape Distributions", ACM TOG 21(4), 2002 (uniform triangle sampling); the PCG hash and value
noise of `SeededNoise` (Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020).
