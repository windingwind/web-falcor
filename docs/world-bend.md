# WorldBend: the city folds up into a wall

`WorldBend` folds the world like the Paris street in Inception (2010) or the bending buildings of Doctor Strange
(2016): the street ahead of a pivot rolls up onto a cylinder and continues as a wall, or over the viewer's head for
angles beyond 90 degrees. It is a real vertex deformation, not a screen-space warp: the preset installs a
`BendDeformation` on the scene's ConsistentDeformationStage (`docs/consistent-deformation-stage.md`), so occlusion under
camera motion, shadow maps, ray-traced passes and motion vectors all follow the folded city.

`WorldBend` is a scene preset, not a render-graph pass: geometry changes belong to the scene update before the graph
runs, so the raster passes, the shadow map and the BVH of one frame see the same fold.

```ts
import { CurveInterpolation, Properties, ScalarCurve } from "@web-falcor/falcor";
import { WorldBend } from "@web-falcor/render-passes";

const fold = new WorldBend(new Properties({ pivot: [0, 0, -4], direction: [0, 0, -1], up: [0, 1, 0], bendLength: 12 }));
fold.setAngleCurve(new ScalarCurve([{ time: 0, value: 0 }, { time: 4, value: 150 }], CurveInterpolation.CubicHermite));
// Per frame, with explicit shot time (H01 ShotTimeline): the previous frame's time drives the motion vectors.
fold.applyTo(scene, frame.sourceTime, previousSourceTime); // at a cut: applyTo(scene, time)
scene.animate(frame.sourceTime);
graph.execute(renderContext);
```

## Parameters

| property | default | range | meaning |
|---|---|---|---|
| `angleDeg` | 90 | [-360, 360] | fold angle over the bent region; 0 = flat (bit-identical to no preset), negative folds down |
| `bendLength` | 10 | (0, 1e6] | length of the bent region along `direction`; cylinder radius = bendLength / angle |
| `pivot` | [0, 0, 0] | components in [-1e6, 1e6] | where the fold starts |
| `direction` | [0, 0, -1] | non-zero | direction in which the street runs into the fold |
| `up` | [0, 1, 0] | not parallel to `direction` | side the street folds towards |
| `side` | `Positive` | `Positive`, `Symmetric` | fold only ahead of the pivot, or both ways (a valley) |
| `region` | `Unbounded` | `Unbounded`, `Band` | fold the whole width, or a band across the direction |
| `bandHalfWidth` | 5 | [0, 1e6] | `Band`: half width of the fully folded band |
| `bandFalloff` | 2 | [0, 1e6] | `Band`: smoothstep fade beyond the band (0 tears the mesh at the band edge) |

`setAngleCurve(curve | null)` animates `angleDeg` with an authored `ScalarCurve` (degrees over seconds); values beyond
[-360, 360] throw when sampled. `setProperties` validates the whole update (including the direction/up frame) before
assigning anything and rejects unknown names; enums are read by name.

Inputs: the scene's triangle meshes. Outputs: none of its own; every pass renders the folded scene.

## Determinism

No wall clock and no accumulated state: the geometry of a frame depends on the preset, `time` and `previousTime` only
(plus the scene's own animation). A fresh scene at time t renders bitwise like one that played up to t.

## Cost

CPU: about 0.6 s per million folded vertices per `animate()` for the formula (Node 24, Apple M-series), plus the vertex
upload and a BVH refit over all triangles. GPU: unchanged shaders and cost. Suited to synthetic and medium scenes; for
multi-million-triangle scenes the CPU refit dominates.

## Limits

- Geometry must be tessellated along the fold direction: a long quad spanning the bent region only bends at its
  vertices (straight chords). Real city scenes are usually fine; large ground planes need subdivision.
- Points beyond the fold axis (height above the street > radius for positive angles) fold through themselves; keep
  `bendLength / angle` above the tallest building inside the region.
- Triangle meshes only (curves, SDF grids, volumes stay put); scenes with displaced meshes are rejected.
- The shadow-map cascades fit the folded scene bounds, so a strong fold can enlarge them.

Original implementation under the project's licence; no Shadertoy or NC source adapted. The films are visual targets
only; no film assets or proprietary implementations were used. Bend formula: A. H. Barr, "Global and local
deformations of solid primitives", SIGGRAPH 1984.

Tests: `npm test --workspace=@web-falcor/render-passes -- world-bend` (properties, atomic updates, explicit time) and the
GPU suite `WorldBend.` in `tests/gpu/suites/world-bend.gpu.test.ts`.
