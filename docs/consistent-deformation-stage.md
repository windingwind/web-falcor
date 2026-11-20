# ConsistentDeformationStage: one procedural vertex deformation for raster, shadows, motion and the BVH

A `DeformationStage` installs a procedural world-space vertex deformation on a `Scene`. Every consumer of the scene
geometry sees the same deformed triangles: the raster G-buffer passes, shadow-map rendering, motion vectors, the
software-RT BVH (and with it every ray-traced pass and the ray-traced shadow mode), and the emissive light collection.
The stage carries the deformation of the current and of the previous frame, so motion vectors come from explicit
previous and current deformed positions, not from whatever the previous `animate()` call happened to leave behind.

The first member of the deformation family is `BendDeformation`, the bend of Barr, "Global and local deformations of
solid primitives" (SIGGRAPH 1984), with a pivot, a bend direction, an up side, a bent length, an angle and an optional
lateral band with a smooth falloff. `WorldBend` (N03, `feat/world-bend`) builds the Inception-style city fold on it.

## Design

### Where the deformation runs

The engine already has one path that deforms geometry per frame and keeps every consumer consistent: CPU skinning in
`Scene.animate`. Skinned meshes are posed on the CPU, written to the shared vertex buffer in world space with an
identity world matrix, their previous pose goes to `prevVertices` (the geometry instance's dynamic flag makes the raster
vertex shader and `getPrevPosW` read it), and the software-RT BVH is refit over the same world-space positions. The
stage reuses exactly this path:

1. `Scene.animate(time)` poses each mesh as before (node matrix, morph, vertex cache, skin) and transforms the posed
   vertices to world space.
2. If the current or the previous deformation moves any vertex of the mesh, the mesh is written deformed: current
   deformed vertices to `vertices`, previous deformed positions to `prevVertices`, identity world and previous world
   matrices, dynamic flag set, deformed positions into the BVH refit input and the light collection.
3. Meshes no vertex of which moves keep the untouched engine path (object-space vertices, node matrix), so the parts of
   a city outside the bend region stay bit-identical, and a stage whose deformations are both identity (angle 0) leaves
   the scene exactly as without a stage.

The formula is evaluated once per vertex, in float64, and rounded to float32 once. The GPU never re-evaluates it: the
raster passes, the shadow map, `prevVertices` and the BVH all read the same rounded numbers, which is what makes them
consistent bit for bit. CPU tests evaluate the same exported functions. A vertex-shader implementation was rejected:
it would need edits in every raster program (G-buffer, V-buffer, shadow map, subset raster), it could not reach the
CPU-built BVH, and it would need a second implementation of the formula in Slang that has to agree with the CPU one.

### Previous frame

`DeformationStage.create(current, previous)` holds both deformations. The previous position of a deformed vertex is
`previous.deformPoint(previousBase)`, where `previousBase` is the undeformed world position of the vertex in the
previous frame: for static meshes the current base position (so the motion is fully determined by the two explicit
deformations), for meshes that animate by themselves (skin, morph, caches, animated nodes) the base pose of the previous
`animate()` call (the engine's own previous-frame convention). At a camera cut pass the same deformation as current and
previous (`DeformationStage.create(d)`): zero deformation motion. A mesh that the previous deformation moved but the
current one does not is still written deformed in that frame, so its motion vectors stay exact.

### Normals and tangents

Each deformation provides its Jacobian `J`. Tangents become `J t` (normalised, handedness kept), normals the cofactor
`cof(J) n = n.x (c1 x c2) + n.y (c2 x c0) + n.z (c0 x c1)` (columns `c`), normalised: the inverse transpose up to the
positive factor `det J`, without a division. Vertices a deformation does not move keep their normal and tangent.

### Bend formula

Let `s, h, w` be the coordinates of `p - pivot` along the direction `D`, the up side `U` (orthogonalised against `D`)
and `A = D x U`. With `L` the bent length, `k = angle / L` the curvature, `sc = clamp(s, s0, L)` (`s0 = 0` for one
side, `-L` for `Symmetric`) and `phi = k sc`:

```
along  = sc sinc(phi) - h sin(phi) + (s - sc) cos(phi)
height = sc versinc(phi) + h cos(phi) + (s - sc) sin(phi)      sinc = sin(x)/x, versinc = (1 - cos x)/x
bent   = pivot + along D + height U + w A
```

Points with `s <= 0` (one side) keep their position bit for bit; the region `0 < s < L` is rolled onto a cylinder of
radius `L / angle` whose axis runs along `A`; beyond `L` the geometry continues rigidly rotated by the angle. Positions
and tangent directions are continuous at both region boundaries; on the plane `h = 0` the map is C1, elsewhere lengths
along `D` scale by `1 - h k` inside the region and by 1 outside (Barr's bend), so slanted normals turn slightly there. With `region = Band`, the bent position is blended with the original by
`g(|w|)`: 1 inside `bandHalfWidth`, a smoothstep to 0 over `bandFalloff`. The Jacobian of the blend includes the term
`(bent - p) * grad g`.

## API

```ts
import { BendDeformation, BendSide, DeformationStage, float3 } from "@web-falcor/falcor";

const bendAt = (angle: number) =>
    BendDeformation.create({ pivot: new float3(0, 0, -4), direction: new float3(0, 0, -1), up: new float3(0, 1, 0), angle, bendLength: 6 });
scene.setDeformationStage(DeformationStage.create(bendAt(0.5 * Math.PI), bendAt(0.48 * Math.PI)));
scene.animate(time); // the stage takes effect here, like every other geometry update
```

| item | meaning |
|---|---|
| `BendDeformation.create(desc)` | validated, immutable bend; `pivot`, `direction` (non-zero), `up` (not parallel to `direction`), `angle` in [-2 pi, 2 pi] radians (0 = identity), `bendLength` in (0, 1e6], `side` (`Positive` default, `Symmetric`), `region` (`Unbounded` default, `Band`), `bandHalfWidth` and `bandFalloff` in [0, 1e6] |
| `DeformationStage.create(current, previous = current)` | the deformations of the current and the previous frame |
| `Scene.setDeformationStage(stage \| null)` | installs the stage; the geometry changes at the next `animate()` |
| `deformVertex(deformation, vertex)` / `deformedPosition(deformation, p)` | the CPU evaluation the scene uses (for tests and tools) |

## Determinism and cost

No hidden state: the output depends on the base geometry, the two deformations and, for self-animating meshes, the
previous `animate()` pose. A fresh scene given the same stage renders bitwise like one that went through other
deformations first.

Once a stage has been installed, `animate()` poses every mesh each call (the scene becomes animated if it was static,
`hasAnimation()` turns true): O(vertices) float64 work, a vertex-buffer upload of the deformed meshes and a BVH refit
over all triangles (rebuild when the refit degrades). The formula alone takes about 0.6 s per million moved vertices
(float64 bend with Jacobian, Node 24 on an Apple M-series laptop); the GPU passes run unchanged shaders at unchanged
cost. This is CPU work proportional to the scene size; it suits
synthetic and medium scenes, and is the main cost limit for multi-million-triangle scenes. Removing the stage
(`null`) renders the undeformed scene but keeps the per-frame path.

## Limits

- Triangle meshes only. Scenes with displaced meshes are rejected when the stage is installed (the animated BVH path
  does not carry the displaced-mesh AABB tree); curves, SDF grids and grid volumes are not deformed.
- Deformation runs inside `animate()`: with `setIsAnimated(false)` the geometry stays as it was last posed.
- The bend is valid while points stay on the near side of the bend axis (`h < L / angle` for positive angles); beyond
  it the geometry folds through itself, as Barr's bend does.
- Mirroring node transforms (negative determinant) are baked into world space for deformed meshes; their software-RT
  winding flag then follows the world-space triangle, like skinned meshes.
- Light-space bounds of the shadow map follow the deformed scene bounds (taken from the BVH root), so a strong fold
  can enlarge the cascades.

Original implementation under the project's licence; no Shadertoy or NC source adapted. Reference: A. H. Barr, "Global
and local deformations of solid primitives", SIGGRAPH 1984 (bend formula only).

Tests: `npm test --workspace=@web-falcor/falcor -- consistent-deformation` (formula, Jacobian, validation; 13 tests) and
the GPU suite `ConsistentDeformation.` in `tests/gpu/suites/consistent-deformation.gpu.test.ts` (7 tests on a synthetic
folded city, `deformation-helpers.ts`): vertex and previous-position bytes equal the CPU formula; raster G-buffer, shadow
map and shadow-mapped lighting, the ray-traced G-buffer and ray-traced shadows equal the same city with the fold baked
into static meshes, bit for bit; motion vectors equal the projected previous/current deformed positions (max error
2e-7 UV); an identity stage and a removed stage render bit for bit like no stage; cold vs consecutive is bitwise.
