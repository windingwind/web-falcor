# Face normals of degenerate triangles

Imported meshes can contain degenerate triangles: exactly collinear "filler" triangles at T-junctions (e.g. the
Kenney City Builder tiles) and zero-area triangles with coincident vertices. Their edge cross product
`cross(p1 - p0, p2 - p0)` is zero, and `normalize()` of a zero vector is NaN. A zero-area triangle is never
rasterized, but a collinear one can be: after projection and subpixel snapping its vertices are no longer exactly
collinear, so it covers a pixel centre now and then. Before this fix such pixels had a NaN `faceNormalW`, and
DeferredLighting's shadow-map mode offset the lookup position along it (`posW + n * bias`), which made the PCF
return NaN radiance.

## The guard

Every face normal built in `Scene.slang` (WebFalcor override) goes through one test, `isNormalizable(n)`: the squared
length `dot(n, n)` must be finite and at least `FLT_MIN` (2^-126, the smallest normal float32). That is the exact
condition under which `normalize(n)` yields a finite unit vector, so the guard catches only triangles without a
computable normal. Thin but valid triangles keep their (rounded) normal.

When the test fails, the face normal falls back to:

1. the interpolated shading normal, when it normalizes: it is what the material shades with, and it lies on the
   front side the face normal would have;
2. otherwise `+Z`, the default the glTF importer already gives vertices whose faces are all degenerate. A degenerate
   triangle has no orientation, so no axis is "right"; any finite unit vector keeps normal offsets finite.

| where | fallback normal |
|---|---|
| `Scene.computeVertexData` (V-buffer / hit reconstruction, ray tracing, DeferredLighting, GBufferRT, PathTracer) | barycentric-interpolated vertex normal |
| `Scene.getFaceNormalW(instance, triangle, shadingNormalW)` (raster: `Raster.slang`, GBufferRaster pulled path, HelloDXR) | the caller's interpolated normal |
| GBufferRaster derivative path (`cross(ddy(posW), ddx(posW))`, without vertex pulling) | the interpolated normal |
| `Scene.getFaceNormalW(instance, triangle)` (no interpolated normal at hand, e.g. WhittedRayTracer) | the triangle's mean vertex normal |
| `Scene.computeFaceNormalAndAreaW` (emissive triangles) | `+Z` (area 0, so the triangle emits no power) |

The same helpers (`isNormalizable`, `normalizeFaceNormal`, `getDegenerateFaceNormal`, `isAllFinite`) are free
functions in `Scene.slang`, available to every shader that imports the scene.

## Shadow-map lookups

As a second line of defence, DeferredLighting's `sampleShadowMap` and the visibility service's `visShadowMap`
(`Visibility.slangh`) return lit (1) when the light-space position is not finite. NaN coordinates pass the range test
(`any(uv < 0) || any(uv > 1)` is false for NaN), so without this check any NaN input would still reach the PCF. The
finiteness checks use the float bits (exponent all ones) rather than `isnan`/`isinf`, because WGSL lets
implementations assume finite floats and fold those away.

## Behaviour and cost

- Valid triangles: the same operations in the same order as before, so every output is bit-identical. The GPU suite
  `DegenerateFaceNormal.` prints hashes of every output with the degenerate pixels masked out; they match the
  run of the same test before the fix.
- Cost: one dot product and one branch per face normal; the fallback vertex fetch of `getFaceNormalW(instance,
  triangle)` runs only for degenerate triangles.
- Deterministic: no state; the fallback depends only on the triangle and the pixel.

## Limits

- The face normal of a degenerate pixel is a stand-in. Lighting there is finite and plausible (shaded with the
  shading normal), not "correct": the triangle has no surface.
- In the derivative path the cross product of the position derivatives of a collinear triangle can be tiny but not
  zero; it then normalizes to a finite but arbitrary unit vector rather than the fallback.
- Paths that only see ray hits are not changed: the software ray-triangle test rejects `|det| < 1e-9`, and hits go
  through `computeVertexData`. `DiffSceneQuery` (differentiable rendering) and the displaced-triangle intersection keep
  their upstream `normalize(cross(...))`.
- Importers: FBX and USD flat-normal generation give degenerate faces a zero vertex normal. The face normal then
  falls back to `+Z`, but the shading normal itself stays undefined; cleaning the asset (as the scene-import v1.5
  delivery does) is still the right fix for such data.
