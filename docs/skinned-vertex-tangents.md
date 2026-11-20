# Skinned and morphed vertex tangents

`Scene.animate` deforms skinned and morphed meshes on the CPU (`skinVertices`, `applyMorph` in
`packages/falcor/src/Scene/Animation/SceneAnimation.ts`) and uploads the result into the scene vertex buffer every
frame. Positions and normals were deformed, but the vertex tangent stayed in the bind pose. On an animated character
the shading frame (`ShadingData.frame`, G-buffer `tangentW`, anisotropic BSDFs, normal maps) therefore kept pointing
along the bind-pose surface, which is wrong wherever a bone turns and is no longer orthogonal to the deformed normal.
Both functions now deform the tangent too.

## Rule

For every vertex that has a tangent:

1. **Skinning** blends the tangent direction with the upper 3×3 of the skin matrices, with the same weights as the
   position and normal. Tangents are surface directions, so they transform with the matrix itself, as in Falcor's
   `Skinning.slang`. Native Falcor skins normals with the inverse transpose; the web `skinVertices` normal path uses
   the upper 3×3 itself, which is exact for rotations and uniform scale (what skeletons carry). This change leaves the
   normal path as it is.
   **Morphing** adds the weighted `tangent` deltas of the morph targets (glTF `TANGENT` targets: xyz only, they never
   change the handedness), when the targets carry them.
2. The deformed direction is made orthogonal to the deformed (normalised) normal by Gram–Schmidt and normalised
   (`deformTangent`). Native Falcor stores the blended direction as it is and lets the shading frame orthogonalise it
   per pixel; here the stored tangent is already a unit vector orthogonal to the stored normal, so consumers that
   read the vertex tangent directly (the surface-anchor hook, the G-buffer `tangentW`) see a proper frame.
3. The handedness `w` is kept. It is not flipped for mirroring deformations (negative determinant of the blended
   matrix): the normal path does not handle mirroring either, and Falcor's `Skinning.slang` keeps `w` too.
4. If less than `kMinTangentNormalSine` (1e-3, about 0.06°) of the direction is orthogonal to the normal, or the
   direction is zero, the tangent becomes `perpStark(normal)` with the same `w`. This is the tangent SceneBuilder
   invents for degenerate MikkTSpace corners, so the fallback is deterministic and matches build time. With a zero
   normal as well, the bind tangent is kept.

A vertex has a tangent when `w != 0` and xyz is not zero (`hasVertexTangent`). `StaticVertex` stores `w = 0` for an
invalid tangent, and meshes without texture coordinates keep all-zero tangents (`TangentSpaceMode` `"noTexCrds"`).
Such vertices are passed through unchanged, and the shader still invents its tangent from the normal as before.

Morphed and skinned meshes are morphed first and skinned second (glTF order), so the tangent is orthonormalised after
each step.

## Where the deltas come from

`MorphDesc.targets[i].tangent` is optional and is carried through SceneBuilder's vertex merge and de-indexing.
`GltfImporter` does not read `TANGENT` morph targets yet: by default SceneBuilder regenerates MikkTSpace tangents
(unless `UseOriginalTangentSpace`), and the asset's tangent deltas describe the asset's tangents, not the regenerated
ones. `SceneCache` does not store them either. Without deltas, the bind tangent is still re-orthonormalised against the
morphed normal, which is the first-order effect of a blend shape.

## Determinism and cost

Pure per-vertex float64 arithmetic on the CPU, no state, no randomness: fresh scenes give bitwise-equal vertex buffers
and G-buffers. The tangent is accumulated in scalars (the inlined `transformVector`) and costs one extra `float4`
per vertex, as the existing position and normal paths do. On a 50 000-vertex two-bone tube (Apple M1 Pro, Node 24;
the CPU part of the skinned branch of `Scene.animate`: `applyMorph`, `computeSkinMatrices`, `skinVertices` and
`packStaticVertices`; median of five processes, each the median of 30 frames): skinning 22.3 ms → 23.7 ms per frame
(+6 %), with one morph target applied first 28.9 ms → 33.2 ms (+15 %).

## Limits

- Skinned normals use the matrix, not its inverse transpose, so bones with non-uniform scale give skewed normals; the
  tangent is then orthogonalised against that normal.
- glTF `TANGENT` morph targets are not imported (see above).
- Mirroring skin matrices keep the bind handedness.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. The rule follows the glTF 2.0
skinning and morph-target specification and Falcor's `Skinning.slang` (tangent transformed with the skin matrix);
`perpStark` mirrors Falcor's `perp_stark`.
