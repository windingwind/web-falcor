# SkinnedInvertedHull

Character outlines drawn with the inverted-hull method, as in Jet Set Radio, Guilty Gear Xrd and Dragon Ball
FighterZ.

## Purpose

The pass draws the character meshes a second time. Front faces are culled, every vertex is pushed out along its
normal, and the shell is painted in the outline colour. Where the back faces of this shell lie in front of the scene
depth, they form the silhouette line. Where one selected part overlaps another, they also form an inner contour line.
The shell is built from the scene's current vertex buffer, and `Scene.animate` writes skinned and morphed meshes into
that buffer. So the outline follows the pose without a skinning step of its own.

Scope: the hull, its distance/FOV width compensation and the per-material width mask. It is not a general screen-space
line-width field (D01 LineWidthField is reserved). It does no depth or normal edge detection and no line boiling (D02
is reserved).

## Inputs and output

| Port | Format | Meaning |
|---|---|---|
| `color` (in) | any; RGBA32Float keeps the copy bit exact | Linear colour the outlines are drawn over |
| `depth` (in) | D32Float (GBufferRaster `depth`) | Scene depth; the shell draws only in front of it |
| `dst` (out) | RGBA32Float | `color`, with the shell drawn as (outline colour, 1) |

All inputs must have the size of `dst`.

## Parameters

| Property | Range | Default | Meaning |
|---|---|---|---|
| `bindings` | H05 bindings object | none | Per-material `outlineWidth` multiplier (0 = no outline) and `outlineColor`, see `docs/character-style-bindings.md` |
| `unboundMaterials` | `None`, `Outline` | `None` | Whether materials no binding selects get a shell (multiplier 1, black) |
| `width` | 0–64 px | 2 | Base outline width in pixels |
| `compensation` | `ScreenSpace`, `WorldSpace`, `Blend` | `ScreenSpace` | How the width follows distance and zoom |
| `compensationBlend` | 0–1 | 0.5 | `Blend` exponent: 1 = ScreenSpace, 0 = WorldSpace |
| `referenceDistance` | 0.001–10000 | 3 | View depth at which WorldSpace lines are `width` pixels wide |
| `referenceFovY` | 1–170 degrees | 45 | Vertical FOV at which WorldSpace lines are `width` pixels wide |
| `maxWorldOffset` | 0–10000 world units | 0.1 | Upper bound of the shell offset |
| `depthBias` | 0–0.05 | 0.002 | Relative push of the shell along the view rays (0.002 = 0.2 % of the distance) |
| `useAlphaTest` | bool | true | Cut-out materials keep their holes in the shell |

Width per vertex, at view depth z along the camera forward axis:

```
Pz     = 2 tan(fovY / 2) / viewportHeight                 world size of one pixel per unit depth
Pref   = referenceDistance · 2 tan(referenceFovY / 2) / viewportHeight
offset = min(width · multiplier · Pref · (z · Pz / Pref)^c, maxWorldOffset)
```

Here c is 1 for ScreenSpace, 0 for WorldSpace and `compensationBlend` for Blend. ScreenSpace keeps the line `width`
pixels wide at every distance and zoom, including a dolly zoom. WorldSpace keeps the world width it has at the
reference: the line gets thinner with distance and thicker when the camera zooms in. Graph scripts set the same object
as for CharacterStyleMask:

```js
{ bindings: { materials: [
      { material: "skin", match: "NameContains", part: "Body", outlineWidth: 1 },
      { material: "Face", match: "NameContains", part: "Face", outlineWidth: 0.5 },
      { material: "Eye", match: "NameContains", part: "Eye", outlineWidth: 0 } ] },
  width: 2.5, compensation: "ScreenSpace" }
```

## Behaviour and determinism

The pass copies `color` into `dst` and copies the scene depth into its own depth buffer. It then draws every scene mesh
once, with front faces culled and a Less + write depth test. The vertices of materials without a shell, or with
multiplier 0, are placed behind the near plane, so their triangles are clipped away. The depth bias moves each shell
vertex along its view ray. This changes its depth but not its screen position, so the line width stays the same while
the shell loses depth ties with the surface it surrounds. Where shells overlap, the nearest one wins, whatever the
draw order.

If no material gets a shell with a non-zero multiplier, or `width` or `maxWorldOffset` is 0, nothing is drawn and
`dst` equals `color` bit for bit. There is no randomness and no history. The only state is the uploaded material
tables, which are rebuilt when the bindings, the scene or `unboundMaterials` change. A binding selector that matches no
scene material throws at execution, before anything is written.

## Cost

There is one raster pass over all scene meshes. Vertex work covers every mesh, and only the shells of selected
materials are rasterised. It also does a full-frame colour copy and a depth copy, plus one D32 texture
(4 bytes per pixel) and two small per-material tables. GPU timings have not been measured yet.

## Limits

- Hard edges need smooth normals. Split normals open gaps in the shell, as in every inverted-hull renderer.
- Mirrored instances (negative-determinant transforms) flip the winding and would show the near side of the shell. The
  web scene does not flag them.
- Only perspective cameras are supported, since the web camera is perspective only. The width uses the vertical FOV
  and assumes square pixels.
- The shell covers geometry that lies only slightly behind (within the shell width and the depth bias). That is how the
  inner contours appear, and it also gives thick lines where parts touch.
- Curves and SDF grids get no shell; only triangle meshes are drawn.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. References for ideas only, no
code taken: the three-vrm MToon outline (MIT) and the Babylon.js outline renderer (Apache-2.0).
