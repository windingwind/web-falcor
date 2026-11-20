# Hair highlights

`HairHighlights` adds the anisotropic strand highlight of stylised hair to a lit image: the bright band that runs
across the strands and slides along them as the head or the camera turns. In anime this is the "angel ring" on the
hair; Guilty Gear Xrd and Dragon Ball FighterZ paint it as a shifted strand highlight. The pass only adds this specular
highlight. It does no diffuse, cel or toon shading.

## Model

The model is a two-lobe Kajiya–Kay strand highlight (Kajiya and Kay 1989), with the lobe shifts of Scheuermann,
"Hair Rendering and Shading" (GDC 2004). For each hair pixel, with N the shading normal, L the direction towards the
light, V the direction towards the camera and H = normalize(L + V):

1. The strand axis S is the G-buffer tangent T, orthogonalised against N. For materials whose
   `CharacterStyleBindings` `hairStrandAxis` is `Bitangent`, S is the bitangent cross(N, T) · w, where w is the
   tangent handedness.
2. Each lobe shifts the strand along the normal, S' = normalize(S + (lobe shift + material `hairShift`) · N), and
   evaluates sin(S', H)^exponent = sqrt(1 − (S'·H)²)^exponent. The term is 1 where S' is orthogonal to H, so the band
   crosses the strands. A positive shift moves the band towards +S, by atan(shift) in angle on a sphere.
3. In the `Painted` band mode, each lobe term is thresholded into a flat band with a smoothstep edge.
4. highlight = strength · terminator · (radiance · primaryIntensity · primary + radiance · secondaryIntensity ·
   secondaryTint · secondary · sparkle). The terminator is smoothstep(0, 0.2, N·L), so the band fades out before
   the shadow side instead of being cut off. The sparkle is 1 − sparkle · noise, where the noise is smooth seeded
   value noise across the strands. It is evaluated in texture-coordinate space (V for Tangent strands, U for
   Bitangent strands), so it stays attached to the surface.

`dst = color + highlight` on hair pixels. Every other pixel is copied unchanged.

## Inputs and output

| Port | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear HDR | The lit image |
| `normW`, `tangentW`, `posW` | GBufferRaster outputs | Shading normal, tangent (w = handedness, 0 = no tangent), world position (w = 0 on background) |
| `hair` | CharacterStyleMask `hair` | Alpha 1 on hair. r = strand axis, g = hair shift |
| `texC` (optional) | GBufferRaster `texC` | Coordinate for the sparkle noise. Without it the sparkle is off |
| `dst` | RGBA32Float | `color` plus the highlight. Alpha is `color` alpha |

The pass reads the hair data from the mask, so it needs no material table. The camera position comes from the scene
camera. Graph wiring: `GBufferRaster.vbuffer → CharacterStyleMask.vbuffer`, `CharacterStyleMask.hair → HairHighlights.hair`,
plus the G-buffer channels above.

## Parameters

| Property | Range | Default | Meaning |
|---|---|---|---|
| `strength` | 0–16 | 1 | Multiplier of the whole highlight. 0 is identity, bit for bit |
| `primaryShift` | −1 to 1 | 0.1 | Primary lobe shift along the normal, added to the material's `hairShift` |
| `primaryExponent` | 1–4096 | 80 | Primary sharpness |
| `primaryIntensity` | 0–16 | 0.6 | Primary lobe, in units of the light radiance |
| `secondaryShift` | −1 to 1 | −0.15 | Secondary lobe shift, opposite to the primary so the two bands separate |
| `secondaryExponent` | 1–4096 | 16 | Secondary sharpness (broader) |
| `secondaryIntensity` | 0–16 | 0.4 | Secondary lobe, in units of the light radiance |
| `secondaryTint` | 0–64 per component, linear | [0.8, 0.55, 0.35] | Hair colour picked up by the secondary lobe |
| `sparkle` | 0–1 | 0.5 | Share of the secondary lobe the strand noise can remove |
| `sparkleFrequency` | 1–4096 | 48 | Noise cells per texture unit across the strands |
| `seed` | integer 0 to 2³¹ − 1 | 0 | Seed of the strand noise |
| `bandMode` | `Continuous`, `Painted` | `Continuous` | Continuous Kajiya–Kay sheen, or flat painted bands |
| `bandThreshold` | 0–1 | 0.5 | Painted: lobe value at the band edge |
| `bandSoftness` | 0–1 | 0.05 | Painted: edge width in lobe-value units. 0 gives a hard edge |
| `lightSource` | `SceneKeyLight`, `Explicit` | `SceneKeyLight` | The scene's first active directional light (straight up without one), or `lightDirection` |
| `lightDirection` | non-zero 3-vector | [0, 1, 0] | Explicit: world direction towards the light, normalised on use |
| `lightColor` | 0–64 per component, linear | [1, 1, 1] | Light colour |
| `lightIntensity` | 0–65504 | 1 | Light radiance = `lightColor` · `lightIntensity` |

The light radiance comes from the properties, not from the scene light's intensity, so the highlight level stays an
art-directed value. Enums are read by name. An update is validated in full before it is applied, so an invalid value
throws and nothing changes. Unknown names are rejected.

## Continuity

The highlight is a smooth function of the G-buffer, the light and the camera. The terminator, the painted edge
(softness > 0) and the sparkle noise are smooth as well. The band therefore slides without popping when the camera
orbits or the character turns. The GPU tests show this. Under 1° camera orbit steps, the band moves 0.0118–0.0125 scene units
per step on a unit head. Under 2° head nods, its image centroid moves 0.25–0.30
px per step. A hard painted edge (`bandSoftness` 0) moves continuously, but each pixel switches on or off abruptly.

## Tangents

`tangentW` is the interpolated vertex tangent with its handedness, normalised per pixel. A missing tangent has
handedness 0, and the pass leaves those pixels unchanged. What a mesh carries depends on how it was built:

- Meshes built directly (`new Scene(...)`) keep the tangents they are given. Zero tangents mean no highlight.
- `SceneBuilder` imports run MikkTSpace whenever the mesh has texture coordinates. This covers glTF without
  `TANGENT`, and glTF with `TANGENT` unless `UseOriginalTangentSpace` is set. The tangent follows +U. The GPU tests
  check that MikkTSpace tangents on the test head give the same band as the authored ones (centroid offset 0.011 px).
- Through `SceneBuilder`, glTF, USD and FBX meshes without texture coordinates get zero tangents (`noTexCrds`), so
  they show no highlight. The GPU tests check that zero tangents arrive with handedness 0 and the pixels pass through.
- Limit (from the importer code, not checked on the GPU): assimp-imported meshes (OBJ and similar) without tangents
  are always marked `generate`, even without texture coordinates. MikkTSpace then has no UV gradient to follow, and
  degenerate results become `perp_stark(normal)`. That direction is stable but arbitrary, so such hair shows a
  highlight along an arbitrary axis. Give hair meshes texture coordinates that run along the strands.
- Limit (from the importer code): `GltfImporter.importFromBytes` and `importFromUrl` build the scene directly,
  without the `SceneBuilder` tangent pass. glTF `TANGENT` data is kept as authored. Without it, every vertex gets the
  placeholder tangent (1, 0, 0, +1) in object space, so the band follows the object's X axis instead of the strands.
  Load hair through `SceneBuilder` (scene scripts), or author tangents.

## Determinism and cost

There is no history, no time input and no randomness apart from the seeded noise, which is a hash of the texture
coordinate and the seed. Fresh graphs repeat bit for bit. Cost: one full-screen dispatch with five or six texture
reads per pixel. Pixels that are not hair exit after four reads. The pass has not been timed separately.

## Limits

- The pass works in screen space on the visible surface only. Hair seen through transparent layers is not covered.
- The highlight assumes one key light. Other lights do not add bands.
- The strand direction is only as good as the mesh's UV layout. Hair cards painted top to bottom need
  `hairStrandAxis: "Bitangent"`.

Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. The formula follows
Kajiya and Kay (SIGGRAPH 1989) and Scheuermann (GDC 2004); no code from three.js or any other implementation was
used. The noise hash is "lowbias32" by Chris Wellons (hash-prospector, public domain).
