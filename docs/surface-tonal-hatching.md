# SurfaceTonalHatching

D04: inked hatching whose stroke density follows the lighting tone and whose strokes are attached to the surface.

## Purpose

Inked cross-hatching as in Spider-Man: Into the Spider-Verse (2018), Across the Spider-Verse (2023) and Teenage
Mutant Ninja Turtles: Mutant Mayhem (2023): darker areas get more and crossed strokes, and the strokes belong to the
body, so they stay on a moving, skinned character and do not swim in screen space when the camera orbits. This is
different from screen-space hatching textures, which stay on the screen while the surface moves under them.

The pass reads the lit colour (for the tone) and the V-buffer (for the surface). Per pixel it decodes the hit with the
H06 hook (`evalSurfaceFrameFromHit` in `SurfaceAnchors/SurfaceFrame.slang`) and evaluates a procedural tonal art map
at the surface's texture coordinate.

Scope: tone-driven hatching only. It is not a general line-width field (D01 LineWidthField is reserved), it has no
boiling or time-jittered lines (D02 SurfaceBoilingLines is reserved), and it keeps no persistent stroke objects (D06
PersistentSurfaceStrokes is reserved). It adds no per-material bindings.

## How it works

1. **Surface.** The V-buffer texel is decoded into its H06 surface frame at the current pose. Background, hits that
   are not triangle meshes, degenerate triangles and degenerate UVs (meshes without UVs) pass the colour through.
2. **Tone.** Luminance (Rec. 709) of `color`, times 2^`exposure`, through `toneCurve`, then `contrast` around 0.5.
   Darkness = 1 − tone.
3. **Tonal art map** (`TonalArtMap.ts` / `.slang`, after Praun et al. 2001). Strokes are rows of a stripe lattice in
   rotated UV: for a direction at angle θ (degrees in UV space), t = dot(uv, (−sin θ, cos θ)) runs across the strokes
   and s = dot(uv, (cos θ, sin θ)) along them; row j of octave o lies at t = (j + offset) / 2^o.
   - Nesting: each row has a fixed rank, the van der Corput radical inverse of (j mod 8). A level inks the rows whose
     rank is below its fraction, and fractions grow with the level, so a darker level always inks a superset of a
     lighter one. This keeps density changes coherent: when the tone darkens, strokes are added and none move.
     Low ranks are spread evenly, so sparse levels stay evenly spaced.
   - Levels: level 0 is paper. Primary rows (at `angle`) fill up over the first half of the levels (ceil((N − 1)/2));
     cross rows (at `crossAngle`) start at level 2 and are complete at the darkest level. For the default N = 6 the
     primary fractions are 1/3, 2/3, 1, 1, 1 and the cross fractions 0, 1/4, 1/2, 3/4, 1.
   - The two levels bracketing darkness × (N − 1) are blended linearly. Primary and cross ink are combined as a union,
     1 − (1 − p)(1 − c).
4. **Screen-constant strokes.** Directions come from the UV coordinate itself, not from the H06 tangent: on skinned and
   morphed meshes that tangent is the per-triangle UV gradient and jumps between triangles, while the UV map is
   continuous across them. The stroke frequency is chosen per pixel and per direction from the UV footprint: the
   texture coordinate of the neighbouring V-buffer pixels (left/right, up/down), read through the same frame
   evaluation, gives the change of t per pixel. Per axis the shorter of the forward and backward difference is taken,
   and only neighbours on the same geometry instance with usable UVs count, so a UV seam or silhouette on one side does
   not inflate it. The continuous octave log2(1 / (strokeSpacing × |∇t|)) is split into the two integer octaves around
   it and their ink is blended by its fractional part: when the camera approaches, the strokes spread until the next
   octave's in-between rows have faded in, with no pop. At an integer octave full-level rows are `strokeSpacing`
   pixels apart; in between they are up to twice as far (coarse octave) or half as far (fine octave). Strokes are
   `lineWidth` pixels wide, box-filtered over one pixel across the stroke.
5. **Irregularity** (WebFalcor SeededNoise, `seed`): per row a small offset across the stroke (up to 0.2 rows) and a
   phase along it; each row is cut into 10-row segments that end in a gap of up to 3 rows and have a width reduced by
   up to 35 %, all scaled by `irregularity`. At irregularity 0 the pattern is regular and the seed has no effect.
6. **Composite.** base = lerp(color, paperColor, paperMix); hatched = lerp(base, inkColor, ink);
   dst = lerp(color, hatched, strength); alpha = color alpha.

## Inputs and outputs

| Port | Format | Meaning |
|---|---|---|
| `color` (in) | any float RGBA | Linear lit colour (path-traced beauty, DeferredLighting `color`, ...) |
| `vbuffer` (in) | RGBA32Uint (GBufferRaster / VBufferRaster `vbuffer`) | Hits of the same frame and size |
| `dst` (out) | RGBA32Float | Hatched colour; alpha = colour alpha |
| `inkMask` (out, optional) | RGBA32Float | (ink, darkness, primary octave, 1) on hatched pixels; 0 elsewhere |

All connected textures must have the same size. Without a scene the colour is copied unchanged.

## Parameters

| Property | Range | Default | Meaning |
|---|---|---|---|
| `strength` | 0–1 | 1 | 0 is the identity (dst = color bit for bit) |
| `toneCurve` | `Linear`, `Reinhard`, `Srgb` | `Srgb` | Luminance to tone: clamp, x/(1 + x), or the sRGB encoding of the clamped value |
| `exposure` | −16–16 EV | 0 | Scales the luminance by 2^exposure before the curve |
| `contrast` | 0–4 | 1 | Contrast around tone 0.5 |
| `levelCount` | 2–8 (integer) | 6 | Tone levels including blank paper |
| `angle` | −360–360° | 45 | Primary stroke direction in UV space (counter-clockwise from +u) |
| `crossAngle` | −360–360° | −45 | Cross-hatching direction in UV space |
| `strokeSpacing` | 2–64 px | 6 | Screen distance between neighbouring rows of a full level (at an integer octave) |
| `lineWidth` | 1–16 px, ≤ `strokeSpacing` | 1.5 | Stroke width on screen |
| `irregularity` | 0–1 | 0.5 | Row offsets, segment gaps and width variation |
| `seed` | 0–2^32 − 1 (integer) | 0 | Seed of the irregularity |
| `inkColor` | three numbers in 0–65504 (linear RGB) | [0.02, 0.02, 0.03] | Stroke colour |
| `paperColor` | three numbers in 0–65504 (linear RGB) | [1, 0.97, 0.9] | Paper colour |
| `paperMix` | 0–1 | 0 | How much of the lit colour is replaced by the paper colour (0 = strokes over the render) |

```js
{ toneCurve: "Srgb", exposure: 0, levelCount: 6, angle: 30, crossAngle: -60,
  strokeSpacing: 6, lineWidth: 1.5, irregularity: 0.5, seed: 12, inkColor: [0.02, 0.02, 0.05] }
```

An update is validated as a whole through the shared `PropertyReader`: an invalid value, an unknown name or a
`lineWidth` above `strokeSpacing` throws and keeps the previous state. `lineWidth` ≤ `strokeSpacing` is what the
kernel's row search needs: it visits the nearest row and two on each side, which covers strokes up to one spacing wide
even at the fine end of an octave blend, where rows are half the spacing apart.

## CPU reference

`TonalArtMap.ts` mirrors the shader: `hatchingDarkness`, `tamLevelFractions`, `hatchRowRank`, `selectUvDifference`,
`hatchingInk` (one pixel, given its UV, footprint and darkness), `tamLevelInk` (one level alone),
`tamLevelCoverage` (a level's mean ink at an integer octave) and `tamLevelNominalCoverage` (the regular-row
expectation). It runs in float64 and uses the same seeded hashes, so it predicts the shader to float32 rounding.

## Determinism and cost

No history, no time input, no wall clock: the output is a pure function of the colour, the V-buffer, the scene's
current pose and the properties. Fresh graphs repeat bit for bit, and a given seed repeats bit for bit. Per pixel the
kernel evaluates five H06 surface frames (the pixel and its four neighbours) and, per direction and octave (up to
2 × 2), five rows with three seeded hashes each. GPU timings have not been measured yet.

## Limits

- Strokes follow the UV map: UV distortion bends and stretches them, and UV seams cut them. Meshes without UVs (and
  degenerate UV triangles) are not hatched; there is no world-space fallback, because world-space strokes would swim
  on skinned meshes.
- The footprint comes from neighbouring pixels. Pixels with no usable neighbour on either axis (isolated single-pixel
  slivers of an instance) are passed through; on one-pixel-wide strips only one axis contributes.
- Octave blending keeps the full-level coverage within about ±10 % of nominal across zoom (CPU test), not exactly
  constant, and a strongly foreshortened surface shows the across-stroke footprint only.
- The footprint and thus the octave weights change with the view, so under strong zoom or foreshortening changes
  strokes fade between octaves; they still never move along the surface.
- Above octave 16 (2^16 rows per UV unit) the octave is clamped; at UVs far from [0, 1] the float32 row coordinate
  loses precision.
- Mirrored instances follow `IsWorldFrontFaceCW`, which the web scene does not set (as in H06).

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. The tonal art map follows the
idea of Praun, Hoppe, Webb and Finkelstein, "Real-Time Hatching" (SIGGRAPH 2001); the strokes are generated
procedurally, no texture is used. nkihrk/HatchingShader (MIT) was an idea reference only; no code was taken. The
seeded hashing is the project's SeededNoise (PCG, Jarzynski and Olano 2020).
