# GraphicSmokeFire

Hard-edged, scalloped, hand-drawn-looking smoke and fire in 3D depth (catalogue A06), as in the drawn effects of Arcane
(2021) or Puss in Boots: The Last Wish (2022). World-space puffs from an emitter-binding hook emitter are drawn as
procedural scalloped silhouettes with flat fills. They bulge towards the camera like spheres, so they cut each other and
are cut by the scene along curved, moving silhouettes. The nearest puff wins each pixel, which gives an opaque union of
drawn shapes rather than a soft additive glow. Drawings can hold "on twos".

**Reserved neighbours.** This pass has no comic glyph or burst shapes (G01) and no cel or toon lighting of any kind
(A01). The fill is flat colour by life, not shading, and the puff outline is part of the drawn shape, not a scene
outline pass.

Source: `packages/render-passes/src/Particles/GraphicSmokeFire.ts` (pass), `GraphicSmokeFireModel.ts` (settings and CPU
reference), `GraphicSmokeFire.cs.slang` (kernels). The puffs come from the emitter-binding hook (H08,
`ParticleEmitter.ts`). The default is a small box at the origin emitting 30 puffs per second that rise as a buoyant
plume.

## Inputs and outputs

| Name | Kind | Format | Meaning |
|---|---|---|---|
| `posW` | input, optional | RGBA32Float | Scene world position (hard depth test). Without it every puff is in front. |
| `color` | output | RGBA32Float | Premultiplied flat fill (rgb) and coverage (a); composite with DepthComposite `premultiplied`. |
| `depth` | output, optional | RGBA32Float | r = view depth of the winning puff's surface; 3.4e38 where there is none. |

## Model

A puff of life share `life = age / lifetime` is a sphere of world diameter
`lerp(sizeStart, sizeEnd, √life) · 2^(sizeVariation (2u − 1))`. Around its projected centre the silhouette has the
boundary radius

    B(θ) = R · (1 − scallop · (1 − |cos(n (θ − φ) / 2)|)),   φ = φ0 + spin · u · age

This gives n rounded lobes (n per puff in [`lobesMin`, `lobesMax`]) meeting in sharp inward cusps, which turn over time.
Coverage is hard with a one-pixel ramp, `saturate(B − d + 0.5)`. The surface depth bulges like a sphere impostor,
`z = depth − r_world √(1 − (d/B)²)`, and is tested against the scene depth.

**Fill:**

- an outline band of `outlineWidth` px inside the silhouette, in `outlineColour`;
- while `life < smokeStart`: a `coreColour` core inside `d/B < coreSize (1 − life/smokeStart)`, in a `bodyColour` body;
- `smokeColour` after that.

**Nearest puff wins.** The pass computes an order-independent argmin in two passes of one splat program. The first pass
takes the atomic min of the depth bits per pixel. The second takes the atomic min of the slot index among the puffs at
that depth, so ties go to the lower slot. Both steps run the same compiled code, so their depth bits agree. Resolve then
recomputes the winner's fill at each pixel.

**Hand-drawn timing.** With `drawingRate` > 0 the emitter and the puffs are evaluated at
`floor(time · drawingRate) / drawingRate`.

## Parameters

Emitter: the hook's parameters (`docs/particle-emitter-bindings.md`). The fire defaults are a box with half extent 0.15,
30 /s, speed 0.8, 15° cone, lifetime 1.6 s, upward acceleration 0.5, wind (0.2, 0, 0), drag 0.8 and turbulence 0.05.

| Property | Range | Default | Effect |
|---|---|---|---|
| `sizeStart`, `sizeEnd`, `sizeVariation` | [0, 100], [0, 100], [0, 4] | 0.15, 0.45, 0.3 | Puff diameter over life and spread. |
| `lobesMin`, `lobesMax` | [3, 16], min ≤ max | 5, 8 | Lobes per silhouette. |
| `scallop` | [0, 0.9] | 0.25 | Cusp depth (0 = round). |
| `spin` | [−20, 20] rad/s | 1.5 | Lobe turning rate. |
| `coreColour`, `bodyColour`, `smokeColour`, `outlineColour` | 3 × [0, 1] | yellow, orange, grey-violet, near black | Flat fills. |
| `coreSize`, `smokeStart` | [0, 1] | 0.6, 0.5 | Core size at birth; when fire turns into smoke. |
| `outlineWidth` | [0, 16] px | 2 | Outline band. |
| `drawingRate` | [0, 60] /s | 12 | Drawing hold (0 = continuous). |
| `opacity` | [0, 1] | 1 | Coverage scale. |
| `maxRadius`, `near` | [1, 256] px, [0.001, 10] | 64, 0.05 | Cost bound and near cut. |

Updates go through the shared `PropertyReader` and are applied atomically.

## Determinism

There is no history. The layer is a pure function of the settings (time and seeds included), the camera and posW, and
the nearest-puff choice does not depend on thread order. GPU tests check that:

- fresh graphs repeat bitwise;
- t after earlier times equals t rendered directly;
- times within one drawing give the same bits;
- cold equals consecutive under every cut method.

Identity: no particles or `opacity` 0 gives an empty layer that DepthComposite passes through bit for bit.

## Cost

Per slot:

- one hook evaluation thread;
- two splat threads, each covering the puff's square of side 2 `maxRadius` + 2 at most.

The resolve runs one thread per pixel. Memory: 8 bytes per pixel and 64 bytes per slot. Large near puffs are the
expensive case, and `maxRadius` bounds them. GPU time has not been measured yet.

## Limits

- The scene depth test is hard, as befits the graphic edge. There are no soft particles and no lighting.
- Puffs are opaque. Overlaps show the nearest puff, not a blend. Anti-aliasing is a one-pixel ramp on the silhouette
  only; the fill bands are hard.
- `maxRadius` clamps very near puffs, which then stop growing on screen.
- The shapes are procedural. There is no atlas, no flipbook artwork and no per-asset licence to track.

## Licence

Original implementation under the project's licence; procedural own-work shapes, no atlases, no Shadertoy or NC source
adapted. The three.js VFX projects (MIT) named in the catalogue were not used.
