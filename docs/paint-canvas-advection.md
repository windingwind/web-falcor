# PaintCanvasAdvection

Paint on glass, after Aleksandr Petrov's films (e.g. *My Love*, 2006) and *Loving Vincent* (2017). There, one layer of
wet oil paint is pushed around and repainted for every frame, so the picture moves like paint being smeared rather than
like a sequence of separately painted images. A per-frame painterly filter has no memory and flickers; a plain temporal
blend only drags a fading copy behind the motion. This pass keeps a paint canvas instead, moves the paint along the
image motion (or a control flow field) with one explicit step per frame, and paints the current frame back into it.

Source: `packages/render-passes/src/Stylize/PaintCanvasAdvection.ts` (pass), `PaintCanvasAdvectionModel.ts`
(settings, validation, CPU reference `PaintCanvasReference`), `PaintCanvasAdvection.cs.slang` (kernel).

## Inputs and outputs

| Name | Kind | Meaning |
|---|---|---|
| `src` | input | Linear colour painted into the canvas. |
| `mvec` | optional input | G-buffer motion vectors (`GBufferRaster` / `GBufferRT` `mvec`): previous minus current position in UV units, frame size. The forward motion is `-mvec`. |
| `flow` | optional input | Control flow field: forward paint velocity (current minus previous) in UV units per frame in `rg`. Any size; read nearest by UV. |
| `dst` | output | RGBA32Float. Paint canvas blended over `src` by `strength`. Alpha is `src` alpha. |

With neither `mvec` nor `flow` connected nothing moves, and the canvas is an exponential blend towards `src`.

## Model (per pixel p, centre p + 0.5, one step per frame)

1. Velocity in pixels per frame: `v = −mvec · frameDim + flowWeight · flow · frameDim`.
2. Bristle factor `b = 1 + strokeJitter · (2n − 1)`, where `n` is the H09 `seededValueNoise1D` (stream 1) of the pixel
   position across the motion direction, in cells of `strokeWidth` pixels. `n` is constant along a stroke, so
   neighbouring bristle lines travel different lengths and the smear reads as brush strokes. `b = 1` where `v = 0`.
3. Semi-Lagrangian advection: `d = stepScale · b · v`. The paint arriving at p is read from the previous canvas at
   `q = p + 0.5 − d`, bilinearly from four texel loads (edges clamped; no sampler, so every GPU uses the same weights
   and a whole-pixel `d` copies texels exactly).
4. Boundary: `q` outside `[0, width] × [0, height]` is off-canvas. `Clamp` keeps the clamped edge paint, which smears
   in from the border. `Reinject` repaints the pixel from `src`.
5. Re-injection share
   `r = saturate(injectionRate + motionInjection · |d| + disocclusionInjection · | |v| − s(q) |)`, where `s(q)` is
   the speed stored with the arriving paint (canvas alpha, bilinear). The disocclusion heuristic: paint laid down by a
   surface that moved at another speed than the pixel moves now is unreliable. A background revealed behind a moving
   object has zero velocity but would read the object's paint, which was laid down at the object's speed, so it is
   repainted. `r = 1` on the first frame after a reset and off-canvas under `Reinject`.
6. Paint `= r ≥ 1 ? src : arriving + (src − arriving) · r` (exact at both ends). The canvas stores `(paint, |v|)`.
7. Output `= paint · strength + src · (1 − strength)`; at strength 0 the source is copied unchanged.

A static frame converges as `(1 − injectionRate)^k`. A uniform whole-pixel motion translates the canvas exactly.

## Parameters

| Property | Range | Default | Effect |
|---|---|---|---|
| `strength` | [0, 1] | 1 | Blend over `src`. At 0 the output is `src` bit for bit, and the canvas keeps updating. |
| `stepScale` | [0, 4] | 1 | Share of the per-frame motion the paint moves per frame. 0 freezes the paint (no advection); above 1 the paint runs ahead. |
| `flowWeight` | [0, 8] | 1 | Weight of `flow` added to the motion. Ignored when `flow` is unconnected. |
| `injectionRate` | [0, 1] | 0.1 | Base share of `src` painted in each frame. 1 makes every frame the source (stateless). |
| `motionInjection` | [0, 1] per px | 0.02 | Extra share per pixel of advection distance: fast paint is repainted sooner. |
| `disocclusionInjection` | [0, 1] per px/frame | 0.5 | Extra share per pixel-per-frame of speed mismatch (disocclusion heuristic). |
| `boundary` | `Clamp`, `Reinject` | `Reinject` | What off-canvas sources do. |
| `strokeJitter` | [0, 1] | 0.5 | Spread of the bristle factor, 1 ± jitter. 0 advects uniformly and the seed has no effect. |
| `strokeWidth` | [1, 64] px | 3 | Width of one bristle-noise cell across the motion. |
| `seed` | uint32 | 0 | Bristle-noise seed. |

With the defaults, paint that no longer matches the frame halves in about 6.6 frames, a 10-pixel step adds 0.2 to
the share, and a speed mismatch of 2 pixels per frame repaints a pixel fully. Updates go through the shared
`PropertyReader` and are applied atomically. Enums are given by name, and unknown names are rejected. A property change
takes effect at the next frame and does not clear the canvas.

## Reset and determinism

The accumulated canvas is the effect. It is documented state, not hidden state. The canvas is cleared, and the next
frame is painted from `src` as it is, in these cases:
- on the pass's first frame;
- after `resetHistory()` or `resetGraphHistory(graph)`;
- after `dispose(context)`;
- after a resize;
- when the scene or camera changes, `Camera.resetHistory()` is called, or the camera is cut (`HistoryTracker`).

The canvas moves by one fixed step per executed frame and never reads wall-clock time. For a given seed and input
sequence (colour, motion vectors, flow) the output is bit for bit repeatable. The GPU tests check this on fresh graphs
and after a reset. The bristle noise is fixed in screen space for a seed; it does not change from frame to frame.

## Cost

One compute dispatch per frame. It reads `src`, one `mvec` and one `flow` texel, four canvas texels, and hashes two
lattice points of the bristle noise. The pass owns 32 bytes per pixel of history: one RGBA32Float attachment in two
ring slots. That is 66 MB at 1920 × 1080. The ring budget allows frames up to 4096 × 4096. GPU time has not been
measured yet.

## Limits

- Motion vectors that are wrong (skinned meshes without previous positions, transparent surfaces, the sky's cleared
  `mvec` under camera rotation) move the paint wrongly or not at all; re-injection then corrects the image over a few
  frames.
- The disocclusion heuristic compares speeds, not directions: paint from a surface moving at the same speed in another
  direction is kept. `motionInjection` limits how long such paint survives.
- Bilinear resampling softens the paint a little with every fractional step. That softening is part of the wet look;
  it is not a diffusion term, and there is no pigment bleeding or wet-paper (watercolour) model.
- `flow` is read nearest by UV, so a coarse control field gives blocky velocity steps.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. The catalogue names TypeGPU
(MIT) as the base reference for feedback advection; no TypeGPU or Shadertoy code was consulted or adopted. The advection
is the textbook semi-Lagrangian scheme (Stam, "Stable Fluids", SIGGRAPH 1999). Petrov's films and *Loving Vincent* were
visual references. The bristle noise is the project's H09 seeded value noise (PCG, after Jarzynski and Olano, JCGT
2020). The canvas uses the project's H04 history ring.
