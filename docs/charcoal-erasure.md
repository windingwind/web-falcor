# CharcoalErasure

Animated charcoal drawing with erasure ghosts, after William Kentridge's *Drawings for Projection* (1989–2003,
e.g. *Felix in Exile*, 1994; *Tide Table*, 2003). Kentridge photographs one charcoal drawing, partly erases and
redraws it for every frame, so moving things leave a grey "smoky wake" of erased marks that fades slowly while the
new drawing goes on top. A plain greyscale sketch filter has no memory, and a fixed-decay trail fades the whole
previous image. This pass instead keeps a canvas and fades only the charcoal that an erasure missed.

Source: `packages/render-passes/src/Stylize/CharcoalErasure.ts` (pass), `CharcoalErasureModel.ts` (settings,
validation, CPU reference `CharcoalCanvasReference`), `CharcoalErasure.cs.slang` (kernel), `CharcoalPaper.slang`
(paper tooth and deposition).

## Inputs and outputs

| Name | Kind | Meaning |
|---|---|---|
| `src` | input | Linear colour. Its Rec. 709 luminance, clamped to [0, 1] and sRGB-encoded, is the tone. |
| `dst` | output | RGBA32Float. Charcoal image blended over `src` by `strength`. Alpha is `src` alpha. |

## Model (per pixel)

1. Pressure `p = saturate(pressure · curve(1 − tone))`, where `pressureCurve` is one of `Linear`, `Gamma`
   (`d^contrast`) or `Sigmoid` (`d^c / (d^c + (1 − d)^c)`).
2. Paper tooth: two octaves (cells of `grainScale` and `grainScale / 2` pixels, weights 2/3 and 1/3) of 2D value
   noise. Each lattice value is an H09 `seededUniform(seededHash(seed, row, stream), column, stream)`. The tooth is
   fixed to the screen, like the sheet under a rostrum camera.
3. Deposit `D = saturate(p (1 + g) − g (1 − tooth))` with `g = grainStrength`. Light pressure catches only the peaks
   of the tooth. `p = 0` stays bare paper and `p = 1` is solid for any tooth.
4. Canvas, kept as two R32Float densities in an H04 `HistoryTextureRing`: the drawing `D'` and the ghost `G'`. On
   each redraw:
   `G = over((1 − ghostDecay) · smudge(G'), (1 − erasureEfficiency) · max(D' − D, 0))`.
   Here `over(a, b) = a + b (1 − a)`, and `smudge` mixes a 3 × 3 binomial blur ([1 2 1]ᵀ[1 2 1] / 16, edges clamped)
   in by `smudge`. That is at most one pixel of spread per redraw.
5. Output density is `over(D, G)`: the new drawing goes over the ghosts. The colour is
   `lerp(paperColour, charcoalColour, density)`, and is then blended over `src` with weights `strength` and `1 − strength`.

A mark erased at redraw 0 leaves a ghost of `(1 − erasureEfficiency) · erased`. After k more redraws it holds
`(1 − erasureEfficiency)(1 − ghostDecay)^k`, until smudging from an edge or new erasure reaches it.

## Parameters

| Property | Range | Default | Effect |
|---|---|---|---|
| `strength` | [0, 1] | 1 | Blend over `src`. At 0 the output is `src` bit for bit, and the canvas keeps updating. |
| `pressure` | [0, 2] | 1 | Gain from darkness to pressure. |
| `pressureCurve` | `Linear`, `Gamma`, `Sigmoid` | `Sigmoid` | Named tone → pressure curve. |
| `contrast` | [0.25, 4] | 1.5 | Exponent of `Gamma` and `Sigmoid`. `Linear` ignores it. |
| `grainScale` | [1, 64] px | 3 | Tooth cell size. |
| `grainStrength` | [0, 1] | 0.6 | How much the tooth gates deposition. At 0 the tone is even and the seed has no effect. |
| `erasureEfficiency` | [0, 1] | 0.75 | Share of departing charcoal that is removed. At 1 there are no ghosts and the output is a stateless drawing. |
| `ghostDecay` | [0, 1] | 0.03 | Share of ghost density lost per redraw (frame-count based). |
| `smudge` | [0, 1] | 0.25 | Weight of the binomial blur applied to ghosts per redraw. |
| `redrawInterval` | integer [1, 24] | 1 | Redraw every N frames and hold the canvas in between (no erasure or decay while held). |
| `seed` | uint32 | 0 | Paper-tooth seed. |
| `paperColour` | linear RGB, [0, 1] each | (0.84, 0.78, 0.66) | Warm off-white, sRGB (236, 228, 212). |
| `charcoalColour` | linear RGB, [0, 1] each | (0.015, 0.014, 0.016) | Near black, sRGB (30, 29, 31). |

With the defaults, a ghost starts at 25% density and halves in about 23 frames (about one second at 24 fps).
Updates go through the shared `PropertyReader` and are applied atomically. Enums are given by name, and unknown
names are rejected. A property change takes effect at the next redraw and does not clear the canvas: marks made under
earlier settings fade out as ghosts.

## Reset and determinism

The accumulated canvas is the effect, and it is documented state, not hidden state. The canvas starts as a clean sheet
(no previous drawing, no ghosts) in these cases:
- on the pass's first frame;
- after `resetHistory()` or `resetGraphHistory(graph)`;
- after `dispose(context)`;
- after a resize;
- when the scene or camera changes, or `Camera.resetHistory()` is called, or the camera is cut (`HistoryTracker`).

The cadence restarts at frame 0, which always redraws. The canvas advances by frame count only and never reads wall-clock
time. For a given seed and input frame sequence the output is bit for bit repeatable: the GPU tests check this on
fresh graphs and after a reset.

## Cost

One compute dispatch per frame. It reads `src`, the previous drawing and nine ghost taps (one when `smudge` is 0), and
hashes eight lattice points. The pass owns 16 bytes per pixel of history: two R32Float attachments in two ring slots.
That is 33 MB at 1920 × 1080. The ring budget allows frames up to 4096 × 4096. GPU time has not been measured yet.

## Limits

- The paper is fixed to the screen. Camera motion therefore erases and redraws the whole frame, much as Kentridge
  redraws the scene when his camera pans. Wakes follow image-space change, not object motion: no motion vectors are used.
- This pass handles tone and erasure only. It draws no outlines, has no line-width field (reserved D01) and no
  boiling or time-jittered lines (reserved D02).
- Inputs brighter than 1 are clamped before the tone is computed. Tone-map HDR scenes first.
- Smudging is limited to one binomial step per redraw, so long wakes stay sharp unless `smudge` is high.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. The Charcoal_Shader
repository (Apache-2.0) was an idea reference only, and no code was adopted from it. Kentridge's films were a visual
reference. The paper tooth is built on the project's H09 seeded hash (PCG, after Jarzynski and Olano, JCGT 2020). The
canvas uses the project's H04 history ring. Nothing from the v2r-domains stack is used.
