# Transform video feedback

`TransformVideoFeedback` turns analog/digital video feedback (a camera filming its own monitor) into a controllable
recursive tunnel. Each frame the previous output is resampled through an explicit affine transform about a pivot,
recolored and composited with the live linear-HDR `src`. Unlike `TemporalBlend`, which follows motion vectors, the
transform is authored: zoom gives nested copies, zoom plus rotation a spiral, translation a smear. A key keeps the live
subject crisp on top of its own trail. Place it before tone mapping.

Inputs: `src` (linear HDR color) and optional `mask` (same size as `src`). Output: `dst`, RGBA32Float, alpha = `src`
alpha. Per-iteration values are **per frame**: feedback is iterative, so their effect accumulates since the last reset.

| Property | Range / default | Meaning |
|---|---|---|
| amount | 0–1 / 0.85 | Feedback weight in the composite; 0 copies `src` exactly |
| compositeMode | Mix / Add / Max; Mix | `src·(1−a) + fb·a`, `src + fb·a`, `max(src, fb·a)` |
| zoom | 0.5–2 / 0.97 | Scale per frame; < 1 recedes into a tunnel, > 1 grows outwards |
| rotation | −π–π rad / 0.02 | Turn per frame; positive is counter-clockwise on screen |
| translation | [x, y] each −1–1 UV / [0, 0] | Shift per frame; +y moves down |
| pivot | [x, y] each −1–2 UV / [0.5, 0.5] | Fixed point of zoom and rotation; may lie outside the frame |
| edgeMode | Black / Clamp / Mirror / Wrap; Black | Samples outside the frame: black bezel, edge smear, reflection, tiling |
| gain | 0–2 / 0.97 | Linear multiplier per frame |
| hueRotation | −π–π rad / 0 | Hue turn per frame at constant Rec.709 luminance; positive moves red towards green |
| saturation | 0–2 / 1 | Chroma scale per frame at constant luminance; 0 = grey |
| feedbackCeiling | 0–4096 / 16 | Every feedback channel is clamped to [0, ceiling] after the color change |
| keyMode | None / Mask / SubsetMask / Luminance; None | Which pixels keep `src` on top (see below) |
| keyThreshold | 0–4096 / 1 | Luminance at or above which the Luminance key marks foreground |

Keys: `Mask` treats `mask.r > 0.5` as foreground (binary or anti-aliased mattes). `SubsetMask` reads a SubsetRaster
`subsetMask`: code 1 (subset visible) is foreground, 0 and 2 (hidden behind other geometry) are background. `Luminance`
keys bright live pixels. Keyed pixels are `src` bit for bit; a Mask/SubsetMask key without a connected `mask` throws.

```ts
const feedback = new TransformVideoFeedback(device, new Properties({ zoom: 0.95, rotation: 0.05, hueRotation: 0.1, keyMode: "SubsetMask" }));
graph.addPass(feedback, "Feedback");
graph.addEdge("Lighting.color", "Feedback.src");
graph.addEdge("Subset.subsetMask", "Feedback.mask");
feedback.setProperties(new Properties({ rotation: -0.05 })); // applies from the next frame
```

**Color model.** The fed-back color is turned in the plane perpendicular to the grey axis, where the primaries sit
120° apart with equal length, and a grey offset then restores its Rec.709 luminance. Luminance is therefore unchanged
by hue rotation and saturation, and repeated turns cycle (nine steps of 2π/9 return the original color) instead of
drifting. Out-of-gamut results are clipped at 0.

**Stability.** Each feedback channel is clamped to [0, `feedbackCeiling`] after the color change, so the output is
bounded on every frame whatever the gain: Mix ≤ max(`src`, ceiling), Add ≤ `src` + amount·ceiling, Max ≤
max(`src`, amount·ceiling). The clamp is the guarantee. Fading is a separate, artistic condition: with
gain·amount < 1, saturation ≤ 1 and hueRotation 0 each iteration is a convex blend that shrinks the trail geometrically
back to the live frame (hue rotation can raise single channels and clipping at 0 can slow the fade). Gain above 1
deliberately blooms until it reaches the ceiling.

**Resources.** The previous output lives in a `HistoryTextureRing` (capacity 1, RGBA32Float): two full-size slots,
32 bytes per pixel (about 66 MB at 1920×1080). The explicit budget covers frames up to 4096×4096; larger frames throw on
their first execute. `historyBytes` reports the allocation and `dispose(context)` releases it when the pass is torn down
(the pass stays usable and restarts from a reset). Bilinear fetches are manual taps (RGBA32Float is not filterable in
core WebGPU); one 1×1 placeholder texture fills unused bindings.

**Determinism.** `HistoryTracker` resets on a fresh pass, `resetHistory()`, scene or camera change, camera cuts and
resize. The first frame after any reset is `src` exactly, so a cold graph and a reused graph after `resetHistory()`
render bitwise-equal frames for the same inputs. `amount` 0 copies `src` exactly on every frame. Invalid updates throw
and keep the previous state; unknown property names are rejected.

Original implementation under the project's licence; no Shadertoy or NC source adapted. Real-world references
(motivation only): Aphex Twin "Blackbox Life Recorder 21f" (2023), OK Go "Obsession" (2017), Max Cooper "Repetition"
(2019).
