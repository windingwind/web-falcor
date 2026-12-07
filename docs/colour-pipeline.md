# Colour pipeline: exposure and display transforms

Web-Falcor's colour pipeline is three kinds of graph node. Every stage is a node or a node
property; no pass meters exposure behind another pass's back.

| node | role |
|---|---|
| `AutoExposureHistogramPass` | meters a linear HDR `color` input and writes a 1x1 `exposure` texture |
| `AutoExposureMeanPass` | Falcor's original auto exposure (log-luminance mip mean, key 0.042), as a node |
| `ToneMapper` | exposure, white balance, tone curve and clamp from linear HDR to display |

## Exposure

`ToneMapper.autoExposure` selects where the exposure comes from:

- `false` (default): the manual physical exposure. With `exposureFormula = "FalcorLegacy"` (default)
  it is `filmSpeed / (100 * shutter * fNumber^2)`, Falcor's formula. `"EV100Standard"` is the
  photographic calibration used by Filament and Unreal, `1 / (1.2 * 2^EV100)` with
  `EV100 = log2(fNumber^2 * shutter * 100 / filmSpeed)` (Lagarde 2014). `shutter` is the
  reciprocal exposure time, as in Falcor (100 means 1/100 s).
- `true`: the pass declares a required `exposure` input. Connect an auto-exposure node to it;
  graph compilation fails if the edge is missing. The manual exposure is not applied.

`exposureCompensation` (stops) applies in both cases.

The `exposure` input must be a 1x1 `RGBA32Float` texture, from an edge or an external binding.
`compile()` rejects anything else, such as a full-size image.

`useSceneMetadata` (default `false`) lets the active scene's camera metadata (USD render settings)
override `filmSpeed`, `fNumber` and `shutter`, field by field. The authored property values are
kept: `getProperties()` reports them, and disabling the option or switching to a scene that lacks a
field falls back to them. The python getters and the exposure scale use the values in effect.
Opting in while a scene without any of the three fields is attached, or attaching such a scene
while opted in, is an error, raised before anything changes. Native Falcor defaults to `true` and
overwrites the pass's settings with the scene's.

```js
graph.addPass(createPass(device, "AutoExposureHistogramPass", {}), "Meter");
graph.addPass(createPass(device, "ToneMapper", { operator: "AgX", autoExposure: true }), "Tone");
graph.addEdge("Accumulate.output", "Meter.color");
graph.addEdge("Accumulate.output", "Tone.src");
graph.addEdge("Meter.exposure", "Tone.exposure");
```

### AutoExposureHistogramPass

It builds a 64-bin histogram of log2 Rec.709 luminance over `[minLogLum, maxLogLum]`
(default `[-12, 16]`, wide enough for physically scaled scenes). It averages the log luminance
of the pixels between `lowPercentile` and `highPercentile` (default 0.10 and 0.95), so a bright
window or a black border does not drag the result. It converts that luminance to
`EV100 = log2(L * 100 / 12.5)`, clamps it to `[minEV, maxEV]` (default `[-4, 12]`) and adapts
from the previous frame: `EV' = target + (EV - target) * exp(-speed)`. `speedUp` applies towards a
brighter target and `speedDown` towards a darker one. Both are rates per frame (default 0.05
and 1/60, Unreal's 3/s and 1/s at 60 frames per second); 0 holds the exposure and large values
adapt instantly. The first frame, a resize or a property change takes the target directly.
The output texel holds `(exposure = 1 / (1.2 * 2^EV), adapted EV100, metered luminance, target EV100)`.
Histogram counts are exact integers and the resolve runs in a fixed order, so results are
reproducible bit for bit.

### AutoExposureMeanPass

It reproduces native `ToneMapper(autoExposure = true)`. Its output texel holds
`(exposure = 0.042 / mean luminance, equivalent EV100, mean luminance, 0)`. It has no clamp
and no adaptation.

## Display transforms (`ToneMapper.operator`)

| operator | source | notes |
|---|---|---|
| `Linear`, `Reinhard`, `ReinhardModified`, `HejiHableAlu`, `HableUc2`, `Aces` | Falcor | unchanged; `Linear` with `clamp` equals Blender's Standard view |
| `AgX`, `AgXPunchy` | Filament (Apache-2.0) / OpenColorIO + Sobotka AgX (BSD-3-Clause, MIT) | `agxMode = "Analytic"` (default, frozen v1 contract): Filament's analytic polynomial fit (greys within 8/255, PSNR > 33 dB). `agxMode = "BlenderOCIO"` (A411): exact Blender 4.4.3 OCIO AgX pipeline over deterministically generated `37^3` + `57^3` tetrahedral 3D LUTs and all 10 `agxLook` presets (`None`, `Punchy`, `Greyscale`, `VeryHighContrast`..`VeryLowContrast`), matching Blender 4.4.3 within `<= 1/255` across all looks |
| `PBRNeutral` | Khronos (Apache-2.0) | the glTF reference tone map; Blender's "Khronos PBR Neutral" view |

Measured against Blender 4.4.3 on the samples in `tests/gpu/assets/colour`, as display values:

- `PBRNeutral`: max 2.5/255 (Blender evaluates the curve through a LUT).
- `Linear`: exact against Standard.
- `AgX` (`agxMode = "Analytic"`, default): within 7.3/255 on greys, PSNR 33.4 dB over saturated colours.
- `AgX` (`agxMode = "BlenderOCIO"`): `<= 1/255` max display error across all 10 Blender 4.4.3 AgX looks (`scripts/gen-agx-lut.mjs` synthesizes both LUTs deterministically without copying `.cube` files). Blender-comparison / COMPAT graphs and v2 item templates set `agxMode: "BlenderOCIO"` explicitly.

The output is linear and the default `RGBA8UnormSrgb` target applies the sRGB encoding.

## Working spaces (`ColorSpaceConvertPass`, A220)

`ColorSpaceConvertPass` converts a linear float image between RGB primaries as a graph node: input `src`, output
`dst` (`RGBA16Float` default, or `RGBA32Float`), alpha carried through. It is a 3x3 matrix per pixel; nothing is
clamped, so values outside the target gamut (negative channels) and above one pass unchanged, and NaN / Inf stay NaN /
Inf.

| property | values | default |
|---|---|---|
| `from`, `to` | `Rec709`, `Rec2020`, `DisplayP3`, `ACEScg`, `ACES2065_1` (all linear, scene-referred) | `Rec709` to `ACEScg` |
| `outputFormat` | `RGBA16Float`, `RGBA32Float` | `RGBA16Float` |

`R11G11B10Float` sources are accepted for `src`, but that format has no sign bit, so negative (out-of-gamut) values cannot occur in it; use a half or full float format when out-of-gamut values matter. It has no alpha channel either, so the alpha the shader reads is the format's constant 1 and the output alpha is 1. `from == to`, a non-float format, and unknown properties are errors; `compile()` rejects an input that is not a
single-layer, single-sample float texture of the output size. The graph never inserts the pass itself.

The matrices are derived from the published primaries and white points (`colorSpaceMatrix` in `ColorSpaces.ts`):
`XYZ(to)^-1 * Bradford(white(from) -> white(to)) * XYZ(from)`. D65 is (0.3127, 0.3290) and the ACES white is
(0.32168, 0.33767). Rec.709 to ACEScg is the published matrix (0.6131 0.3395 0.0474 / 0.0702 0.9164 0.0134 /
0.0206 0.1096 0.8698). The CPU unit tests check the published values, every round trip, and white preservation; the
GPU suite `colour-space.gpu.test.ts` checks the shader against the CPU matrix for all 20 ordered pairs and against
Blender 4.4.3's OCIO (`tests/gpu/assets/colour/blender-colour-spaces.json`, regenerated by
`gen-blender-colour-spaces.py`). Blender differs from the spec by up to 3.1e-4 relative: its `Linear Rec.709` matrix is built for
the tabulated D65 XYZ (0.95047, 1, 1.08883) while its Rec.2020 / P3 matrices and OCIO's ACES builtins use xy D65
(0.3127, 0.3290). The engine uses the spec (xy) white for every space so white maps to white exactly; the GPU suite
checks that Blender's output equals the composition of its own config constants and that the shader plus that swap
matches it within 1e-5.

This is ACEScg as a **grading space** (convert in, grade, convert out). The engine still renders in linear Rec.709;
rendering in ACEScg is not part of this node.

## Display transform (`DisplayTransform`, A220)

The colour pipeline now has an explicit display step, after OCIO's split of a *view transform* (what `ToneMapper`
does: exposure, white balance, tone curve) from a *display* (primaries and transfer function). Before A220 the display
was implicit: `ToneMapper`'s default `RGBA8UnormSrgb` target applied the sRGB encoding in hardware.

`DisplayTransform`: input `src` (linear, display-referred, float), output `dst`.

| property | values | default |
|---|---|---|
| `inputSpace` | `Rec709`, `Rec2020`, `DisplayP3`, `ACEScg`, `ACES2065_1` | `Rec709` |
| `display` | `sRGB` (Rec.709 primaries, piecewise OETF), `DisplayP3` (P3 primaries, sRGB OETF), `Rec1886` (Rec.709, power 2.4), `Rec2020` (Rec.2020, power 2.4), `Linear` (Rec.709, no transfer, no clip) | `sRGB` |
| `outputFormat` | `RGBA8UnormSrgb`, `RGBA8Unorm`, `RGB10A2Unorm`, `RGBA16Float`, `RGBA32Float` | `RGBA8UnormSrgb` |

`Rec2100PQ` (PQ / HDR) is reserved: it is rejected with an error until it has its own design. The pass converts the
gamut with the `ColorSpaceConvertPass` matrices, clips to [0,1] for the SDR displays (gamut and range clip, no gamut
mapping), then applies the transfer. The transfers match Blender 4.4.3's OCIO config: Display P3 uses the sRGB piecewise
function, Rec.1886 and Rec.2020 a pure 2.4 power.

The node owns the output encoding, so it is applied once: `RGBA8UnormSrgb` (display `sRGB` or `DisplayP3` only) lets the
render target do it in hardware, every other format gets it in the shader. A display that `RGBA8UnormSrgb` cannot
encode needs an explicit `outputFormat`; `Linear` needs a float one. `src` must be a float texture of the output size, so
an 8-bit or sRGB source (which would be encoded twice) fails `compile()`. `R11G11B10Float` is accepted as a source but has no alpha (read as 1) and no sign bit, so negative values cannot occur in it.

Standard graph: `... -> ToneMapper(outputFormat = RGBA32Float) -> DisplayTransform -> output`. **The intermediate must be
`RGBA32Float` for the old output to be reproduced**: with `RGBA16Float` 137 to 304 of 65536 bytes of the test chart differ by 1/255
(the half-float rounding moves some values across an 8-bit step). With `RGBA32Float` between the two nodes the result is byte-identical to the old implicit ToneMapper output (GPU suite
`display-transform.gpu.test.ts`); the Mogwai default graph and the scaffolded project graph use it. `ToneMapper` itself
is unchanged and its default `RGBA8UnormSrgb` still works for graphs that do not need the explicit node. A ToneMapper with
`clamp = true` truncates HDR before the display node.

Measured against Blender 4.4.3's Standard view on its sRGB, Display P3, Rec.1886 and Rec.2020 displays
(`tests/gpu/assets/colour/blender-display-devices.json`, `gen-blender-display-devices.py`): see the GPU suite for the
bars.
