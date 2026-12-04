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
| `AgX`, `AgXPunchy` | Filament (Apache-2.0) | **AgX (Filament analytic approximation)**: Filament's analytic fit of the AgX sigmoid, evaluated in Rec.2020. Not identical to Blender's AgX view (a LUT); accepted under a revised criterion (greys within 8/255, PSNR above 33 dB) |
| `PBRNeutral` | Khronos (Apache-2.0) | the glTF reference tone map; Blender's "Khronos PBR Neutral" view |

Measured against Blender 4.4.3 on the samples in `tests/gpu/assets/colour`, as display values:

- `PBRNeutral`: max 2.5/255 (Blender evaluates the curve through a LUT).
- `Linear`: exact against Standard.
- `AgX`: within 7.3/255 on greys, PSNR 33.4 dB over saturated colours. Blender's AgX is a LUT
  that also restores purity on saturated highlights; Filament's analytic fit does not.

The output is linear and the default `RGBA8UnormSrgb` target applies the sRGB encoding.
