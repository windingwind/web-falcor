# Anime sky

`AnimeSky` paints a daytime sky the way an anime background painter does, after the skies of Makoto Shinkai's
Your Name (2016) and Weathering with You (2019). It draws towering cumulus with crisp, billowed silhouettes in a few
flat tones chosen by the sun: a lit side, a lavender shadow side, a bright rim on the edges that face the sun, and a
silver lining where a cloud passes in front of the sun. Behind the clouds it paints a zenith-to-horizon gradient with
a glow around the sun. It complements the physically flavoured skies: `PhysicalSky` (Preetham sky and sun disk),
`Clouds2D` (illustrative plane clouds with a soft self-shadow) and `VolumetricClouds`. It is a sky pass only: scene
surfaces and characters pass through untouched.

| Input / output | Format | Meaning |
|---|---|---|
| `color` (optional) | RGBA, linear | Sky or scene colour, e.g. PhysicalSky's `dst`; black without it |
| `posW` (optional) | RGBA32Float | World position; `w = 0` marks background. Without it every pixel is sky |
| `dst` | RGBA32Float | Gradient, glow and clouds over the background; geometry pixels are `color` bit for bit; alpha = `color` alpha |

```ts
const sky = new AnimeSky(device, new Properties({ coverage: 0.55, time: shotTime, rimColour: [1.0, 0.7, 0.35] }));
graph.addPass(sky, "Sky");
graph.addEdge("Lighting.color", "Sky.color");
graph.addEdge("GBuffer.posW", "Sky.posW");
graph.addEdge("Sky.dst", "ToneMapper.src");
```

## Parameters

Colours are linear RGB triples. Sky-plane sizes are in the plane's uv units after `scale`. Looking straight up, a
45° vertical field of view spans about 0.22 units at the default scale.

| Property | Range / default | Meaning |
|---|---|---|
| coverage | 0–1 / 0.5 | Share of the sky the clouds cover; 0 turns them off |
| scale | 0.01–100 / 0.3 | Sky-plane frequency of the cloud masses (larger = smaller clouds) |
| curvature | 0.001–1 / 0.06 | Bends the plane down towards the horizon, so the horizon stays at a finite distance |
| octaves | 1–8 / 3 | Value-noise octaves of the cloud masses |
| billowScale | 0.01–100 / 8 | Billows per sky-plane unit: the size of the scallops |
| billowStrength | 0–4 / 0.15 | Weight of the billows against the masses (0 = smooth noise outlines) |
| edgeSharpness | 0–1 / 0.95 | 0 = soft edges; 1 = a hard silhouette anti-aliased over one pixel |
| horizonFade | 0.001–1 / 0.15 | Clouds fade in over this elevation (sine) above the horizon |
| wind | ±100 each / [0.02, 0.005] | Sky-plane velocity of the clouds (x, z), uv per unit of time |
| time | ±1e6 / 0 | Animation time; the clouds sit at `plane − wind · time` |
| seed | 0–2³²−1 / 0 | Noise seed |
| sunSource | KeyLight, Explicit / KeyLight | KeyLight: the scene's first directional light, else `sunDirection` |
| sunDirection | non-zero / [0.5, 0.35, −0.6] | Towards the sun (normalised) |
| litColour | ≥ 0 / [1, 0.96, 0.9] | Sun-facing tone |
| shadowColour | ≥ 0 / [0.42, 0.45, 0.68] | Shadow-side tone (lavender blue-grey) |
| toneOffset | 0.001–1 / 0.04 | Sky-plane distance over which the tone compares density towards and away from the sun |
| litBias | −1–1 / 0.02 | Moves the tone boundary; positive grows the lit side |
| toneSoftness | 0.0001–1 / 0.006 | Half-width of the tone boundary in density units (small = flat tones) |
| rimColour | ≥ 0 / [1, 0.82, 0.5] | Rim and silver-lining colour |
| rimWidth | 0–1 / 0.005 | Rim width on sun-facing edges (sky-plane units); 0 turns rims and silver lining off |
| silverLining | 0–64 / 0.6 | Silver-lining strength on edges in front of the sun |
| gradientAmount | 0–1 / 1 | 0 keeps the input sky, 1 replaces it with the painted gradient |
| zenithColour | ≥ 0 / [0.05, 0.2, 0.7] | Gradient colour at the zenith |
| horizonColour | ≥ 0 / [0.55, 0.72, 0.92] | Gradient colour at and below the horizon |
| gradientExponent | 0.05–16 / 0.6 | Gradient shape over the elevation sine; below 1 the zenith colour reaches lower |
| sunGlow | 0–65504 / 0.4 | Glow strength around the sun (added to the background, under the clouds) |
| sunGlowColour | ≥ 0 / [1, 0.8, 0.5] | Glow colour |
| sunGlowExponent | 1–1e5 / 32 | Glow falloff: exponent of the cosine to the sun |

Colour components may go up to 65504, the largest half-float value. Invalid or unknown properties throw, and the
previous settings stay unchanged.

## Model

**Sky plane.** As in `Clouds2D`, a view direction `d` with `d.y > 0` meets a plane above the viewer at
`plane(d) = d.xz · scale / (d.y + curvature)`, and `uv = plane(d) − wind · time`. The up axis is +y.

**Density.** `F = (mass + billowStrength · puffs) / (1 + billowStrength)` lies in [0, 1). `mass` is value-noise fBm,
which gives the large cloud masses. `puffs` takes, at `uv · billowScale`, the largest cone `1 − distance / radius`
around jittered cell points. The radii run from 0.6 to 1 cell, so neighbouring billows overlap. Thresholding `F` at
`1 − coverage` turns this union of round bumps into the scalloped outline of a cumulus.

**Silhouette.** `alpha = saturate((F − T) / 2h + ½)` with `T = 1 − coverage`. The half-width is
`h = (1 − edgeSharpness) · 0.1 + ½ |dF/dpixel|`. `dF/dpixel` is the density change per screen pixel: the
uv-gradient of `F`, a forward difference, carried through the pixel's footprint on the plane. At edgeSharpness 1 the
edge is a one-pixel ramp, a hard painted outline without stair steps. Opacity fades in over `horizonFade`.

**Tones.** Let `s` be the sun direction projected into the sky plane and normalised. All tones follow it, so moving
the sun moves rims and shadow sides consistently.
- *Lit or shadow side:* `shade = F(uv − s · toneOffset) − F(uv + s · toneOffset)` is positive on the sun-facing flank
  of a cloud or billow. `litFraction = saturate((shade + litBias) / 2 toneSoftness + ½)` blends `shadowColour` into
  `litColour`.
- *Rim:* the distance to the silhouette is `(F − T) / |∇F|`. Within `rimWidth` of the edge, `rimColour` replaces the
  base tone where the outward normal `−∇F` faces `s`. The inner rim boundary is anti-aliased like the silhouette. The
  rim tapers in as the edge turns towards the sun and reaches full strength at a cosine of 0.3.
- *Silver lining:* `silverLining · max(d · sun, 0)⁸` is added in `rimColour`, over three rim widths from the edge.
  When the sun is at the zenith, `s` is zero: there are no rims, and `litBias` alone chooses the tone.

**Background.** `lerp(color, lerp(horizonColour, zenithColour, saturate(d.y)^gradientExponent), gradientAmount)`
`+ sunGlow · sunGlowColour · max(d · sun, 0)^sunGlowExponent`. The cloud is composited over it:
`background · (1 − alpha) + cloud · alpha`. Below the horizon the gradient is `horizonColour` and there are no clouds.

**Identity.** coverage 0, gradientAmount 0 and sunGlow 0 return `color` bit for bit. The shader branches on each
part instead of blending with weight 0.

## Determinism and cost

The pass is stateless. Clouds move only through the `time` property, and the noise hash is pcg3d: integer, seeded and
the same on every GPU. The output is a pure function of the inputs, the camera, the sun and the properties.
`evaluateAnimeSky()` in AnimeSkyModel.ts is a float64 CPU reference of the shader. On the GPU test views every pixel
matches it, with a largest error of 9.4e-5 (the test tolerance is 2e-3).

There is one compute dispatch and no textures of its own. A cloudy pixel evaluates the density field five times:
value, two gradient samples and two tone samples. Each evaluation is `octaves` value-noise lookups (4 hashes each)
plus 9 billow cells, about 105 pcg3d hashes per cloudy pixel at the defaults. Clear sky costs the gradient and glow
only. The pass time has not been measured yet; batch-4 metrics will report it.

## Limits

- The clouds are a 2D layer at infinity: no parallax and no volumetric light shafts. The camera position does not
  matter; only the view direction does. Use VolumetricClouds for fly-throughs.
- The up axis is fixed at +y (Clouds2D's `upAxis` is not offered). There are no `layer` / `layerDepth` outputs for
  DepthComposite: compose behind geometry through `posW`.
- Near the horizon, billows smaller than a pixel alias; `horizonFade` hides most of it. The billows have no
  level-of-detail fade.
- Very large `wind · time` loses float32 precision in uv; wrap `time` for long loops.

Original implementation under the project's licence; no Shadertoy or NC source adapted. References: the look of the
skies in Makoto Shinkai's Your Name (2016) and Weathering with You (2019), used as visual reference only. The pcg3d
hash is from Jarzynski and Olano, "Hash Functions for GPU Rendering" (JCGT 2020). The sky-plane mapping follows the
project's Clouds2D.
