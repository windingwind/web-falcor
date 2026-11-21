# Water surface

`WaterSurface` adds a horizontal water plane to a raster or stylised frame without adding geometry. Each pixel's
camera ray is intersected with the plane `p · up = height + wave height`, and the hit is depth-tested against the
scene's `posW`. Objects above the water occlude it, and the water covers what lies below it. The water reflects the
sky colour or the scene env map. It refracts the scene colour below it, attenuated by Beer–Lambert absorption, and
mixes reflection and refraction with Schlick's Fresnel term at the water IOR. It fades out and foams where the
water gets shallow. Waves are a sum of Gerstner waves evaluated at an explicit time. Interactive ripples from
`Ripples` (Water/Ripples.ts) plug in as an optional slope input. Place the pass after lighting and before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear | Lit scene colour |
| `posW` | RGBA32Float | Scene world position from GBufferRaster; `w = 0` where there is no geometry |
| `ripples` (optional) | RGBA32Float | `Ripples.height`: h, weight, slope along t1, slope along t2 |
| `reflection` (optional) | RGBA | Screen-space reflection: radiance × confidence (rgb), confidence (a) |
| `dst` | RGBA32Float | Scene colour with the water composited; alpha = `color` alpha |
| `mask` (optional) | R8Unorm | Water coverage: shore fade on water pixels (before `opacity`), 0 elsewhere |
| `viewDepth` (optional) | R32Float | View depth of the water hit along the camera axis; 3.4e38 without water (DepthComposite's convention) |
| `waterNormW` (optional) | RGBA32Float | Water normal (xyz, waves and ripples) and wave height (w); 0 without water |
| `waterPosW` (optional) | RGBA32Float | Water hit position (xyz), `w = 1` on water and 0 elsewhere (GBuffer posW convention) |

| Property | Range / default | Meaning |
|---|---|---|
| height | ±1e6 / 0 | Mean water level along `upAxis` |
| upAxis | 3-vector in [−1, 1], non-zero / [0, 1, 0] | Plane normal; the planar axes are Ripples' basis for it (y up: t1 = +x, t2 = −z) |
| center | 3-vector / [0, 0, 0] | Centre of the extent (only its planar part is used) |
| extent | 2 × (0.001–1e6) / [1000, 1000] | Edge lengths of the water rectangle along t1 and t2 |
| time | ±1e6 s / 0 | Explicit wave time; set it per frame for clips (`setTime(seconds)` does the same) |
| waveSource | Wind, Explicit / Wind | Generated waves or the `waves` list |
| windSpeed | 0.1–40 m/s / 2 | Wind of the generator (scene units are taken as metres) |
| windDirection | 3-vector / [1, 0, 0] | Direction the wind blows towards; must not be parallel to `upAxis` |
| waveCount | 1–8 / 4 | Generated waves |
| seed | uint32 / 0 | H09 seed of the generator |
| choppiness | 0–1 / 0.5 | Gerstner steepness of every generated wave |
| waves | ≤ 8 entries / [] | Authored waves: `{ wavelength (0.01–1e4), amplitude (0–100), direction [x, y, z], speed (±1e3, default deep-water), steepness (0–1, default 0), phase (radians, default 0) }` |
| amplitudeScale | 0–100 / 1 | Multiplies every amplitude; 0 = flat water |
| ior | 1–3 / 1.33 | Water IOR; F0 = ((ior − 1) / (ior + 1))² = 0.0201 at 1.33 |
| reflectionSource | SkyColour, EnvMap / SkyColour | Reflected radiance: `skyColour`, or the scene env map (`skyColour` when the scene has none) |
| skyColour | 3 × 0–65504 / [0.45, 0.6, 0.8] | Linear sky radiance |
| absorption | 3 × 0–1e4 per unit / [0.45, 0.0565, 0.0092] | Beer–Lambert coefficients (pure water, Pope & Fry 1997) |
| shallowTint | 3 × 0–1 / [1, 1, 1] | Tint of the light seen through the water |
| deepColour | 3 × 0–65504 / [0.004, 0.025, 0.04] | Radiance of infinitely deep water (scattered in as the transmittance drops) |
| refractionOffset | 0–256 px / 24 | Screen shift of the refracted sample per unit of normal tilt |
| rippleStrength | 0–16 / 1 | Scale of the `ripples` slopes |
| shoreFadeDepth | 0–1e3 / 0.05 | Vertical water depth over which the water fades in at the shore (0 = hard edge) |
| foamDepth | 0–1e3 / 0.1 | Vertical water depth below which foam appears (0 = no foam) |
| foamIntensity | 0–1 / 0.6 | Foam cover at depth 0 |
| foamColour | 3 × 0–65504 / [0.9, 0.93, 0.95] | Linear foam radiance |
| opacity | 0–1 / 1 | Blend of the water layer over the scene |

```ts
const water = new WaterSurface(device, new Properties({ height: 0.4, windSpeed: 3, seed: 7, reflectionSource: "EnvMap" }));
graph.addPass(water, "Water");
graph.addEdge("Lighting.color", "Water.color");
graph.addEdge("GBuffer.posW", "Water.posW");
graph.addEdge("Water.dst", "ToneMapper.src");
// Per frame of a clip:
water.setTime(frameIndex / 24);
```

**Hit.** The pixel-centre ray `ndc.x U + ndc.y V + W` (Falcor's camera basis, GBufferRaster's centre sample) is
intersected with the mean plane. The hit then moves three times to the plane at the wave height under the previous
estimate (fixed-point refinement). It converges where wave slope × cot(view angle) is below 1; at grazing angles the
hit stays an approximation of the displaced surface. The water shows where the hit is in front of the pixel's scene
point (distance along the ray) and inside the extent. The camera must be above the mean level, so the pass draws the
upper side of the water only; from below it writes no water.

**Waves.** Wave i has a planar direction D, wavenumber k = 2π / wavelength, amplitude A, speed c, phase φ and
steepness Q. Its phase is θ = k (D · q − c t) + φ. The height is Σ A sin θ, and the normal is
`normalize(up (1 − Σ Q k A sin θ) − Σ k A cos θ (D.x t1 + D.y t2))`, Gerstner waves as presented by Finch (GPU Gems,
ch. 1). With Q = 0 this is the exact normal of the height field. Q sharpens crests in the shading only; the horizontal
Gerstner displacement is not traced. Wave sets whose Σ Q k A exceeds 1 would fold over and are rejected.

**Wind generator.** For wind speed U it builds a seeded set (H09 `seededUniform`, one stream per property):
- wavelengths are stratified over the three octaves below the Pierson–Moskowitz peak λp = 2π U² / (0.877² g);
- directions are spread uniformly over ±45° around the wind;
- the speed follows deep-water dispersion c = √(g / k);
- every wave has slope k A = s √(2 / n), so the set's mean square slope equals Cox & Munk's s² = 0.003 + 0.00512 U;
- phases are uniform, and the steepness is `choppiness`.
The set is a pure function of the settings. `waveSpecs` returns it in authored form, to freeze it as explicit `waves`.

**Ripples.** `ripples` takes `Ripples.height` as is. Where its weight is positive, the normal becomes
`normalize(N − rippleStrength × weight × (slope1 t1 + slope2 t2))`, the formula Ripples applies to scene normals.
Ripples evaluates its field at the posW it is given and must use the same `upAxis`. To ripple this virtual plane, feed
it the water's own hit: a first WaterSurface node gives `waterPosW` and `waterNormW` to Ripples' `posW` and `normW`.
Ripples' `centre` must lie at the water level and `planeTolerance` must cover the wave height. Its `height` output then
goes to the second WaterSurface node's `ripples`. A scene plane at the water level works too.

**Shading.** With view direction v, normal N and cos = saturate(N · −v):
- reflection: F = F0 + (1 − F0)(1 − cos)⁵ (Schlick). The reflected radiance is `skyColour`, or the env map along
  reflect(v, N), mirrored above the horizon. A `reflection` input is laid over it: `rgb + (1 − a) × sky`.
- refraction: the scene colour of the pixel shifted by `refractionOffset` × the normal's tilt projected on the screen.
  The pass keeps the own pixel when the shifted one is off-screen or shows something above the water. Over the water
  path d = scene distance − hit distance along the ray, T = exp(−absorption · d), and the refracted radiance is
  `shallowTint × colour × T + deepColour × (1 − T)`. Pixels without geometry have d → ∞, so they show `deepColour`
  when the absorption is positive.
- water = F × reflection + (1 − F) × refraction.

**Shore.** The vertical depth is h_v = water level + wave height − (scene point · up), the water above the bottom at
that pixel. Foam = `foamIntensity` × (1 − saturate(h_v / foamDepth)) blends water towards `foamColour` in a solid band
along every waterline. Coverage = saturate(h_v / shoreFadeDepth) (a step at h_v > 0 when 0) fades the water into the
shore. The output is `colour × (1 − α) + water × α` with α = opacity × coverage. Where α = 0, and on every pixel
without water, `dst` is `color` bit for bit. Amplitude 0 with opacity 0 is therefore the identity.

**Determinism and cost.** The pass keeps no state: every output is a pure function of the inputs, the camera and the
properties, `time` included. Cold, consecutive and fresh-graph renders are bit-identical. It runs one compute dispatch
with one thread per pixel: up to four wave sums (three refinement steps and the shading), each `waveCount` sines,
plus two posW and two colour fetches. It owns no textures. The env-map variant compiles with the scene's defines and
binds the scene. Cost was not measured separately.

**Limits.**
- There is no underwater view, and no horizontal Gerstner displacement in the hit.
- Refraction is screen-space: what is off-screen or hidden behind foreground cannot be seen through the water.
- The absorption path is measured on the pixel's own ray, not the refracted one.
- There are no shadows or lighting on the water beyond the reflected sky.
- The extent edge is hard.
- Foam is a depth band without texture or advection.

Original implementation under the project's licence; no Shadertoy or NC source adapted. Algorithm references: Gerstner
waves as in M. Finch, "Effective Water Simulation from Physical Models", GPU Gems (2004), ch. 1; Pierson & Moskowitz
(1964) and Cox & Munk (1954) for the wind spectrum peak and slope; Pope & Fry (1997) for pure-water absorption;
Schlick (1994) for the Fresnel term. Ripples (MIT, three.js-derived) is consumed as an input, not adapted.
