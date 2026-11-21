# FallingSnow

Falling snowflakes as a colour + depth layer, composited into the scene with DepthComposite (catalogue V06
WindSnowflakes). Flakes fill a cube that follows the camera, but the field is anchored in world space: moving the camera
gives parallax, not a field glued to the screen. Every flake position is a closed-form function of the seed, the flake
index and the explicit time, so any time can be rendered directly, in any order, with the same result.

**Falling flakes only.** The reserved V07 SnowAccumulation is not part of this pass: there is no ground or surface
coverage, no build-up over time, no snow mask on surfaces and no state that grows with time.

Source: `packages/render-passes/src/Layers/FallingSnow.ts` (pass), `FallingSnowModel.ts` (settings, validation and
the CPU reference `flakeState` / `flakeSprite`), `FallingSnow.cs.slang` (kernels). The structure follows RainLayer
(camera-centred wrapped volume, integer-atomic splat, resolve, sky-occlusion kernel).

## Inputs and outputs

| Name | Kind | Format | Meaning |
|---|---|---|---|
| `posW` | input, optional | RGBA32Float | Scene world position (w = 0 on the sky). Used for the depth test and the surface fade. Without it every flake is in front. |
| `color` | output | RGBA32Float | rgb = colour × brightness × Σ weights (premultiplied), a = min(1, Σ weights). |
| `depth` | output, optional | RGBA32Float | r = view depth of the nearest drawn flake; 3.4e38 where there is none (DepthComposite's convention). |

Typical wiring: `G.posW → S.posW`, `S.color → D.layer`, `S.depth → D.layerDepth`, `G.posW → D.posW`, scene colour →
`D.src`, DepthComposite `alphaMode: "premultiplied"`.

## Model

Flakes live in a cube of edge `volumeSize` centred on the camera; their number is `floor(density · volumeSize³)`.
Flake i has a seeded start point `b_i` in the cube and the unwrapped displacement

    D_i(t) = (wind − up · s_i) · t                                   steady fall and wind
           + gust · (1 − cos(2π f_g t)) / (2π f_g)                    integral of the gust velocity gust · sin(2π f_g t)
           + A_i · (cos(ω_i t + φ_i) · t1 + sin(ω_i t + φ_i) · t2)    flutter: a horizontal helix

with `s_i = fallSpeed · (1 + fallSpeedVariation · (2u − 1))`, flutter radius `A_i` in [0.5, 1] × `flutterAmplitude`,
frequency `ω_i / 2π` in [0.5, 1.5] × `flutterFrequency`, a random phase, and `(t1, t2)` a horizontal basis of `upAxis`.
`b_i + D_i(t)` is wrapped into the camera's cube (modulo the edge on each axis), which tiles the field seamlessly and
keeps it stationary in world space. Flakes fade out linearly over the outer quarter of the half edge, so wrapping never
pops. Diameters are log-uniform: `d_i = flakeSize · 2^(sizeVariation · (2u − 1))`. All random numbers are H09
`seededUniform(seed, i, stream)` with fixed streams 0–7.

Sprite (pixels of the output): the head is the projected position at `time`, the tail the projected position at
`time − shutter` (the same closed form, so the streak is the exact chord of the path, cut at `maxStreakLength`). The
sprite is a soft disc of radius `R = clamp(√(r² + c²), 0.75, maxSpriteRadius)` swept from head to tail, where `r` is the
projected flake radius and `c = defocusBlur · |1 − focusDistance / depth|` a thin-lens-shaped circle of confusion. Its
profile is `(1 − s²)²` at normalised distance `s` from the centre line. The peak weight
`opacity · fade · min(1, r²/R²) · disc / (disc + streak)` keeps a flake's coverage constant when defocus, the minimum
radius or motion blur widens it. Per pixel the weight is multiplied by the soft depth test
`saturate((sceneDepth − flakeDepth) / surfaceFade)` (a hard test when `surfaceFade` is 0).

Sky occlusion `RayTraced` casts one upward visibility ray per flake (Visibility.slangh, scene BVH) in a separate kernel,
as RainLayer does; flakes with geometry above them within `skyOcclusionDistance` are not drawn. The splat kernel is the
same program in both modes, so open-sky flakes are bit-identical to `None`.

## Parameters

| Property | Range | Default | Effect |
|---|---|---|---|
| `time` | [0, 86400] s | 0 | Evaluation time; also `setTime(seconds)`. |
| `seed` | uint32 | 0 | Seed of every per-flake random number. |
| `density` | [0, 1000] flakes/unit³ | 0.2 | Flake density; `density · volumeSize³` must be ≤ 1048576. |
| `volumeSize` | [0.5, 1000] | 20 | Edge of the camera-centred cube (world units). |
| `fallSpeed` | [0, 50] units/s | 1 | Mean fall speed along −upAxis. |
| `fallSpeedVariation` | [0, 1] | 0.3 | Relative spread of the per-flake fall speed. |
| `wind` | 3 × [−100, 100] units/s | (0, 0, 0) | Steady wind velocity. |
| `gust` | 3 × [−100, 100] units/s | (0, 0, 0) | Peak gust velocity (sinusoidal). |
| `gustFrequency` | [0.001, 10] Hz | 0.25 | Gust frequency. |
| `flutterAmplitude` | [0, 10] units | 0.05 | Largest flutter radius. |
| `flutterFrequency` | [0, 10] Hz | 0.5 | Mean flutter frequency. |
| `flakeSize` | [1e-4, 1] units | 0.01 | Median flake diameter. |
| `sizeVariation` | [0, 4] octaves | 1 | Log-uniform size spread. |
| `opacity` | [0, 1] | 0.8 | Peak coverage of a sharp, still flake. |
| `colour` | 3 × [0, 1] | (0.95, 0.97, 1) | Linear RGB flake colour. |
| `brightness` | [0, 64] | 1 | Multiplier of `colour`. |
| `defocusBlur` | [0, 64] px | 0 | Circle-of-confusion radius at infinity (0 = all sharp). |
| `focusDistance` | [0.01, 1e30] units | 5 | View depth of the sharp plane. |
| `shutter` | [0, 1] s | 1/48 | Motion-blur interval (0 = no streaks). |
| `maxStreakLength` | [0, 128] px | 48 | Longest streak. |
| `maxSpriteRadius` | [1, 32] px | 24 | Largest sprite radius (cost bound). |
| `surfaceFade` | [0, 100] units | 0.1 | Soft fade in front of surfaces (0 = hard depth test). |
| `near` | [0.001, 10] units | 0.1 | Flakes nearer than this are not drawn. |
| `upAxis` | 3 × [−1, 1], non-zero | (0, 1, 0) | World up; normalised. |
| `skyOcclusion` | `None`, `RayTraced` | `None` | Upward-ray occlusion per flake. |
| `skyOcclusionDistance` | [0.001, 1e30] units | 1e30 | Length of the occlusion ray. |

Defaults: snow aggregates fall at about 0.5–1.5 m/s nearly independent of size (Locatelli and Hobbs, J. Geophys. Res.
1974); 0.2 flakes/m³ in a 20 m cube gives 1600 flakes; the shutter is a 180° shutter at 24 fps. Updates go through the
shared `PropertyReader` and are applied atomically (vectors via `vector3`, enums by name, unknown names rejected,
cross-property checks for `upAxis` and the flake count).

## Determinism

No history, no wall clock and no integrated state: the layer is a pure function of the settings (time and seed
included), the camera and `posW`. Contributions are summed in 16.16 fixed point with integer atomics, so the result does
not depend on thread order. GPU tests check: time t after t − 2 and t − 1 equals t rendered directly (bitwise, with and
without sky occlusion), fresh graphs repeat bitwise, and cold equals consecutive under every cut method including none.
Identity: `density` 0 or `opacity` 0 gives an empty layer and DepthComposite reproduces the scene bit for bit.

## Cost

Four dispatches (clear, optional sky rays, splat, resolve). The splat runs one thread per flake; a flake visits about
(2R + streak length) × 2R pixels, with R ≤ `maxSpriteRadius`. Buffers: 20 bytes per pixel of accumulators plus 4 bytes
per flake with sky occlusion. GPU time has not been measured yet; large near flakes with heavy defocus are the
expensive case, and `maxSpriteRadius` bounds it.

## Limits

- Positions are evaluated in float32. Displacements grow linearly with time, so precision degrades for very long times
  with strong wind (about 0.06 units at 86400 s × 10 units/s); restart time at a cut for long shots.
- The gust is a single global sinusoid, not a spatial wind field; flakes do not interact with geometry other than by
  the depth test and the optional sky occlusion. There is no collision, no settling and no accumulation (V07).
- The 16.16 colour accumulators overflow beyond about 65535 / (colour × brightness) full-opacity flakes in one pixel
  (1024 at brightness 64).
- Sky occlusion tests the flake's head only, with one ray straight up; wind-driven snow under an overhang is still
  hidden.
- The defocus model is a per-flake circle of confusion, not a full depth-of-field pass over the layer.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. References (ideas, not code):
RainLayer in this repository (camera-following wrapped volume, after the three.js webgpu_compute_particles_rain example,
MIT); Locatelli and Hobbs 1974 for fall speeds. Random numbers use the project's H09 seeded hash (PCG, after Jarzynski
and Olano, JCGT 2020).
