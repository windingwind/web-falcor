# Sensor noise model

`SensorNoiseModel` is the camera noise model of the `SensorNoise` pass, kept as a standalone module: a Slang module
(`packages/render-passes/src/SensorNoise/SensorNoiseModel.slang`) that any kernel can import, and a TypeScript module
(`SensorNoiseModel.ts`) with the settings, their resolution to kernel constants, and a CPU reference of every
function. `SensorNoise` is now only render-graph plumbing around it, and its output is bit-identical to the pass before
the extraction.

## Purpose

Embodied-camera tasks need images that look like a real sensor read them: grain that grows with the signal, a mix of
luminance and colour noise, and the same noise for the same frame on every run. Keeping the model apart from the pass
lets other passes (and an eventual upstream contribution) use the same noise, and lets tests check the model's
statistics without a render graph.

## Model

Per pixel and linear channel, with signal `s`:

```
sigma^2 = readNoise^2 + shotNoise * max(s, 0)          (Poisson-Gaussian: read noise + shot noise)
n       = sigma * lerp(shared, independent, chroma)    (shared: one N(0,1) draw per pixel; independent: one per channel)
dst     = max(0, s + n)                                 (a sensor reads no negative signal)
```

The draws are Box-Muller Gaussians (cosine branch) from a stateless 32-bit integer hash: a xor-shift-multiply
finalizer with the xxHash32 primes, whose top 24 bits give a float32 uniform in (0, 1]. The first uniform is clamped to
1e-7, so a draw never exceeds 5.68 in magnitude. A pixel's seed is `x + y * width + frameSeed * 26699`; its channel
draws use the seed + 31, + 71 and + 101; the second Box-Muller uniform hashes the seed + 104729.

Statistics (`SensorNoiseModel.ts` gives them as functions):

| Quantity | Value |
|---|---|
| mean of `n` | 0 (before the zero clamp of `dst`) |
| realised variance of `n` | `sigma^2 * ((1 - chroma)^2 + chroma^2)` (`realisedVariance`) |
| correlation between two channels of a pixel | `(1 - chroma)^2 / ((1 - chroma)^2 + chroma^2)` (`interChannelCorrelation`) |
| residual alpha | Rec. 709 luminance of the nominal `sigma^2` (`sensorNoiseLuminanceVariance`) |

## API

Slang (`import RenderPasses.SensorNoise.SensorNoiseModel;`):

| Function | Returns |
|---|---|
| `sensorNoiseUniform(uint seed)` | uniform in (0, 1] |
| `sensorNoiseGaussian(uint seed)` | standard-normal draw |
| `sensorNoisePixelSeed(uint2 pixel, uint frameWidth, uint frameSeed)` | seed of a pixel's draws |
| `sensorNoiseVariance(float3 signal, float readNoise, float shotNoise)` | nominal per-channel variance |
| `sampleSensorNoise(float3 signal, uint pixelSeed, float readNoise, float shotNoise, float chroma)` | `SensorNoiseSample { noise, variance }` |
| `applySensorNoise(float3 signal, float3 noise)` | noisy signal clamped at 0 |
| `sensorNoiseLuminanceVariance(float3 variance)` | Rec. 709 luminance of a variance |

TypeScript: the same functions over `[r, g, b]` tuples, plus `kSensorNoiseDefaults`, `resolveSensorNoise(settings)`
(clamps and the frame seed), `realisedVariance`, `realisedVarianceFactor` and `interChannelCorrelation`. The CPU hash
and uniform draws are bit-identical to the GPU; the Gaussian draws use float64 `log`/`cos` and match the GPU to about
1e-5.

## SensorNoise pass (unchanged interface)

Input `src` (linear signal). Outputs `dst` (noisy signal, alpha = `src` alpha) and `residual` (rgb = `n` before the
clamp, a = luminance of `sigma^2`), RGBA32Float. `setTime(time)` selects the noise frame explicitly.

| Property | Range | Default | Meaning |
|---|---|---|---|
| `readNoise` | ≥ 0 (negative acts as 0) | 0.015 | Read-noise standard deviation, normalized intensity |
| `shotNoise` | ≥ 0 (negative acts as 0) | 0.005 | Shot-noise variance per unit of signal |
| `chroma` | 0–1 (clamped) | 0.3 | Blend from shared luminance noise (0) to per-channel noise (1) |
| `seed` | any number, wrapped to uint32 | 23 | Base seed |
| `time` | seconds | 0 | Noise clock, with `fps` |
| `fps` | > 0 | 24 | Noise frames per second: frame seed = `seed + round(time * fps) * 7919` |

## Determinism

Every draw is a pure function of pixel, frame size and frame seed; there is no accumulated state. A frame renders the
same bits whatever was rendered before it. `tests/gpu/suites/sensor-noise-bit-identity.gpu.test.ts` holds a frozen
copy of the pre-extraction kernel and requires the pass to match it bit for bit over 9 parameter sets and 2 frame sizes.

## Cost

One full-screen dispatch: per pixel four Gaussian draws (eight integer hashes, four `log`, `sqrt` and `cos`) and one
`sqrt` per channel. The extraction adds no arithmetic; the kernel calls the module functions in place of its former
local code.

## Limits

These are properties of the original kernel, kept for bit identity; changing them changes every SensorNoise image.

- The realised variance is below the nominal `sigma^2` for 0 < chroma < 1 (0.58 `sigma^2` at the default 0.3), because
  the shared and independent draws are blended linearly, not in quadrature. The residual alpha reports the nominal value.
- Pixels 31, 71 or 101 apart in row-major index reuse each other's draws in another role (the red chroma draw of pixel
  i is the shared draw of pixel i + 31), and pixels 104729 apart share Box-Muller uniforms: the noise field is not
  fully independent between them.
- Gaussian read and shot noise only: no Poisson discreteness at low counts, PRNU/DSNU fixed-pattern noise, dark
  current, row noise, demosaicing or quantisation.
- `dst` is clamped at zero, so its mean is biased upwards where the signal is within a few `sigma` of zero.

Original implementation under the project's licence; no Shadertoy or NC source adapted. The noise model is the
standard Poisson-Gaussian sensor model (e.g. Foi et al., "Practical Poissonian-Gaussian noise modeling and fitting for
single-image raw-data", IEEE TIP 2008), the Gaussian draws are Box-Muller (1958), and the hash multipliers are the
xxHash32 primes (BSD-2-Clause, constants only).
