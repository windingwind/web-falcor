# EventCamera

A dynamic vision sensor (DVS, "event camera") model on rendered frames. A DVS pixel does not report brightness. It
reports *events*: an ON event when its log intensity has risen by a contrast threshold since its last event, an OFF
event when it has fallen by one. This pass turns a sequence of linear colour frames, each with an explicit frame time,
into per-frame event counts, the polarity and time of each pixel's most recent event, and a visualisation. It is a
sensor model that produces data for embodied-sensor items. It is not a glitch effect: there are no block-corruption or
glitch controls, and the reserved T06 EventGlitchBlocks is a different family that this pass does not implement.

Source: `packages/render-passes/src/Sensors/EventCamera.ts` (pass), `EventCameraModel.ts` (settings, validation and
the CPU reference `stepEventPixel` / `eventThresholds`), `EventCamera.cs.slang` (kernel).

## Inputs and outputs

| Name | Kind | Format | Meaning |
|---|---|---|---|
| `src` | input | any float colour | Linear colour seen by the sensor. Only its luminance is used. |
| `events` | output | RG32Float | R = ON events and G = OFF events of this frame. Non-negative integers; a pixel emits only one polarity per frame. |
| `polarity` | output | R32Float | +1 or −1: polarity of the pixel's most recent event since the last reset. 0 = no event yet. |
| `lastEventTime` | output | R32Float | Frame time in seconds of that event. −1 = no event yet (`kNoEventTime`; time is never negative). |
| `visual` | output | RGBA8Unorm | View only: ON blue (0.1, 0.35, 1), OFF red (1, 0.15, 0.1) on a black or 50% grey background, alpha 1. |

All data outputs use formats the item renderer can read back (RG32Float, R32Float). The visualisation is a separate
texture, so the data stays exact.

## Model (per pixel and frame)

1. **Log intensity** `L = ln(logEpsilon + Y)`, where `Y = 0.2126 R + 0.7152 G + 0.0722 B` (Rec. 709 weights on linear
   RGB), clamped to [0, 65504]. Negative and NaN luminance count as black. `logEpsilon` (default 1e-3) keeps black
   finite and sets the dark floor of the log response.
2. **Thresholds** `C_on = contrastOn · m_on` and `C_off = contrastOff · m_off`, with a per-pixel mismatch
   `m = max(1 + thresholdMismatch · n, 0.1)`. The pair `(n_on, n_off)` is a Box–Muller transform of two H09
   `seededUniform` samples addressed by `(seed, x + 65536 y)` on streams 0 and 1; ON uses the cosine branch and OFF the
   sine branch, so the two are independent standard normals. The mismatch is fixed per pixel and seed. It does not
   change with time or frame, as in a manufactured sensor. The 0.1 floor stops a large mismatch from producing a zero
   or negative threshold. With `thresholdMismatch = 0` the thresholds are exactly nominal.
3. **Events** against the reference level `L_ref` (the log intensity at the pixel's last event), with `ΔL = L − L_ref`:
   - `ΔL ≥ C_on` emits `n = floor(ΔL / C_on)` ON events and sets `L_ref += n · C_on`;
   - `ΔL ≤ −C_off` emits `n = floor(−ΔL / C_off)` OFF events and sets `L_ref −= n · C_off`;
   - otherwise nothing happens and `L_ref` stays.

   The remainder below one threshold stays pending, as in a real pixel, which resets its comparator after each event.
   Events are counted per frame. They all carry the frame time; there is no interpolation inside a frame.
4. **Refractory period**: a pixel whose last event was less than `refractoryPeriod` seconds before the current frame
   time ignores crossings, and its `L_ref` does not move. The pending change fires on the first frame after the period.
5. **State**: `L_ref`, polarity and last event time, as three R32Float attachments of an H04 `HistoryTextureRing`.

The first frame after creation or a reset only sets `L_ref = L` and emits no events, because a sensor has no earlier
level to compare against. Its outputs are 0 events, polarity 0 and `lastEventTime` −1.

## Parameters

| Property | Range | Default | Effect |
|---|---|---|---|
| `time` | [0, 86400] s | 0 | Frame time of the next execute. Also set by `setTime(seconds)`. |
| `contrastOn` | [0.01, 5] | 0.2 | Nominal ON threshold in log units (0.2 is about a 22% brightness rise). |
| `contrastOff` | [0.01, 5] | 0.2 | Nominal OFF threshold in log units. |
| `thresholdMismatch` | [0, 0.5] | 0.03 | Relative standard deviation σ of the per-pixel thresholds. |
| `refractoryPeriod` | [0, 10] s | 0 | Dead time after each event. 0 disables it. |
| `logEpsilon` | [1e-6, 1] | 1e-3 | Offset inside the log. Changing it resets the history. |
| `seed` | uint32 | 0 | Seed of the threshold mismatch. |
| `visualBackground` | `Black`, `Grey` | `Black` | Background of `visual`. |

The default thresholds (0.2) and mismatch (σ = 0.03) are the defaults of the v2e simulator, and they lie within the
range reported for DAVIS sensors. The refractory period is off by default: a real sensor's period is about 1 ms, which is
shorter than a video frame. Updates go through the shared `PropertyReader` and are applied atomically. Enums are given
by name, and unknown names (for example a leak rate) are rejected. Threshold, mismatch and refractory changes apply
from the next frame without a reset.

## Time, resets and determinism

Time comes only from the `time` property (or `setTime()`). The pass never reads the wall clock and keeps no hidden
timestep. The sensor state is the documented effect. It is reset, and the next frame initialises without events, in
these cases:
- on the pass's first frame, after `resetHistory()` / `resetGraphHistory(graph)`, and after `dispose(context)`;
- when the scene or camera changes, `Camera.resetHistory()` is called, or the camera is cut (`HistoryTracker`, as in
  the other temporal passes);
- after a resize or a `logEpsilon` change;
- when `time` goes backwards (a seek). An equal time is allowed: the pass still compares levels, and the refractory
  period sees zero elapsed time.

The kernel is per-pixel, with no atomics or cross-pixel reads. For a given seed, frame sequence and frame times, every
output is bit for bit repeatable. The GPU tests check this on fresh graphs and with the cold-versus-consecutive cut
protocol (camera reset, prime render, explicit reset).

## Cost

One compute dispatch per frame. Each pixel does one texture read, three state reads and two hashes plus one Box–Muller
transform (skipped when the mismatch is 0). The pass owns 24 bytes per pixel of state (three R32Float attachments in two
ring slots), which is 50 MB at 1920 × 1080; the ring budget allows frames up to 4096 × 4096. The outputs add 20 bytes
per pixel. GPU time has not been measured yet.

## Limits

- Events are counted per rendered frame, with no sub-frame timestamps. Brightness changes between frames are treated
  as a step, so fast motion at low frame rates gives bursts rather than a stream of events. Render at a high frame rate
  (or with small time steps) when timing matters.
- Time is passed to the shader as float32. Its spacing is about 0.25 ms at one hour and 8 ms at the 86400 s maximum,
  so refractory periods shorter than that are not resolved. Restart time at a cut for long recordings.
- Leak events, shot-noise events, bandwidth (photoreceptor low-pass) and event-rate limits are not modelled: they would
  need extra seeded state, and image-sensor noise belongs to the items stack's SensorNoise. The threshold mismatch is the
  only noise.
- The sensor sees luminance only (a monochrome DVS). There is no colour-filter-array event sensor.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. Model references (papers,
not code): Lichtsteiner, Posch and Delbruck, IEEE JSSC 2008 (the DVS pixel); Gallego et al., "Event-based Vision: A
Survey", IEEE TPAMI 2022; Hu, Liu and Delbruck, "v2e", CVPR Workshops 2021 (default thresholds and mismatch). The
blue-ON / red-OFF colours follow the convention of the rpg_dvs_ros renderer; no code was taken from it. The mismatch
uses the project's H09 seeded hash (PCG, after Jarzynski and Olano, JCGT 2020). The state uses the project's H04
history ring.
