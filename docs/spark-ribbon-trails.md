# SparkRibbonTrails

Fast sparks drawn as continuous ribbon trails (catalogue V05). Sparks hit by a grinder, struck by a sword or thrown from
a fire leave curved streaks whose brightness follows their speed. They die on impact and leave a cooling ember. This pass
draws each spark as the exposure-integrated ribbon of its own analytic trajectory, which is not ParticleLayer with orange
particles. Trails are depth-tested against the scene. A screen-space collision with the scene depth ends a trail and
leaves an ember at the impact point. The output is a colour + depth layer for DepthComposite (`alphaMode: "additive"`).

Source: `packages/render-passes/src/Particles/SparkRibbonTrails.ts` (pass), `SparkRibbonTrailsModel.ts` (settings and CPU
reference), `SparkRibbonTrails.cs.slang` (kernels). The sparks come from the emitter-binding hook (H08,
`ParticleEmitter.ts`): point, box, mesh-surface or node-bound emitters, a stream and seeded bursts, gravity, local wind
and drag in closed form.

## Inputs and outputs

| Name | Kind | Format | Meaning |
|---|---|---|---|
| `posW` | input, optional | RGBA32Float | Scene world position, for the depth test and the collision. Without it every spark is in front and none collides. |
| `color` | output | RGBA32Float | rgb = Σ radiance × weight (premultiplied), a = min(1, Σ weights). |
| `depth` | output, optional | RGBA32Float | r = view depth of the nearest spark sample; 3.4e38 where there is none. |

## Model

**Trail.** A spark of age a is drawn over the exposure `[a − shutter, a]`, clipped at its birth and at its collision.
Its trajectory `x(s)` (the hook's closed form) is sampled at `trailSamples` even ages, and the projected samples form a
polyline ribbon of world width `width`. The radius R is taken at the head's depth, at least 0.75 px with the coverage
scaled down, at most `maxRadius`.

**Exposure integration.** A still spark deposits the coverage `E = peak · (π/3) R²` over the exposure. Segment i
receives the share `τ_i = Δs_i / shutter` of it, spread over its screen length `L_i`, with the weight
`peak · k(d/R) · (τ_i / L_i) · L · A_disc / (A_disc + A_strip)`, where `L = Σ L_i`, `A_disc = π R² / 3`,
`A_strip = 16/15 R L` and `k(s) = (1 − s²)²`. Slow parts of the path are therefore bright and fast parts faint, and the
total matches a still spark for every shutter and speed. Each segment owns the pixels whose closest point lies in
`[0, 1)` of its length, with caps only at the ends, so joints are not counted twice. A trail shorter than 0.5 px is
drawn as a still disc with `peak · τ_total`.

**Cooling.** The colour is `lerp(hotColour, coolColour, age / lifetime) · intensity` per segment, taken at its mid-age.

**Collision.** The trajectory is marched from birth to now in `collisionSteps` steps. The first sample that lies behind
the visible surface at its pixel by less than `collisionThickness` (deeper means passing behind) is refined by 10
bisections. The refined age ends the trail. An ember stays at the impact point, lifted `emberLift` towards the camera:
a disc of world diameter `emberSize` with radiance `emberColour · emberIntensity · (1 − e / emberLifetime)²`.

## Parameters

Emitter: the hook's parameters (see `docs/particle-emitter-bindings.md`). Spark defaults: point emitter, 120 /s, speed
12 ± 40%, 45° cone, lifetime 1.5 s, drag 0.3, gravity −9.81.

| Property | Range | Default | Effect |
|---|---|---|---|
| `shutter` | [0, 1] s | 1/30 | Exposure interval (0 = still sparks). |
| `trailSamples` | [2, 64] | 16 | Trajectory samples per trail. |
| `width` | [0, 1] units | 0.006 | Ribbon (spark) width. |
| `maxRadius` | [1, 16] px | 4 | Largest ribbon radius. |
| `hotColour`, `coolColour` | 3 × [0, 1] | (1, 0.9, 0.6), (1, 0.35, 0.05) | Colour at birth and at the end of the life. |
| `intensity` | [0, 64] | 4 | Radiance multiplier. |
| `opacity` | [0, 1] | 1 | Peak coverage of a still spark. |
| `softDepthFade` | [0, 10] units | 0.02 | Soft depth test (0 = hard). |
| `collide` | bool | true | Screen-space collision with the scene depth. |
| `collisionSteps` | [2, 256] | 32 | March steps from birth to now. |
| `collisionThickness` | [0, 100] units | 0.15 | Deeper samples pass behind instead of hitting. |
| `emberLifetime` | [0, 100] s | 0.6 | Glow time of an ember. |
| `emberSize`, `emberColour`, `emberIntensity`, `emberLift` | | 0.015, (1, 0.3, 0.05), 2, 0.01 | Ember look and lift towards the camera. |
| `near` | [0.001, 10] units | 0.05 | Near cut. |

Updates go through the shared `PropertyReader` and are applied atomically.

## Determinism

There is no history. Trails and embers are a pure function of the settings (time and seeds included), the camera and
posW. The collision march re-runs from the birth every frame instead of remembering impacts, and the splat uses 16.16
fixed-point integer atomics. GPU tests check that:

- t after earlier times equals t rendered directly, embers included;
- fresh graphs repeat bitwise;
- cold equals consecutive under every cut method.

Identity: no particles or `opacity` 0 gives an empty layer that DepthComposite passes through bit for bit.

## Cost

Per slot:

- one hook evaluation thread;
- one splat thread with `collisionSteps` + 10 trajectory samples for the collision;
- `trailSamples` samples for the ribbon, covering each segment's capsule of radius ≤ `maxRadius`.

GPU time has not been measured yet.

## Limits

- The collision is screen-space. Off-screen or hidden surfaces are not hit, and impacts move with the camera because the
  depth buffer does. Impact points are accurate to the depth step of a pixel.
- Embers live within the spark's lifetime: when the particle's slot expires its ember goes too. Choose a lifetime that
  covers `emberLifetime`.
- Sparks do not bounce or split after an impact.
- The ribbon radius is constant along a trail (taken at the head). At sharp bends the half-open segment ownership leaves a
  small wedge uncovered or doubled.
- History-texture trails (H04) and bone-attached emitters (H10) are not merged. The analytic trajectory needs no history,
  and node binding comes from the hook.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. Wicked Engine (MIT) was the
catalogue's particle reference; no code was taken from it.
