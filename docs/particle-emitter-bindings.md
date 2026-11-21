# ParticleEmitterBindings

Emitter bindings for particles (catalogue H08, a framework hook). An emitter is bound to a point, a box volume, the
surface of a mesh instance (area-weighted, seeded) or the transform of a scene instance (node binding, which follows the
instance's animation). It has a local wind with drag, burst events with their own seeds, and soft depth fade. Its state
is a pure function of the explicit time and the seeds. The hook has two parts:

- **Model and evaluator** (`packages/render-passes/src/Particles/ParticleEmitter.ts`, `ParticleEmitter.slang`,
  `ParticleEmitterEvaluator.ts`, `ParticleEmitterEvaluate.cs.slang`): settings, validation, the CPU reference
  (`evaluateParticles`) and a GPU evaluator that writes one 64-byte particle record per emitter slot. The effects built
  on the hook (spark trails, lit dust, graphic smoke and fire) read these records and re-evaluate the closed-form motion
  at other ages. `ParticleView.*` (projection and scene depth) and `ParticleSplatTarget.*` (order-independent splat into
  colour + depth) are shared by the same passes.
- **The `ParticleEmitterBindings` pass**: draws the bound emitter's particles as soft sprites into a colour + depth
  layer for DepthComposite. This is the same layer contract as ParticleLayer.

ParticleLayer stays as it is. It integrates its particles frame by frame and re-seeds that history at cuts. The hook
extends it with bound emitters whose state needs no history. The pass composites like ParticleLayer and uses the same
fixed-point splat convention.

## Inputs and outputs

| Name | Kind | Format | Meaning |
|---|---|---|---|
| `posW` | input, optional | RGBA32Float | Scene world position (w = 0 on the sky), for the depth test and the soft fade. Without it every particle is in front. |
| `color` | output | RGBA32Float | rgb = Σ radiance × weight (premultiplied), a = min(1, Σ weights). |
| `depth` | output, optional | RGBA32Float | r = view depth of the nearest drawn particle; 3.4e38 where there is none (DepthComposite's convention). |

Typical wiring: `G.posW → P.posW`, `P.color → C.layer`, `P.depth → C.layerDepth`, `G.posW → C.posW`, scene colour →
`C.src`, DepthComposite `alphaMode: "additive"` for glowing particles (`premultiplied` for opaque ones).

## Model

**Events and slots.** A continuous stream emits `rate` particles per second. Particle k is born at
`b_k = (k + u_k) / rate` and lives `L_k = lifetime · (1 − lifetimeVariation · u)`. At time t only the particles
`n − j`, `j = 0 … ceil(rate · lifetime)`, can be alive, where `n = floor(t · rate)`. Stream slot j therefore holds
particle `n − j`. The host computes n and `t − n / rate` in float64, so the shader works only with small ages. Each
burst e at `burstTimes[e]` adds `burstCount` slots. It draws its random numbers with its own event seed `burstSeeds[e]`
(default `hash(seed, e)`), so re-seeding one burst leaves every other particle unchanged. All random numbers are H09
`seededUniform(eventSeed, index, stream)`. A particle's identity hash keys the render passes' own randoms
(`seededUniform(identity, 0, stream ≥ 32)`).

**Shapes** (in the emitter frame: world space, or the bound instance's current world matrix):
`Point` at `position`; `Box` uniform in `position ± boxHalfExtent`; `MeshSurface` uniform over the surface of mesh
instance `instance`. For MeshSurface the instance's world-space triangle areas are prefix-summed on the GPU each frame
(one thread, fixed order). A triangle is picked by binary search, and the point in it uses Turk's barycentrics
`(1 − √r1, √r1 (1 − r2), √r1 r2)`. The launch direction is uniform in the cone of half-angle `spreadAngle` around
`axis`, or around the face normal for MeshSurface. The speed is `speed · (1 ± speedVariation)`.

**Motion** (closed form of `dv/dt = g + k (w − v)`, the local wind w pulling with drag rate k, plus a per-particle
wobble):

    x(a) = x0 + v0 T(a) + w (a − T(a)) + g S(a) + A (sin(ω_c a + φ_c) − sin φ_c)
    v(a) = v0 E(a) + w (1 − E(a)) + g T(a) + A ω_c cos(ω_c a + φ_c)
    E = exp(−k a),  T = (1 − E) / k,  S = (a − T) / k   (cubic series for k a < 0.01; drag 0 = ballistic)

**Sprites** (the pass): a soft disc `(1 − s²)²` with world diameter `lerp(size, sizeEnd, life) · 2^(sizeVariation (2u − 1))`.
Its radius is clamped to [0.75, `maxSpriteRadius`] px, and its coverage scales down below the minimum. The colour is
`lerp(colour, colourEnd, life) · brightness`, and the opacity fades in over the first `fadeIn` and out over the last
`fadeOut` of the life. Each sample is depth-tested against posW with `saturate((sceneDepth − depth) / softDepthFade)`
(a hard test at 0).

## Parameters

Emitter (shared by every pass built on the hook):

| Property | Range | Default | Effect |
|---|---|---|---|
| `time` | [0, 86400] s | 0 | Evaluation time; also `setTime(seconds)`. |
| `seed` | uint32 | 0 | Stream seed and default burst seeds. |
| `shape` | `Point`, `Box`, `MeshSurface` | `Point` | Emission shape. |
| `instance` | −1 or instance index | −1 | Bound scene instance (node binding / mesh); −1 = world space. Checked against the scene at execute. |
| `position` | 3 × [−1e4, 1e4] | (0, 0, 0) | Emitter origin in the emitter frame. |
| `boxHalfExtent` | 3 × [0, 1e4] | (0.5, 0.5, 0.5) | Box half extent. |
| `axis` | 3 × [−1, 1], non-zero | (0, 1, 0) | Launch axis (Point, Box). |
| `spreadAngle` | [0, 180]° | 20 | Launch cone half-angle. |
| `speed`, `speedVariation` | [0, 1000] units/s, [0, 1] | 1.5, 0.2 | Launch speed and spread. |
| `rate` | [0, 10000] /s | 64 | Continuous emission rate (0 = bursts only). |
| `lifetime`, `lifetimeVariation` | [0.001, 100] s, [0, 1] | 2, 0.3 | Longest lifetime and its spread. |
| `burstTimes` | ≤ 8 × [0, 86400] s | [] | Burst events. |
| `burstSeeds` | empty or one uint32 per burst | [] | Per-event seeds. |
| `burstCount` | [0, 65536] | 0 | Particles per burst. |
| `gravity` | 3 × [−1000, 1000] | (0, −9.81, 0) | Acceleration. |
| `wind` | 3 × [−100, 100] units/s | (0, 0, 0) | The emitter's local wind. |
| `drag` | [0, 100] /s | 0.5 | Relaxation rate towards the wind. |
| `turbulence`, `turbulenceFrequency` | [0, 10] units, [0, 20] Hz | 0, 1 | Wobble amplitude and mean frequency. |

`rate · lifetime + burstTimes · burstCount` must stay within 262144 slots.

Sprite (this pass): `size` 0.03 and `sizeEnd` 0.01 ([0, 10] units), `sizeVariation` 0.5 ([0, 4] octaves), `colour`
(1, 0.8, 0.5) and `colourEnd` (1, 0.3, 0.1) (3 × [0, 1]), `brightness` 1 ([0, 64]), `opacity` 1 ([0, 1]), `fadeIn` 0.05
and `fadeOut` 0.3 ([0, 1], sum ≤ 1), `softDepthFade` 0.05 ([0, 100] units), `maxSpriteRadius` 16 ([1, 32] px), `near`
0.05 ([0.001, 10] units). Updates go through the shared `PropertyReader` and are applied atomically: the whole update is
validated first, enums are read by name, and unknown names are rejected.

## Determinism

There is no history, no wall clock and no integrated state. The records are a pure function of the settings (time and
seeds included) and of the bound instance's current pose. The layer also depends on the camera and posW. The MeshSurface
CDF is summed by one thread in a fixed order, and splats use 16.16 fixed-point integer atomics, so nothing depends on
thread order. GPU tests check that:

- time t after t − 2 and t − 1 equals t rendered directly;
- fresh graphs repeat bitwise;
- cold equals consecutive under every cut method, including none.

Identity: no particles or `opacity` 0 gives an empty layer, which DepthComposite passes through bit for bit.

## Cost

Per frame:

- one evaluation thread per slot;
- for MeshSurface, one thread per triangle plus a serial prefix sum over the instance's triangles (linear in the
  triangle count; meant for emitter meshes up to some ten thousand triangles);
- one splat thread per slot, each covering at most (2 `maxSpriteRadius` + 1)² pixels.

Memory: 64 bytes per slot, 4 bytes per triangle and 20 bytes per pixel. GPU time has not been measured yet.

## Limits

- A mesh-surface or node-bound emitter evaluates every live particle's birth with the instance's **current** pose.
  Particles born earlier move with the instance rather than staying where they were emitted, which is the price of
  carrying no history. The alternative would be a documented history ring (H04), which this hook does not use.
- Skinned meshes emit from their posed triangles, through the scene's vertex buffers. Bone-attached emission (H10
  animation-node pose) is not merged; bind to the node's instance instead.
- Burst particles of one event share their birth time. The stream's birth jitter is within one slot (1 / rate).
- The wind is per emitter and constant; there is no spatial wind field and no collision. Depth interaction is limited to
  the soft depth test (ParticleLayer keeps its screen-space collision).
- The 16.16 accumulators overflow beyond about 65535 / (colour × brightness) full-coverage sprites in one pixel.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. References (algorithms, not
code): Turk, "Generating Random Points in Triangles", Graphics Gems (1990); Duff et al., "Building an Orthonormal Basis,
Revisited", JCGT (2017). Random numbers use the project's H09 seeded hash. Wicked Engine (MIT) was the catalogue's
particle reference; no code was taken from it.
