# LitDustMotes

Drifting dust whose brightness follows the scene's light (catalogue V08): motes glow inside a light shaft or a spot
cone, go dark in shadow, and twinkle as tumbling flakes catch the light. Each mote scatters the visibility light with
the same light data as FroxelFog: the visibility service (shadow map or BVH ray), the scene light's
`evalLightApproximate` (spot cone and point falloff included), `lightColor × lightIntensity`, a Henyey-Greenstein phase
and an isotropic ambient term. Motes therefore agree with froxel fog lit by the same light. The output is a colour +
depth layer for DepthComposite (`alphaMode: "additive"`).

Source: `packages/render-passes/src/Particles/LitDustMotes.ts` (pass), `LitDustMotesModel.ts` (settings and CPU
reference `moteRadiance`), `LitDustMotes.cs.slang` (kernels). The motes come from the emitter-binding hook (H08,
`ParticleEmitter.ts`). By default this is a 4 × 2 × 4 m box emitting 200 motes per second that live 10 s, with a slow
local wind and a turbulence wobble.

## Inputs and outputs

| Name | Kind | Format | Meaning |
|---|---|---|---|
| `posW` | input, optional | RGBA32Float | Scene world position (depth test). |
| `shadowMap` | input, optional | depth | `CascadedShadowMap.shadowMap`, for `visibility: "ShadowMap"`. Without it ShadowMap falls back to None, as in DeferredLighting. |
| `color` | output | RGBA32Float | rgb = Σ mote radiance × weight (premultiplied), a = min(1, Σ weights). |
| `depth` | output, optional | RGBA32Float | r = nearest mote view depth; 3.4e38 where there is none. |

## Model

    radiance = brightness · albedo · (ambient + V · Li · lightColor · lightIntensity · (HG(dot(v, L), g) + glint · G))

`Li` and `L` are the visibility light's radiance and direction at the mote. That light is the shadow-map light in
ShadowMap mode, else `lightIndex`, with −1 meaning the first directional light. `V` is its visibility at the mote:
shadow-map PCF or one BVH ray, with no normal offset since a mote is a point in the medium. `v` is the direction from the
camera to the mote. The phase is `HG(cos, g) = (1 − g²) / (4π (1 + g² − 2 g cos)^1.5)`.

**Twinkle.** Each mote's flake normal `n(a)` tumbles with its age. Its polar angle is `θ0 + ω1 a` and its azimuth
`φ0 + ω2 a`, with per-mote rates in [0.5, 1.5] × `tumbleRate`. The glint lobe is `G = |dot(h, n)|^glintSharpness`, with
`h = normalize(L − v)`. Because G is multiplied by V, flakes only glint inside the shafts. As a mote drifts across a
shadow boundary it switches between lit and ambient-only, which is the shaft flicker.

The lighting runs in its own kernel per mote (scene defines + `VIS_MODE`) and writes one float4 per slot. The splat is
the same program for every visibility mode: soft disc sprites, soft depth test, 16.16 fixed-point atomics.

## Parameters

Emitter: the hook's parameters (`docs/particle-emitter-bindings.md`), with the dust defaults above.

| Property | Range | Default | Effect |
|---|---|---|---|
| `visibility` | `None`, `ShadowMap`, `RayTraced` | `RayTraced` | Light visibility per mote. |
| `lightIndex` | [−1, 255] | −1 | Light to scatter (−1 = first directional). |
| `lightColor`, `lightIntensity` | 3 × [0, 1], [0, 1000] | (1, 1, 1), 1 | Light tint and scale (FroxelFog's names). |
| `anisotropy` | [−0.95, 0.95] | 0.6 | HG g (> 0 forward scattering). |
| `ambient` | 3 × [0, 100] | (0.01, 0.01, 0.012) | Isotropic radiance. |
| `albedo` | 3 × [0, 1] | (0.9, 0.85, 0.8) | Mote scattering albedo. |
| `brightness` | [0, 64] | 1 | Layer radiance multiplier. |
| `glint`, `glintSharpness`, `tumbleRate` | [0, 64], [1, 4096], [0, 20] Hz | 4, 64, 0.5 | Tumbling-flake glints. |
| `size`, `sizeVariation` | [0, 1] units, [0, 4] octaves | 0.003, 0.5 | Mote diameter and spread. |
| `opacity` | [0, 1] | 1 | Peak coverage. |
| `softDepthFade` | [0, 100] units | 0.05 | Soft depth test (0 = hard). |
| `maxSpriteRadius`, `near` | [1, 32] px, [0.001, 10] | 4, 0.05 | Cost bound and near cut. |

Updates go through the shared `PropertyReader` and are applied atomically, with enums read by name.

## Determinism

There is no history. The layer is a pure function of the settings (time and seeds included), the scene's lights and
geometry, the camera and posW. GPU tests check that:

- fresh graphs repeat bitwise;
- t after earlier times equals t rendered directly;
- cold equals consecutive under every cut method.

Identity: no particles or `opacity` 0 gives an empty layer that DepthComposite passes through bit for bit.

## Cost

Per slot:

- one hook evaluation thread;
- one lighting thread (one shadow-map PCF lookup or one BVH ray);
- one splat thread covering at most (2 `maxSpriteRadius` + 1)² pixels.

Memory: 16 bytes per slot of radiance and 20 bytes per pixel of accumulators. GPU time has not been measured yet.

## Limits

- One light: the visibility light. FroxelFog's `otherLights` term is not mirrored.
- Motes are not attenuated by the fog between them and the camera.
- Visibility is evaluated at the mote centre, so a mote is either in or out of a shadow, and the shadow map's PCF and
  resolution soften the edges.
- Point lights with a penumbra use the scene's own smooth cone falloff. The CPU reference covers cones without a penumbra.
- The glint is a single specular lobe of a tumbling flat flake, not a measured dust BRDF.

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. Phase function after Henyey and
Greenstein (ApJ 1941), in the same form as FroxelFog's `hgPhase`. The light data and visibility come from the
repository's FroxelFog and VisibilityService.
