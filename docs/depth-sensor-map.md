# Depth sensor map

`DepthSensorMap` writes the metric depth image of an embodied depth sensor: a depth camera (structured light, stereo,
ToF "Z image") that reports view depth, or a range sensor (LiDAR range image, radial ToF) that reports the distance from
the eye to the hit. It adds no depth path of its own. It reads DepthWrite's `depthLinear` (see
[depth-write.md](depth-write.md)), so every DepthWrite source works: V-buffer, raster NDC depth, or a layer's view depth.
An optional grey visualisation is written to a separate output and is never data.

## Inputs and outputs

| Field | Format | Meaning |
|---|---|---|
| `viewDepth` (in) | any float, first channel | View depth, normally `DepthWrite.depthLinear`; required when a scene is set |
| `depth` (out) | R32Float | Metric depth in scene units (metres), in the selected `mode`; +inf on background and "no return" |
| `visualization` (out, optional) | RGBA8Unorm | Grey ramp of `depth`: white at `visNear`, black at `visFar`, alpha 1; background (0, 0, 0, 0) |

All textures have the graph's default size; a size mismatch throws.

| Property | Values / default | Meaning |
|---|---|---|
| `mode` | `ViewDepth`, `RayDistance` / `ViewDepth` | Reported convention, by name |
| `maxRange` | 0 or (0, 1e9] / 0 | Returns whose reported value is greater than `maxRange` become +inf ("no return"); 0 = no limit |
| `visualization` | `Linear`, `Log`, `InverseDepth` / `Linear` | Grey mapping between `visNear` and `visFar` |
| `visNear` | [1e-6, 1e9] / 0.1 | Depth shown white (the camera's default near plane) |
| `visFar` | [1e-6, 1e9], > `visNear` / 100 | Depth shown black |

Properties are read through the shared `PropertyReader`: enums by name only, numbers finite and in range, unknown names
rejected, `visNear` < `visFar` checked as float32. An invalid update throws and leaves the pass unchanged.

```ts
graph.addPass(createPass(device, "DepthWrite", { source: "VBuffer" }), "Depth");
graph.addPass(createPass(device, "DepthSensorMap", { mode: "RayDistance", maxRange: 30, visualization: "Log" }), "Sensor");
graph.addEdge("GBuffer.vbuffer", "Depth.vbuffer");
graph.addEdge("Depth.depthLinear", "Sensor.viewDepth");
graph.markOutput("Sensor.depth"); // r32float data; Sensor.visualization only for viewing
```

## Conventions

- **ViewDepth** is the distance in front of the eye along the camera forward axis, `d = -z_view = clip w`, the value of
  DepthWrite `depthLinear`. Without a range limit, `depth` is `depthLinear` bit for bit, background included.
- **RayDistance** is the Euclidean distance from the eye to the hit, `r = d · sqrt(sx² + sy² + 1)`. The terms are
  `sx = (nx + P02) / P00` and `sy = (ny + P12) / P11`, where `(nx, ny)` is the pixel-centre NDC (y up) and `P` is the
  camera's current projection matrix (`Matrix.ts perspective()`). `P02` and `P12` carry the camera jitter, so the ray
  passes through the point the rasteriser sampled. `DepthSensorMath.ts` is the float32 CPU reference.
- **Background** is +inf: DepthWrite background (`depthLinear` = +inf), any view depth that is not finite or not
  positive, and, with `maxRange` > 0, every return whose reported value (view depth or ray distance, per `mode`) is
  greater than the float32 value of `maxRange`. `maxRange` itself is still a return. `isinf(depth)` is an exact test.
  The two modes drop different pixels at the same `maxRange`, as two real sensors with these conventions would.
- **Visualisation** levels (clamped to [0, 1], 1 = white):
  `Linear` `1 − (r − near) / (far − near)`; `Log` `1 − ln(r / near) / ln(far / near)` (equal depth ratios, equal
  steps); `InverseDepth` `(1/r − 1/far) / (1/near − 1/far)` (disparity-like). RGB hold the level, alpha is 1.
  Background is transparent black, so it cannot be confused with the far end of the ramp.
- Without a scene there is no camera: `depth` is +inf everywhere and `visualization` transparent black.

## Precision

| Quantity | Bound | Measured (vp04, RTX A6000, driver 610.57.04) |
|---|---|---|
| ViewDepth against `depthLinear` | bit for bit | bit for bit |
| ViewDepth / RayDistance against a float64 ray cast, fronto-parallel walls at 2 m and 6 m | 2e-5 relative | ≤ 2.3e-7 |
| Both modes against the ray cast of the stylize scene's floor and boxes | 2e-5 relative + 1/32 of the per-pixel depth change | 4.9e-5 relative on the grazing floor, ≤ 0.09 of the bound |
| `rayDistanceFactor` against the camera's inverse projection (CPU, jittered) | 8 float32 steps | passes |
| Visualisation against the CPU level | 1 step of 8 bits | ≤ 0.56 steps |

The extra term on tilted surfaces comes from the rasteriser, not from this pass. Vertices are snapped to a sub-pixel grid
(1/256 px), which moves a tilted surface's depth at the pixel centre by a fraction of its per-pixel change.

## Determinism, cost and limits

No randomness, no history, no time input: the same view depth and camera give the same bits. The GPU tests cover fresh
graphs, repeated executes and cold against consecutive renders (stateless, so they agree even without a cut). Cost: one
compute dispatch (16 × 16 groups), a few ALU operations per pixel. Memory: the outputs only.

Limits:

- Perspective cameras only (the engine camera has no orthographic mode).
- No sensor noise, dropout or multipath here. Image-sensor noise belongs to the items stack's SensorNoise, range jitter
  and dropout to the LiDAR pass. This pass is the exact ground-truth image.
- Rays go through pixel centres only; no lens distortion and no per-pixel footprint (`depthLinear` is one sample per
  pixel).
- The depth is metric in scene units; a scene authored in other units reports those units.

Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. No external
reference was used beyond the engine's own projection (`Matrix.ts perspective()`, camera jitter in `Camera.ts`) and
DepthWrite.
