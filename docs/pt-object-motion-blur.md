# PathTracer Object Motion Blur (A409 / G63)

Path-traced object motion blur following Blender/Cycles semantics as a first-class render-graph capability
on `PathTracer`, driven by explicit graph clock edges (`FrameClock` / `HitStopClock` / `MultiClockShutter`).

## Properties on `PathTracer`

| Property | Type | Default | Range / Notes |
|---|---|---|---|
| `objectMotionBlur` | boolean | `false` | Matches Cycles `render.use_motion_blur`; traces primary rays at per-path `rayTime` |
| `shutterTime` | number | `0.5` | `[0, 1]` (fraction of frame duration; `0.5` = 180° shutter, Cycles default) |
| `shutterPosition` | `"Center" \| "Start" \| "End"` | `"Center"` | Placement of open shutter around frame time (Cycles default: `"Center"`) |
| `motionSteps` | odd integer | `3` | Odd integer in `[3, 65]` so one key falls on frame time; even values are rejected |

- **Explicit `clock` input:** optional `PathTracer.clock` accepts `FrameClock.clock`, `HitStopClock.clock`, or
  `MultiClockShutter.clock` (validated per execution via `renderData.executionDictionary`). When `clock.resetMotion`
  is true (camera cut) or the upstream source rate is zero (`HitStopClock` hold), the shutter collapses to zero
  span. For `MultiClockShutter` with non-affine piecewise `sourceTimeKeys` (speed ramps or turnarounds such as
  `0 → 1 → 0`), `sampleShutterSourceTime(u)` preserves the presentation-to-source mapping by evaluating the curve
  at all `motionSteps` evenly spaced presentation-time points `u = s / (motionSteps - 1)` across
  `[shutterOpenTime, shutterCloseTime]` (increase `motionSteps` for sharper interior curvature).
- **Primary visibility (A5):** like `cameraShutter`, `objectMotionBlur` traces its own primary rays at `rayTime`
  and explicitly refuses connected `vbuffer`, `viewW`, `mvec`, `wetnessMap`, or `wetNormal` inputs.

## Kernel Architecture (A1–A7)

- **Scene-content gating:** `SCENE_HAS_MOTION_BLUR=1` is defined only when `objectMotionBlur` is enabled and at
  least one mesh moves across the shutter. When omitted (off or static scene), the shader defines, WGSL, and BVH
  are byte-identical to `main`.
- **Merged BVH storage (zero extra storage buffers):** motion headers, per-step Cycles `DecomposedTransform` polar
  decompositions (rigid instances: 64 B/step/instance — unit quaternion + full 3×3 scale/shear + translation),
  tightly packed per-step world positions, smooth normals, and tangents (deforming meshes: 40 B/vertex/step), and
  the emissive triangle map are appended inside `webfalcorBvhNodes`.
- **Rigid vs. deforming motion (A2, A3, A4):**
  - Rigid node-animated instances interpolate polar-decomposed transforms (`T` lerp, `R` shortest-path slerp,
    full 3×3 scale/shear `S` lerp, preserving non-uniform parent scale × child rotation shear) at `rayTime` during
    traversal and shading (`posW`, `faceNormalW`, `normalW`, `tangentW`), with 128-step swept BVH bounds enclosing
    rotation arcs.
  - Deforming meshes (skin, morph, vertex cache, `WorldBend`, physics poses) linearly interpolate per-step
    world positions, smooth normals, and Gram-Schmidt re-orthonormalized tangents at `rayTime`, with union BVH bounds.
- **Moving mesh emitters (A6):** `gScene.getEmissiveTriangleAtTime(triIdx, rayTime)` evaluates moving emissive
  triangles at the path's `rayTime` for both NEE and MIS PDF evaluation so NEE and BSDF sampling stay unbiased.
- **Explicit time on every BVH caller (A7):** `traverseBvh` / `traverseBvhFiltered` require an explicit
  `rayTime` parameter (no default); non-motion callers pass `defaultFrameMotionTime()`.
