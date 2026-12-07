# Time, Camera, and Deformation Render-Graph Nodes (A418 / D146)

To eliminate hidden driver side channels (`v2r/frame-controls.ts` property overwrites, `stepSeq.shake`,
`stepSeq.shutter`, `stepSeq.deformation`, and per-frame `setCamera` optics) for v2 items while keeping frozen
v1 replay bit-identical, time, camera, and world-bend effects are first-class render-graph nodes wired through
explicit graph edges.

## Design Rules

1. **Explicit graph clock (`clock` edge):** `FrameClock`, `HitStopClock`, and `MultiClockShutter` publish
   per-execution `FrameClockState` into `renderData.executionDictionary` keyed by their `clock` output texture.
   Downstream passes with an optional `clock` input validate per-execution provenance (rejecting forged or stale
   textures) and fall back to their own `time` / `frameIndex` properties when unwired (preserving v1 replay).
   When a graph contains a `FrameClock` node, `v2r/frame-controls.ts` updates `FrameClock` and stops overwriting
   downstream pass properties.
2. **Ordering via graph edges (no hard-coded pass order):**
   - Camera nodes (`CameraEdit`, `DollyZoom`, `CameraShake`) chain via `inCameraState -> cameraState` and wire
     into `GBufferRaster.cameraState`, `PathTracer.cameraState`, `CascadedShadowMap.cameraState`,
     `ForwardAlphaBlend.cameraState`, `DeferredLighting.cameraState`, `DepthOfField.cameraState`,
     `SpatialFocusField.cameraState`, and `ApertureBokeh.cameraState`.
   - `WorldBend` chains via `inDeformState -> deformState` and wires into `GBufferRaster.deformState`,
     `PathTracer.deformState`, `CascadedShadowMap.deformState`, and `ForwardAlphaBlend.deformState`.
3. **Owned-only baseline restoration & isolation:**
   - `Scene.importedBaseline.camera` exposes a documented read-only snapshot of the imported camera.
   - Before the first camera-node or `WorldBend` mutation in an execution, `Scene` captures the pre-chain
     live state (`ownedCameraBeforeChain` / `ownedDeformationBeforeChain`).
   - At outermost `RenderGraph.execute()` (`gExecuteDepth === 0`), `Scene.restoreOwnedCameraEdit()` (before
     `camera.beginFrame()`) and `Scene.restoreOwnedDeformationEdit()` restore only state owned by prior edit
     nodes — preserving unrelated live/API camera or deformation edits and guaranteeing clean isolation when
     nodes are removed or an unedited graph executes on the same `Scene`.

## Nodes

### 1. `FrameClock` (`Clock/FrameClock.ts`)
Publishes explicit frame timing as a graph input.

| Property | Type | Default | Range / Notes |
|---|---|---|---|
| `frameIndex` | integer | `0` | `[0, 0xffffffff]` |
| `frameRate` | number | `24` | `(0, 1000]` fps |
| `presentationTime` | number (opt) | `frameIndex / frameRate` | `[-1e7, 1e7]` s |
| `sourceTime` | number (opt) | `presentationTime` | `[-1e7, 1e7]` s |
| `previousSourceTime` | number (opt) | `resetMotion ? sourceTime : sourceTime - 1/frameRate` | `[-1e7, 1e7]` s |
| `previousPresentationTime` | number (opt) | `resetMotion ? presentationTime : presentationTime - 1/frameRate` | `[-1e7, 1e7]` s |
| `resetMotion` | boolean | `false` | True on cuts |

- **Output:** `clock` (`1×1 RGBA32Float` + per-execution `FrameClockState`).

### 2. `HitStopClock` (`Clock/HitStopClock.ts`)
Wraps `HitStopTimeline`. Holds `sourceTime` across hit-stop events while `presentationTime` and `frameIndex` keep advancing.

| Property | Type | Default | Range / Notes |
|---|---|---|---|
| `enabled` | boolean | `true` | Bypass passes upstream clock through |
| `frameRate` | number | `24` | Used when `inClock` is unwired |
| `frameCount` | integer | `240` | `[1, 1_000_000]` |
| `frameIndex` | integer | `0` | Used when `inClock` is unwired |
| `seed` | integer | `0` | `[0, 0xffffffff]` |
| `events` | `{ frame, holdFrames }[]` | `[]` | Disjoint, ordered, contained in `[0, frameCount)` |
| `cutFrames` | `number[]` | `[]` | Shot cut frames |

- **Inputs:** `inClock` (optional). **Output:** `clock`.

### 3. `MultiClockShutter` (`Clock/MultiClockShutterNode.ts`)
Wraps `MultiClockShutter`. Emits per-sub-sample `presentationTime`, `sourceTime`, previous times, and box-filter weight.

| Property | Type | Default | Range / Notes |
|---|---|---|---|
| `enabled` | boolean | `true` | Bypass passes upstream clock through |
| `shutterAngleDegrees` | number | `180` | `[0, 360]`; `0` forces 1 sub-sample |
| `subSampleCount` | integer | `8` | `[1, 256]` |
| `subSampleIndex` | integer | `0` | `[0, effectiveSubSampleCount - 1]` |
| `position` | `"Start" \| "Center" \| "End"` | `"Center"` | Shutter placement around frame time |
| `distribution` | `"Uniform" \| "Stratified"` | `"Uniform"` | Sub-sample placement |
| `jitterSeed` | integer | `0` | Used when `distribution === "Stratified"` |
| `frameRate` | number | `24` | Used when `inClock` is unwired |
| `frameIndex` | integer | `0` | Used when `inClock` is unwired |
| `sourceTimeKeys` | `{ presentation, source }[]` | `[]` | Optional piecewise-linear source clock |

- **Inputs:** `inClock` (optional). **Output:** `clock`.
- **Wired-clock anchoring & `sourceTimeKeys` precedence:**
  - When `inClock` is wired, `shutterOpenTime`, `shutterCloseTime`, `presentationTime`, and `previousPresentationTime`
    are anchored to `inClock.presentationTime` and `inClock.previousPresentationTime` (not raw `frameIndex / frameRate`),
    and `resetMotion` follows `inClock.resetMotion`.
  - **Precedence:** if `sourceTimeKeys` is non-empty, it explicitly maps the anchored `presentationTime` (and
    `previousPresentationTime`) to `sourceTime` and takes precedence over `inClock.sourceTime`. If `sourceTimeKeys`
    is empty (default), `sourceTime` and `previousSourceTime` are anchored directly to `inClock.sourceTime` /
    `inClock.previousSourceTime` (scaling open-shutter offsets by the upstream clock's local source/presentation rate,
    which is `0` during a `HitStopClock` hold). With `shutterAngleDegrees = 0`, the published presentation/source
    current and previous times match `inClock` identically.

### 4. `CameraEdit` (`Camera/CameraEdit.ts`)
Non-destructive camera pose and optics override.

| Property | Type | Default | Range / Notes |
|---|---|---|---|
| `enabled` | boolean | `true` | |
| `origin`, `target`, `up` | `[number, number, number]` (opt) | scene camera | Must be nondegenerate |
| `fov`, `fovY`, `focalLength` | number (opt) | scene camera | At most one may be specified |
| `depthRange` | `[near, far]` (opt) | scene camera | `0 < near < far` |
| `projectionShift` | `[x, y]` (opt) | scene camera | NDC offset |
| `focalDistance` | number (opt) | scene camera | `>= 1e-6` |
| `apertureRadius` | number (opt) | scene camera | `>= 0` |

- **Inputs:** `inCameraState` (optional). **Output:** `cameraState`.

### 5. `CameraShake` (`Camera/CameraShakeNode.ts`)
Wraps `CameraShake`. Layers deterministic 6-DoF impact shake on top of the current/upstream camera pose using `clock.presentationTime` (so shake stays live during hit-stop holds).

- **Properties:** `enabled`, `time`, `seed`, `focalLengthKick`, `maxima`, `events`.
- **Inputs:** `clock` (optional), `inCameraState` (optional). **Output:** `cameraState`.

### 6. `DollyZoom` (`Camera/DollyZoomNode.ts`)
Wraps `DollyZoom`. Scales focal length in proportion to target distance along authored `positionKeys` / `targetKeys` / `upKeys` on `clock.presentationTime`.

- **Properties:** `enabled`, `time`, `positionKeys`, `targetKeys`, `upKeys`, `interpolation`, `referenceFocalLength`, `referenceTime`, `minimumFocalLength`, `maximumFocalLength`.
- **Inputs:** `clock` (optional), `inCameraState` (optional). **Output:** `cameraState`.

### 7. `WorldBend` (`Deformation/WorldBendNode.ts`)
Wraps the `WorldBend` preset + `ConsistentDeformationStage`. Evaluates `sourceTime` and `previousSourceTime` from `clock` (or `time` / `previousTime` when unwired) and poses the scene before downstream geometry passes connected to `deformState`.

- **Properties:** `enabled`, `time`, `previousTime`, `angleCurve`, plus all `WorldBend` preset properties (`angleDeg`, `bendLength`, `pivot`, `direction`, `up`, `side`, `region`, `bandHalfWidth`, `bandFalloff`).
- **Inputs:** `clock` (optional), `inDeformState` (optional). **Output:** `deformState`.

## Catalogue Effects Closed (NS -> C)

- `camera-shake` -> `CameraShake` (+ `FrameClock`)
- `dolly-zoom` -> `DollyZoom` (+ `FrameClock`)
- `hit-stop-timeline` -> `HitStopClock` (+ `FrameClock`)
- `multi-clock-shutter` -> `MultiClockShutter` (+ `FrameClock`)
- `world-bend` -> `WorldBend` (+ `FrameClock`)
- Camera optics side channel (`aperture-bokeh`, `spatial-focus-field`, `thin-lens` / `depth-of-field`) -> `CameraEdit`
- Driver `time` / `frameIndex` property overwrites (`impact-frames`, `motion-speed-lines`, `block-motion-datamosh`, etc.) -> `FrameClock.clock`
