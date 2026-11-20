# V2R item driver: frame hooks (v2r-stack/3.1)

Three optional fields of a `stepSeq` frame let item clips use the time-based features of stack/3 that the
driver could not reach before. All of them are opt-in: a frame without them renders exactly as on stack/3,
so stack/3 items replay bit-identically.

| field | effect | code |
|---|---|---|
| `frameIndex` | Sets the `frameIndex` property of every pass that has one (BlockMotionDatamosh, ImpactFrames, MotionSpeedLines) before the frame executes. Without it those passes keep their graph value, so a datamosh clip was all I-frames. | `v2r/frame-controls.ts` `sampleFrame` |
| `shake` (+ `presentationTime`) | Layers event camera shake (`CameraShakeOptions`, events in presentation seconds) on the frame's explicit `camera`. Outside every event the camera is exactly the item camera. `presentationTime` defaults to the frame's scene `time`. | `v2r/item-camera.ts` |
| `shutter` | Renders the frame as multi-clock shutter sub-samples and returns the box-accumulated readbacks as `rgba32float`. Needs `frameIndex`; takes cameras and scene times from the request instead of `camera`/`time`. | `v2r/shutter-frames.ts` |

```python
from client import seq_begin, seq_step

seq_begin(ir, 384, 384)
for frame in range(24):
    seq_step(["OUT.dst"], camera=cameras[frame], time=times[frame], cut=frame == 0, frame_index=frame,
             presentation_time=frame / 24, shake={"events": [{"time": 0.4, "strength": 1}], "seed": 7})
```

## Shutter request

```json
{"frameRate": 24, "shutterAngleDegrees": 180, "subSampleCount": 8, "position": "center",
 "sourceTimes": [{"presentation": -0.0417, "source": 1.9583}, {"presentation": 1.0, "source": 3.0}],
 "cameras": [{"time": -0.0417, "camera": {"origin": [0, 1.6, 3.9], "target": [0, 1.4, 0], "fov": 42}}, "..."]}
```

- `sourceTimes` is the scene time over presentation time (piecewise linear), `cameras` the item camera over
  presentation time (interpolated component-wise). Both must cover every open shutter interval: with a
  centred shutter, add one key before the first and after the last frame. Uncovered frames throw instead of
  clamping, which would freeze the motion silently.
- Scene animation and pass `time` follow the source clock (a slow-motion clip blurs its scene less), the camera
  keys and the shake follow the presentation clock (the camera pan keeps its full blur). The binding is fixed:
  the other combinations would look keys of one time domain up at times of the other.
- A 0-degree shutter renders one sample at the frame time: bit-identical to the plain frame.
- Readbacks in `rgba32float`, `rgba16float` and `rgba8unorm` are accumulated in double precision; sRGB formats
  are rejected. Temporal passes see each sub-sample as one more execution of the same `frameIndex`, so use the
  shutter with stateless graphs.

Tests: GPU suite `tests/gpu/suites/v2r-frame-hooks.gpu.test.ts` (filter `V2RFrameHooks`).
