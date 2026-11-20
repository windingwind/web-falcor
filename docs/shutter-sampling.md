# Multi-clock shutter sampling

`MultiClockShutter` turns one `ShotTimeline` frame into motion-blur sub-samples
and evaluates several named clocks at each of them. A speed ramp or hit-stop
slows the character clock while the camera, particles or screen effects keep
presentation time, and fixed-step solvers advance whole steps. Every sub-sample
reports each clock's time, its previous time and the delta between them, so
previous poses (motion vectors, solver state) stay consistent. The caller owns
rendering and accumulation: render each sub-sample once and sum it with its
weight. Motivation: speed ramps such as Inception (2010) and Wonder Woman (2017),
and continuous slow motion with fast elements such as OK Go's "The One Moment" (2016).

```ts
import {
    HitStopTimeline, MultiClockShutter, ShutterPlayback, ShutterClockKind,
    ShotDiscontinuity, applyShutterSubSample,
} from "@web-falcor/falcor";

const shutter = new MultiClockShutter({
    timeline: new HitStopTimeline({ frameRate: 24, frameCount: 96, events: [{ frame: 40, holdFrames: 6 }] }),
    shutterAngleDegrees: 180,
    subSampleCount: 8,
    clocks: {
        character: { kind: ShutterClockKind.Source },        // follows the ramp / hit-stop
        camera: { kind: ShutterClockKind.Presentation },     // keeps moving during the hold
        cloth: { kind: ShutterClockKind.FixedStep, stepsPerSecond: 120, drivenBy: "character" },
    },
});
const playback = new ShutterPlayback(shutter);
const frame = playback.sample(frameIndex);
if (frame.discontinuity !== ShotDiscontinuity.None) {
    resetGraphHistory(graph); // from @web-falcor/render-passes
    cloth.reset();
    const replay = frame.clocks.cloth.fixedStep!.replayFromCut;
    for (let step = replay.begin; step < replay.end; step++) cloth.step(step);
}
for (const subSample of frame.subSamples) {
    const steps = subSample.clocks.cloth.steps!;
    for (let step = steps.begin; step < steps.end; step++) cloth.step(step);
    applyShutterSubSample(scene, frame, subSample.index, {
        sceneClock: "character",
        camera: { clock: "camera", control: cameraAnimation }, // e.g. a CameraAnimation
    });
    graph.execute(renderContext);
    accumulate(graph.getOutput("Out"), subSample.weight);
}
```

## Parameters

| Option | Range / default | Meaning |
|---|---|---|
| `timeline` | `ShotTimeline` or `HitStopTimeline` | Frames, cuts and the source-time curve (`sourceTimeAt`). |
| `shutterAngleDegrees` | [0, 360], default 180 | Open part of each frame. 0 is one instantaneous sample at the frame time, whatever `subSampleCount` says. |
| `position` | `ShutterPosition.Start`, `Center` (default), `End` | Open interval `[t, t+o)`, `[t-o/2, t+o/2)` or `[t-o, t)`, as Blender's motion-blur position. |
| `subSampleCount` | integer [1, 256] | Renders per frame. |
| `distribution` | `ShutterDistribution.Uniform` (default), `Stratified` | Stratum midpoints, or one seeded random time per stratum. |
| `jitterSeed` | uint32, required by and only allowed with `Stratified` | `seededUniform(jitterSeed, frameIndex, subSampleIndex)`; independent of the timeline seed. |
| `clocks` | at least one named clock | See below. Names are typed: `frame.clocks.character` is checked at compile time. |

Weights are a box filter: each sub-sample has `1 / count`, summing to one.

## Clocks

- `Presentation`: presentation time (camera tracks, particles, screen effects).
- `Source`: `timeline.sourceTimeAt(t)`, the same curve `ShotTimeline.sample` uses; nothing is copied.
- `Curve`: an independent `ScalarCurve` from presentation time to the clock's time.
- `FixedStep`: a solver driven by a `Presentation`, `Source` or `Curve` clock at `stepsPerSecond`.
  Step zero is the solver state at the first sub-sample of the shot's cut frame.
  The step count at a sub-sample is `floor((driving time - origin) * stepsPerSecond)`
  from the absolute elapsed time, never a running sum, so long shots cannot drift;
  a tolerance of 1e-6 step keeps commensurate rates exact. `time` is the time of the
  last completed step, `steps` the range `[begin, end)` to run before rendering the
  sub-sample, and `interpolation` in [0, 1) how far the driving clock is past it.
  A solver never runs backwards: a driving clock that would decrease the step count throws.

Per frame, `frame.clocks[name]` gives the clock at shutter open and close and their
difference `span` (the motion a box shutter integrates, hence the blur length), and
for solvers `fixedStep` with the frame's `advance` and `replayFromCut` = `[0, advance.begin)`.

## Previous times, cuts and seeks

Within a frame, sub-sample i's previous time is sub-sample i-1's time. The first
sub-sample's previous time is the previous frame's last sub-sample, so the delta
spans the closed shutter. On a cut frame (frame 0 included) it is its own time:
delta zero, solver steps empty. `sample(frameIndex)` is pure and random-access:
any call order returns the same frames, which equal those of uninterrupted
in-order playback.

`ShutterPlayback` reuses `ShotPlayback` for Fresh/Cut/Seek. Continuous frames are
returned unchanged. A marked frame restarts like a cut, so a consumer never sees a
previous time it did not render: the first sub-sample is its own previous sample
for every clock, and solvers reset at the cut and run `replayFromCut` (up to the
first sub-sample's state) before the per-sub-sample steps. Analytic clocks need no
replay; solver state after a seek equals in-order state exactly. Temporal passes
still reset (`resetGraphHistory`), as `ShotPlayback` requires.

`applyShutterSubSample(scene, frame, index, binding)` poses `scene.animate` at the
scene clock and calls an optional camera control at its clock. Scene and Camera use
their last update as the previous pose, so posing every sub-sample in order matches
the reported previous times. On a restarted frame it resets the camera history and
poses the scene twice before the first sub-sample. It does not install callbacks,
disable imported camera animation (see `bindCameraAnimation`) or touch the graph.

## Limits

Clock times are evaluated, not integrated: geometry between sub-samples is not
synthesised, and the box filter has no shutter-efficiency curve. With `Center` or
`End`, frame 0 opens before presentation time zero; scene animation clamps there.
`Scene.animate` still applies the scene's loop setting to the clock time. Use one
`ShutterPlayback` per consumer or capture. The jitter index is the absolute frame,
so `Stratified` frames above 2^32 - 1 throw. Stateful passes (TAA, history rings)
cannot be reconstructed by a seek and restart; only solver state is replayed.
CPU-only: no shaders or GPU allocations. Dependencies: shot-timeline (and
hit-stop), seeded-noise.

Tests: `npm test --workspace=@web-falcor/falcor -- shutter-sampling` and the GPU
suite `tests/gpu/suites/shutter-sampling.gpu.test.ts` (filter `ShutterSampling`).

Original implementation under the project's licence; no Shadertoy or NC source adapted.
