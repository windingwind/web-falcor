# Authored shot time and curves

`ShotTimeline` samples integer presentation frames without reading wall time.
`ScalarCurve` and `Vector3Curve` provide step, linear and cubic Hermite tracks.
Tangents use units per second; keys clamp outside their range. Input keys are
copied. Sampling in any order returns the same values.

```ts
import { ShotTimeline, ShotPlayback, ShotDiscontinuity, ScalarCurve } from "@web-falcor/falcor";

const timeline = new ShotTimeline({
    frameRate: 24,
    seed: 17,
    cutFrames: [0, 48],
    sourceTime: new ScalarCurve([{ time: 0, value: 0 }, { time: 4, value: 2 }]),
});
const playback = new ShotPlayback(timeline);
const frame = playback.sample(24);
if (frame.discontinuity !== ShotDiscontinuity.None) {
    scene.camera.resetHistory();
    resetGraphHistory(graph); // from @web-falcor/render-passes
}
scene.animate(frame.sourceTime);
// Apply authored camera/lighting controls, then render using the normal frame loop.
```

The timeline does not replace `Clock`, install scene callbacks or advance a
simulation. The caller owns update ordering and one playback cursor per capture.
Repeated/nonconsecutive frames mark a seek. For feedback and simulation, replay
from the preceding cut with the same fixed timestep; resetting alone does not
reconstruct accumulated state at an arbitrary late frame. Seeds never depend on
wall time, sampling order or the number of history resets.

Source and presentation time may differ, including a decreasing source track.
The timeline reports the corresponding source delta. It does not resample a
shutter, synthesize intermediate geometry, or make a fixed-step solver reversible.
Use the existing scene skin/morph animation and previous-vertex/BVH update paths.

This is CPU-only infrastructure: no shader, GPU allocation or renderer behavior
changes until a caller uses it. All implementation is original under the project's
existing licence. Tests: `npm test --workspace=@web-falcor/falcor -- shot-timeline`.
