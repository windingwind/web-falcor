# Event camera shake

`CameraShake` turns an explicit table of impacts into a six-degree-of-freedom
camera offset: translation along the camera's right/up/forward axes and
yaw/pitch/roll rotation. It is layered on top of whatever pose the camera
already has, whether a static camera, a `CameraAnimation` sample or a `DollyZoom`,
so the staged camera keeps moving while it shakes. Together with
`HitStopTimeline`, which holds the source clock, it completes catalogue entry T07.
Strobe flashes are out of scope; use the lighting controls for those.

```ts
const shake = new CameraShake({
    seed: 17, // the shot seed (ShotFrame.seed)
    events: [
        { time: 0.5, strength: 1, decaySeconds: 0.12, frequency: 12 },
        { time: 0.8, strength: 0.6, axisWeights: { forward: 0, roll: 0.5 } },
    ],
    focalLengthKick: 0.04, // optional 4 % punch-in at full intensity
});
const shaken = new ShakenCameraAnimation({ shake, base: animation, baseline: scene.camera });
// Regular app loop: bindCameraAnimation(scene, shaken). Capture loop, per frame:
scene.animate(frame.sourceTime);
shaken.apply(scene.camera, frame.presentationTime);
```

## Model

Each event drives every axis with its own smooth value noise,
`2 * seededValueNoise1D(age * frequency, eventSeed, axis) - 1`, where `age` is
the time since onset. The noise is scaled by the axis weight, the axis maximum and the
envelope `strength * (exp(-age / decaySeconds) - 0.01) / 0.99`. The shake
starts at full strength (a kick, not a fade-in), decays monotonically, and
reaches exactly zero at `decaySeconds * ln(100)`, about 4.6 time constants.
The clipped 1 % tail is at most 0.3 mm and 0.015 degrees at the defaults.

**Overlapping events superpose and saturate:** their offsets are summed in list
order and each axis is clamped to its maximum. An isolated event of strength at most 1 is
never clipped; a pile-up saturates at the maxima. `sample(t).intensity` is the
envelope sum clamped to 1. `sampleEvent(i, t)` returns one event's unclamped
contribution for plotting.

| Parameter | Range | Default |
|---|---|---|
| `time` (s, presentation clock) | finite | required |
| `strength` (fraction of maxima at onset) | (0, 1] | required |
| `decaySeconds` (1/e time) | (0, 60] | 0.1 (event ends after about 0.46 s) |
| `frequency` (noise lattice, Hz) | (0, 240] | 15 |
| `axisWeights.*` | [0, 1] | 1 |
| `seed` | uint32 | 0 |
| `maxima.right`, `.up`, `.forward` (world units, metres) | finite, >= 0 | 0.03, 0.03, 0.01 |
| `maxima.yaw`, `.pitch`, `.roll` (radians) | [0, 30 degrees] | 1, 1, 1.5 degrees |
| `focalLengthKick` (relative focal-length increase) | [0, 0.25] | 0 (lens untouched) |

The defaults suit a human-scale scene seen through a 40-60 degree lens: a
full-strength hit moves the frame by a few percent of its height. Positive yaw
turns the view left and positive pitch tilts it up. Positive roll turns the
camera clockwise as seen from behind (right-hand rule about the camera's up,
right and view axes). Rotations compose as yaw, then pitch, then roll about the
camera position, like a pan/tilt head. Translation follows the unshaken camera
axes. The target keeps its distance, so the focus distance stays valid.

## Composition and clocks

`shake.shakePose(base, t)` is pure. `shake.apply(camera, t, base)` writes
position, target, up and focal length from an explicit base pose.
There is no overload that reads the base from the camera: the camera holds the
previous frame's shaken pose, so reading it back would accumulate the shake.
`ShakenCameraAnimation` samples its base animation against a baseline snapshot
taken at construction. Channels the base animation does not author come from that
snapshot, never from the shaken camera. It extends `CameraAnimation` so that
`bindCameraAnimation` accepts it. Outside events, both paths return the base pose
unchanged, bit for bit.

Sample the shake with **presentation time** and drive scene animation with
`frame.sourceTime`. During a `HitStopTimeline` hold, the characters freeze while the
camera keeps shaking. Event times are presentation seconds. In
`bindCameraAnimation`'s regular loop, presentation and scene time are the same clock.

## Determinism and limits

Sampling is a pure function of time, the event table and the seed. It reads no
wall clock and keeps no accumulated state, so any query order or replay gives
bit-identical values. Each event's noise seed is
`seededHash(seed, eventIndex, 0)`: append events to keep earlier motion
unchanged; inserting an event earlier in the list re-seeds those after it.
Noise is computed on the CPU only (no shader, no GPU allocation). The
previous-frame camera matrices and motion vectors follow the shaken pose through
the normal `Camera.beginFrame` path. The shake can be large between frames;
temporal passes see that as genuine camera motion. The baseline snapshot does
not follow later edits to the live camera's unanimated channels; create a new
`ShakenCameraAnimation` after changing them. The shake does not collide with
scene geometry; keep translation maxima small near walls.

Tests: `npm test --workspace=@web-falcor/falcor -- camera-shake` and the GPU
suite `tests/gpu/suites/camera-shake.gpu.test.ts`. References for motivation
only: The Art of Screenshake (Vlambeer, 2013), Super Smash Bros. hit feedback,
Monster Hunter: World impacts.

Original implementation under the project's licence; no Shadertoy or NC source adapted.
