# Block-motion datamosh

`BlockMotionDatamosh` (packages/render-passes/src/Temporal/) reproduces the look of a compressed video whose I-frames
were deleted ("data moshing"). The new frame's motion vectors are reduced to one quantised motion per codec-style block
and applied to the pass's previous **output**. Prediction errors persist and accumulate: the old picture keeps flowing
with the new frame's movement, and in `Mosh` cut mode it flows across shot cuts. This lasts until a keyframe (I-frame)
restores the clean source. Motivating works: Kanye West ft. Kid Cudi "Welcome to Heartbreak" (2009, dir. Nabil),
Chairlift "Evident Utensil" (2009) and A$AP Mob "Yamborghini High" (2016).

The effect is built from codec-like structure: blocks, quantised motion and persistence. It does not offset random RGB
blocks or tear chroma; per-event glitch blocks are a separate effect family.

## Inputs and outputs

| Field | Format | Meaning |
|---|---|---|
| `src` | any float colour, read as RGBA (linear HDR expected) | New frame |
| `mvec` | RG32Float as produced by GBufferRaster / GBufferRT / VBufferRaster | Screen-space motion vectors |
| `dst` | RGBA32Float, graph size | rgb = datamoshed colour, alpha = `src` alpha |

**mvec convention.** It is Falcor's `calcMotionVector`: the previous minus the current position in UV units, origin
top left, camera jitter removed. The content of pixel `p` was at `p + mvec * frameDim` in the previous frame. This is
the direction of a P-frame motion vector into its reference picture, so no sign change is needed. TemporalBlend, SSR
and SSGI read history at `uv + mvec` with the same convention. The GPU test
`gbufferMotionVectorsPredictSceneMotion` confirms it against GBufferRaster output under a camera pan. `src`, `mvec`
and `dst` must have the same size, at most 4096x4096.

## Algorithm

1. **Block motion** (BlockMotionEstimate.cs.slang, one thread per block): the mean `mvec` of the block's pixels in
   pixels. Partial edge blocks average only their pixels inside the image. Each component is rounded to the
   `motionPrecision` step, with halves away from zero. With a motion hold, the previous field is copied instead.
   The same dispatch draws the seeded intra-refresh flag per block.
2. **Motion compensation** (BlockMotionDatamosh.cs.slang, one thread per pixel):
   `output_t(p) = output_{t-1}(clamp(p + blockMotion(block(p))))`, then `lerp(prediction, src, residual)`. Full-pixel
   motion copies texels bit for bit. Sub-pixel motion is bilinearly interpolated, so it blurs slightly with every frame,
   as codec drift does. Motion that points outside the image repeats the border texels, like a codec's unrestricted
   motion vectors.
3. **I-frames and intra blocks** copy `src` exactly. An I-frame is the first frame after any reset, any frame in
   `keyframes`, or any multiple of `keyframeInterval`. An intra-refreshed block copies `src` on its own.

## Properties

| Property | Range / default | Meaning |
|---|---|---|
| `frameIndex` | uint32 / 0 | Presentation frame. Set it before every execute (see the frame clock below) |
| `keyframes` | list of uint32 / `[]` | Explicit I-frames. Stored sorted and without duplicates |
| `keyframeInterval` | uint32 / 0 | I-frame whenever `frameIndex % interval == 0`; 0 disables periodic keyframes |
| `blockSize` | integer 4–64 px / 16 | Block edge length: 4x4 is H.264's smallest partition, 16x16 the classic macroblock, 64x64 an HEVC CTU |
| `motionPrecision` | `FullPixel`, `HalfPixel`, `QuarterPixel` / `FullPixel` | Quantisation step of the block motion |
| `residual` | 0–1 / 0 | Share of the new frame added to the prediction: 0 is a pure mosh, 1 is the clean source (both exact) |
| `refreshProbability` | 0–1 / 0 | Chance per block and frame that the block copies `src` (seeded intra refresh) |
| `seed` | uint32 / 0 | Seed of the refresh draw. The same seed refreshes the same blocks |
| `motionHoldFrames` | uint32 / 0 | Each estimated field is applied again on the next H frames: the "bloom" smear of a duplicated P-frame |
| `cutMode` | `Keyframe`, `Mosh` / `Keyframe` | Response to a shot boundary (see below) |

Updates are atomic. Every value is validated first, and an invalid value or unknown property name throws an `Error`
that leaves the recipe unchanged. `getProperties()` returns every property, with enums by name, and round-trips.
Every property applies from the next executed frame. A `blockSize` change re-estimates on the new grid without
resetting the moshed picture.

The refresh decision for block `blockY * blocksPerRow + blockX` of frame `f` is
`seededUniform(seededHash(seed, f, 1), blockIndex) < probability`. The exported `isIntraRefreshedBlock(seed, f,
blockIndex, probability)` reproduces it bit for bit on the host.

## Frame clock, seeks and cuts

- The caller provides `frameIndex`. Any frame that is not the previous `frameIndex + 1` is a **seek**: history is
  reset and the frame is an I-frame. Rendering the same `frameIndex` twice is also a seek.
- **Replay must restart from a keyframe.** A render that starts at any I-frame reproduces the continuous render from
  that frame on, bit for bit. The motion-hold phase restarts at every I-frame and refresh draws depend only on
  `(seed, frameIndex, block)`.
- `HistoryTracker` resets on a fresh pass, `resetHistory()`, a resolution change, a scene or camera change,
  `Camera.resetHistory()` and primed camera cuts.
- `cutMode: "Keyframe"` treats every one of those resets as an I-frame (the project's history contract: shots are
  independent).
- `cutMode: "Mosh"` deletes the I-frame at shot boundaries (scene, camera, camera history reset, primed cut): the new
  shot's motion pushes the previous shot's last picture. After `Camera.resetHistory()` or a primed cut the new shot's
  first frame has zero motion, so the old picture holds for one frame and then flows. A fresh pass, `resetHistory()`, a seek, a resize and `dispose()` still
  start with an I-frame.

## Usage

```ts
const mosh = new BlockMotionDatamosh(device, new Properties({ blockSize: 16, keyframes: [0, 96], cutMode: "Mosh" }));
graph.addPass(mosh, "Mosh");
graph.addEdge("DeferredLighting.color", "Mosh.src");
graph.addEdge("G.mvec", "Mosh.mvec");
graph.addEdge("Mosh.dst", "ToneMapper.src");
for (let frame = 0; frame < frameCount; frame++) {
    mosh.setProperties(new Properties({ frameIndex: frame }));
    graph.execute(device.renderContext);
}
mosh.dispose(device.renderContext); // when the pass is discarded
```

Place the pass before tone mapping. The motion vectors must come from the same frame as `src`.

## Resources and memory

The pass owns two `HistoryTextureRing`s, each holding one committed frame plus one writer slot, both RGBA32Float:

- output history: `W * H * 16 B * 2`, e.g. 63.3 MiB at 1920x1080. `maxBytes` is 512 MiB, the ceiling for 4096x4096;
- block-motion history: `ceil(W / blockSize) * ceil(H / blockSize) * 16 B * 2`, e.g. 255 KiB at 1080p with 16 px
  blocks. `maxBytes` is 32 MiB, the ceiling for 4096x4096 with 4 px blocks.

There is also a 1x1 placeholder texture. Allocation is lazy, on the first execute, and a resize reallocates.
`allocatedHistoryBytes` reports the packed total. RenderGraph has no teardown hook on the web, so the owner calls
`dispose(context)` when discarding the pass. The pass stays usable afterwards, and its next frame is an I-frame. Every
`dst` texel is written each frame.

## Determinism

Block sums run in a fixed order in one thread, full-pixel prediction copies texels, and refresh draws come from the
stateless seeded hash. A cold graph and a reused graph replaying the same frames after `resetHistory()` or a seek
produce bitwise-equal output, as does a cold render started at a keyframe. Sub-pixel and residual blends are float
lerps: repeatable on one GPU stack, but not claimed bitwise-portable across devices.

Limitations: the block motion is the mean of rendered motion vectors, not a codec's block-matching search, so a block
that straddles two objects gets their average motion. Disoccluded background with zero motion stays frozen, which is
part of the look.

Original implementation under the project's licence; no Shadertoy or NC source adapted, and no codec source copied.
