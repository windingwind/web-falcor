# Hit-stop timeline

`HitStopTimeline` extends `ShotTimeline` with bounded presentation-frame holds.
An event at frame F freezes its source pose through F+holdFrames inclusive,
then source time resumes one frame at a time without skipping animation.

```ts
const timeline = new HitStopTimeline({
    frameRate: 30, frameCount: 60, seed: 17,
    events: [{ frame: 12, holdFrames: 4 }],
});
const shot = timeline.sample(frameIndex);
scene.animate(shot.sourceTime);
zoom.apply(scene.camera, shot.presentationTime);
impact.setProperties(new Properties({ frameIndex: shot.frameIndex }));
```

Frame rate is finite and positive; frame count is a positive safe integer.
Events are ordered, disjoint and contained in the shot. `holdFrames` is a
positive safe integer. Seek/cut notifications remain those of ShotTimeline.
Use `sourceDeltaTime` to skip simulation advances during holds; stateful solvers
still require caller-owned replay after seeks. This is a source clock, not an
image cache. No GPU work or retained frame buffers.

Dependency: shot-timeline. Original MIT implementation; no source copied.
