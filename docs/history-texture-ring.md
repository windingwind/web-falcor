# Bounded texture history

`HistoryTextureRing` retains K previous frames and a separate current write slot.
Named attachments may hold color, depth and integer IDs. Reuse `HistoryTracker`
for camera/cut/key detection; this helper does not replace it or `PingPongTextures`.

```ts
const tracker = new HistoryTracker();
const ring = new HistoryTextureRing<Readonly<{ time: number }>>(device, {
    capacity: 4,
    maxBytes: 64 * 1024 * 1024,
    channels: { color: ResourceFormat.RGBA16Float, depth: ResourceFormat.R32Float },
});
const frame = tracker.begin(scene, `${width}x${height}`);
const targets = ring.beginFrame(context, width, height, frame);
// Read targets.history (newest first); write targets.textures with a pass.
ring.commit(Object.freeze({ time: presentationTime }));
// After an aborted pass use ring.cancel(), then retry the same frame.
// On teardown use ring.dispose(context).
```

The packed budget includes all K+1 slots and attachments, without mipmaps. The
example's 64 MiB is an application choice, not a global default. Driver overhead
is not included. Unsupported storage formats, invalid dimensions, budget overflow
and nonconsecutive frames without reset throw before a write is exposed.

Resize destroys the old allocation before creating the new one. Reset clears all
slots. Each writer is cleared before reuse, so partial writes are deterministic.
Only `commit` makes a writer available to following frames. Do not retain texture
snapshots beyond the next `beginFrame`, destroy the owned textures, or mutate
metadata while the ring retains it. Clone camera matrices into metadata yourself.

The helper is lazy and has no GPU cost when unused. Cost when used is packed
allocation plus writer clears and resets; it performs no reprojection or effect
composition. Original implementation under the project's existing licence.
