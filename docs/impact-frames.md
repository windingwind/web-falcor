# Impact frames

`ImpactFrames` supplies `WhiteFlash`, `BlackOnWhite`, `WhiteOnBlack` and `Invert`
accents. It consumes `src` and writes `dst` with source alpha retained. Use
explicit presentation frames and place after tone mapping for a white flash.

```ts
const impact = new ImpactFrames(device, new Properties({
    eventFrame: 12, durationFrames: 1, mode: "WhiteFlash", intensity: 1,
}));
impact.setProperties(new Properties({ frameIndex: shot.frameIndex }));
```

`frameIndex` and `eventFrame` are uint32; `durationFrames` is a positive uint32
and the event end must fit uint32. `intensity` is 0–1. Outside the event or at
zero intensity the source is copied exactly. Updates validate before mutation.

Active silhouette modes require `mask.r` (clamped to 0–1) or `posW.w` geometry
coverage. A mask takes priority. Use a character-only matte or SubsetRaster's
`posW` to exclude the floor and backdrop. Inputs must match output dimensions.
Every texel is overwritten; no temporal state or scratch images are retained.

No framework dependency beyond the render graph. Original MIT implementation;
no external effect source was copied.
