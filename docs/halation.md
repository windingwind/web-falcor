# Film halation

`FilmHalation` redistributes warm highlight energy over two Gaussian scales in
linear HDR. Connect `src` before tone mapping; optional `mask.r` weights highlight
extraction. `dst` retains source alpha. A uniform field is a fixed point and an
interior impulse conserves each channel's energy within floating rounding.

| Property | Range / default | Meaning |
|---|---|---|
| strength | 0–1 / 0.35 | Fraction of extracted energy redistributed |
| threshold, knee | 0–65536 / 1, 0.5 | HDR highlight threshold and transition |
| radiusPixels | 0.5–16 / 6 | Wide Gaussian sigma in output pixels |
| tint | three 0–1 values / [1, 0.2, 0.04] | Per-channel energy fractions |

```ts
graph.addPass(createPass(device, "FilmHalation", {
    strength: 0.5, radiusPixels: 8, threshold: 1,
}), "Halation");
graph.addEdge("Lighting.color", "Halation.src");
```

`setProperties` validates a complete update before publishing it. Zero strength
is an exact blit. Source and mask dimensions must match the graph. Four dispatches
use three graph-owned RGBA32Float scratch textures (48 bytes per pixel); every
texel is overwritten each execution. The graph handles resize and resource
lifetime. There is no temporal history, clock or seed.

Original MIT approximation with authored kernel proportions; not a calibrated
film stock model. No external effect code was copied.
