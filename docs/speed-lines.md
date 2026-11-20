# Motion speed lines

`MotionSpeedLines` draws seeded radial rays or directional streaks over `src`.
Optional `motion.xy` contains UV motion vectors and steers directional lines.
`dst` retains source alpha; an inner region protects the focal subject. Place it
after tone mapping when white graphic lines should stay display white.

| Property | Range / default | Meaning |
|---|---|---|
| frameIndex, eventFrame, durationFrames | uint32; duration ≥1 / 0, 0, 12 | Explicit presentation-frame window |
| mode, seed | Radial/Directional; uint32 / Radial, 0 | Geometry and variation |
| lineCount, widthPixels | 4–512; 0.25–16 / 80, 1.5 | Density and finite pixel footprint |
| center, innerRadius | UV pair 0–1; 0–1 / [0.5,0.5], 0.2 | Protected focal region |
| intensity, color | 0–1; RGB 0–16 / 0.8, white | Blend strength and linear color |
| directionRadians | −2π to 2π / 0 | Fallback direction without motion |

```ts
const lines = new MotionSpeedLines(device, new Properties({
    seed: 17, eventFrame: 12, durationFrames: 12, lineCount: 60,
}));
lines.setProperties(new Properties({ frameIndex: shot.frameIndex }));
```

Intensity decays quadratically over the event; outside it the source copies
exactly. Inputs must match output dimensions. All texels are overwritten, with
no retained clock, history or scratch images. Live updates validate atomically.
Dependency: seeded-noise-utils. Original MIT analytic shapes; no code copied.
