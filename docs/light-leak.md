# Film light leak

`FilmLightLeak` adds original seeded edge illumination to linear HDR `src`.
It leaves scene geometry, source coordinates and alpha unchanged. Place it before
tone mapping. Explicit time and a sine-squared event envelope support random access.

| Property | Range / default | Meaning |
|---|---|---|
| time, startTime | 0–4096 seconds / 0 | Presentation clock and event origin |
| duration | 0.01–4096 seconds / 2 | Event duration; endpoints are identity |
| seed | uint32 / 0 | Repeatable lobe placement and drift |
| edge, radius | Left/Right/Top/Bottom; 0.01–2 / Left, 0.35 | Entry border and normalised spread |
| intensity, color | 0–8 and RGB 0–16 / 1, [1, 0.18, 0.025] | HDR illumination |

```ts
const leak = new FilmLightLeak(device, new Properties({ seed: 17, edge: "Left" }));
leak.setProperties(new Properties({ time: presentationTime }));
```

Connect `src`, consume `dst`; dimensions must match the graph. Every output texel
is overwritten. No scratch/history images are retained. Zero intensity and times
outside the event copy exactly. Invalid live updates retain the previous state.
Dependency: seeded-noise-utils. Original MIT implementation; no source copied.
