# Recursive kaleidoscope

`RecursiveKaleidoscope` folds the live linear-HDR `src` into N-fold mirror symmetry about a centre, like a physical
mirror kaleidoscope, and can couple the fold with the transformed feedback of its previous output so that the
symmetric space evolves recursively (blooming, spiralling mandalas). Without feedback it is stateless and random-access
in its explicit time. Place it before tone mapping.

Input: `src` (linear HDR color). Output: `dst`, RGBA32Float; color and alpha are folded together, so coverage moves
with the image. Disabled, the pass copies `src` exactly.

| Property | Range / default | Meaning |
|---|---|---|
| enabled | bool / true | false copies `src` exactly and holds no history |
| segments | integer 1–24 / 6 | Rotational copies; each is mirrored about its centre line (1 = single inkblot mirror) |
| rotation | −2π–2π rad / 0 | Direction of the first mirror line, counter-clockwise on screen from +x |
| angularSpeed, time | ±4π rad/s, 0–4096 s / 0, 0 | Explicit spin: the fold turns to rotation + angularSpeed·time |
| center | [x, y] each 0–1 UV / [0.5, 0.5] | Centre of symmetry; also the pivot of the feedback |
| edgeMode | Black / Clamp / Mirror / Wrap; Mirror | Samples outside the frame (folded corners reach beyond the edges) |
| feedback | bool / true | Couple the fold with the previous output; false = stateless |
| feedbackAmount | 0–1 / 0.6 | Feedback weight in the composite |
| feedbackComposite | Mix / Add / Max; Mix | As in TransformVideoFeedback |
| feedbackZoom | 0.5–2 / 0.98 | Scale per frame about the centre; > 1 blooms outwards |
| feedbackRotation | −π–π rad / 0.01 | Turn per frame about the centre |
| feedbackTranslation | [x, y] each −1–1 UV / [0, 0] | Drift per frame |
| feedbackGain, feedbackHueRotation, feedbackSaturation | 0–2, −π–π, 0–2 / 0.97, 0, 1 | Color change per frame at constant Rec.709 luminance |
| feedbackCeiling | 0–4096 / 16 | Every feedback channel is clamped to [0, ceiling] |

```ts
const kaleidoscope = new RecursiveKaleidoscope(device, new Properties({ segments: 8, angularSpeed: 0.5, feedbackZoom: 1.04 }));
graph.addPass(kaleidoscope, "Kaleidoscope");
graph.addEdge("Lighting.color", "Kaleidoscope.src");
kaleidoscope.setProperties(new Properties({ time: presentationTime })); // per frame
```

**Fold.** Around the centre the circle is cut into `segments` equal segments; every segment shows the same wedge of
π/segments radians that starts at the first mirror line, mirrored about the segment's centre line. The output has
`segments` rotational copies and `segments` mirror lines. Folding works in pixel units, so wedges stay circular on any
aspect ratio. The fold angle is reduced modulo 2π in float64 on the host, so long explicit times keep full precision.

**Feedback.** Each pixel folds first, then samples the live frame and (with feedback) the previous output fetched through
the shared TransformVideoFeedback transform about the fold centre, recolored and composited. Because everything is
evaluated at the folded position, every frame is exactly symmetric even while the feedback drifts or turns. Color model
and stability are those of [TransformVideoFeedback](transform-video-feedback.md): the [0, ceiling] clamp bounds the output
for any gain; gain·amount < 1 makes the echoes fade.

**Resources.** With feedback on, the previous output lives in a `HistoryTextureRing` (capacity 1, RGBA32Float): two
full-size slots, 32 bytes per pixel (about 66 MB at 1920×1080), within an explicit budget for frames up to 4096×4096.
With feedback off or the pass disabled the ring is released, so no history memory is held. `historyBytes` reports the
allocation and `dispose(context)` releases it on teardown. Two 1×1 placeholders fill the unused history bindings.

**Determinism.** Feedback off: the output is a pure function of `src` and the properties, so explicit times can be
rendered in any order. Feedback on: `HistoryTracker` resets on a fresh pass, `resetHistory()`, scene or camera change,
camera cuts and resize, and turning feedback back on also starts from a reset. The first frame after a reset is the
plain fold of `src`, so cold and replayed renders are bitwise equal. Invalid updates throw and keep the previous state;
unknown property names are rejected.

Original implementation under the project's licence; no Shadertoy or NC source adapted. The fold is a clean-room
derivation from the dihedral-group definition (noisemaker's MIT kaleido was not used as source). Real-world references
(motivation only): Gnarls Barkley "Crazy" (2006) mirrored inkblots, Doctor Strange (2016) folding city.
