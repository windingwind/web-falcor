# True wide-angle projection

`TrueWideAngleProjection` renders real fisheye and wide rectilinear images: equidistant, stereographic, equisolid and
rectilinear projections with fields of view up to 360 degrees, circular or full-frame, as in the fisheye shots of
Kendrick Lamar's "HUMBLE." (2017), The Favourite (2018) or Requiem for a Dream (2000). The references motivate the
look only; no material from them is used.

The image is not a warped perspective frame. A barrel warp only redistributes what a perspective image already
contains, so it cannot show anything outside the original field of view. This pass renders the six cube faces around
the camera position with a `MultiViewSubgraph` (each face with its own inner graph and camera history; the main camera
untouched) and looks up, for every output pixel, the face that sees that pixel's ray. Everything around the camera is
available: a marker 80 degrees off-axis, invisible to a 60 degree perspective camera, appears at its predicted fisheye
radius, and a 220 degree lens shows what lies behind the camera plane.

| Output | Format | Meaning |
|---|---|---|
| `dst` | RGBA32Float | Wide-angle color; outside the image circle = `outsideColor` |
| `posW` (optional) | RGBA32Float | World position of the nearest face texel; `w = 0` without geometry or outside the circle |

The pass has no inputs: it renders the scene itself. Place it where a G-buffer and lighting would go, before tone
mapping. The optical axis is the scene camera's forward direction and image up its up vector; the camera's own field of
view, jitter and aperture do not apply.

| Property | Range / default | Meaning |
|---|---|---|
| projection | Equidistant, Stereographic, Equisolid, Rectilinear / Equidistant | Angle-to-radius mapping (below) |
| fieldOfView | 1 to 360 (stereographic 300, rectilinear 160) degrees / 180 | Full angle across the image circle |
| framing | Circular, FullFrame / Circular | Circular: the field of view spans the shorter side, outside the circle shows `outsideColor`. FullFrame: it spans the diagonal and fills the frame |
| faceResolution | 16–4096 / 512 | Cube face size in pixels (one guard-band pixel per side included) |
| outsideColor | 4 numbers ≥ 0 / [0, 0, 0, 1] | Linear RGBA written outside the image circle (opaque black, like a circular fisheye) |
| viewBudgetMiB | 1–16384 / 1024 | Ceiling for the face graphs and face arrays; an over-budget configuration throws on execute |

With θ the angle off the optical axis, θmax half the field of view and r the image radius normalized to 1 at θmax:

| Projection | r(θ) | Character |
|---|---|---|
| Equidistant | θ / θmax | Equal angles, equal radii; the classic measuring fisheye |
| Stereographic | tan(θ/2) / tan(θmax/2) | Conformal: keeps local shapes, stretches the rim |
| Equisolid | sin(θ/2) / sin(θmax/2) | Equal-area: compresses the rim, common in consumer fisheyes |
| Rectilinear | tan θ / tan θmax | Pinhole: straight lines stay straight (ultra-wide, below 180 degrees) |

Limits: stereographic radii diverge at 360 degrees (300 already magnifies the rim about 15 times) and rectilinear ones
at 180 (160 stretches the rim about 33 times). A 360 degree equidistant or equisolid image maps the direction straight
behind the camera to the whole rim.

```ts
const lens = createPass(device, "TrueWideAngleProjection", { projection: "Equidistant", fieldOfView: 180 });
graph.addPass(lens, "Lens");
graph.addPass(createPass(device, "ToneMapper", { outputFormat: "RGBA32Float" }), "ToneMapper");
graph.addPass(createPass(device, "DisplayTransform", {}), "Display");
graph.addEdge("Lens.dst", "ToneMapper.src");
graph.addEdge("ToneMapper.dst", "Display.src");
// Optional: render the faces with another graph (a path tracer, an unlit albedo pass, ...).
(lens as TrueWideAngleProjection).setViewGraph(buildFaceGraph, { color: "PathTracer.color", position: "GBuffer.posW" });
```

**Faces.** By default each face is GBufferRaster (center samples) + DeferredLighting with ray-traced shadows: cascaded
shadow maps would be fitted to each face's frustum separately and disagree at face seams, ray-traced visibility does
not depend on the view. Faces are rendered with a field of view slightly above 90 degrees (`cubeFaceTanHalfFov(n, 1)`),
so the bilinear footprint of any direction stays on rendered texels and faces join without seams. Color is sampled
bilinearly, `posW` from the nearest texel (interpolating positions across silhouettes would invent surfaces). The pixel
centre is the only sample: the rim of a circular image is not anti-aliased. Pick `faceResolution` near
2 × (image circle radius in pixels) / (dθ/dr at the centre), e.g. 2R / θmax for equidistant, to avoid magnifying faces.

**Cost and memory.** Six face graph executions plus one assembly dispatch per frame: on vp01 (RTX 4080 SUPER) six
512² lit faces and a 384² output take about 21 ms per frame (CPU and GPU wall time). Memory is the face graphs plus two
face arrays: about 132 MB for six 512² lit faces, growing with faceResolution². `allocatedBytes` reports it,
`dispose(context)` releases it, and changing `faceResolution`, `viewBudgetMiB` or the face graph rebuilds the faces.

**History and determinism.** The pass itself keeps no history; stateful passes inside the face graphs keep per-face
history through `MultiViewSubgraph` (main camera cuts reset them; `resetHistory()` does too). Repeated frames, a new
pass instance and a re-render after `dispose` are bitwise identical. Invalid or unknown properties throw and leave the
previous state; the field of view is checked against the limit of the projection in the same update.

**Tests.** CPU (`packages/render-passes/tests/true-wide-angle.test.ts`): each mapping and its inverse, monotonicity,
pixel ↔ direction round trips for every model and framing, image orientation, the image circle, the cube face lookup
and its guard band. GPU (`true-wide-angle.gpu.test.ts`), in a closed room with marker cards: markers at 20, 80 and 100
degrees appear at the predicted radius for every model (centroid within 1 pixel; a 60 degree perspective render shows
neither the 80 nor the 100 degree marker, a 180 degree lens not the 100 degree one); every pixel looks along its CPU
reference ray (within 0.25 degrees); the 90 degree equidistant image matches a perspective render through
r = θ / 45° and not as a perspective image, and the rectilinear lens equals the perspective camera; the image circle
mask; determinism; an outer graph and the main camera are unaffected; resources, budget and face resolution changes;
property validation. Gallery images: equidistant 180 and 220, stereographic full frame, rectilinear 120 and the
perspective 60 degree view of the same camera.

Dependency: multi-view-subgraph. Original implementation under the project's licence (three.js not consulted or
adapted); no Shadertoy or NC source adapted.
