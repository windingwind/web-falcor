# Spatial focus field

`SpatialFocusField` makes focus that is not a single plane at one distance. It writes a CoC field for
`ApertureBokeh`'s `cocField` input. The field combines two optical controls:

- **Tilted focal plane** (tilt-shift / Scheimpflug). The plane of focus turns about an image-space hinge through the
  on-axis focus point, so the focus distance changes across the frame. A moderate tilt lays a narrow band of focus
  across the scene, the miniature look of the regatta in The Social Network. A tilt near 90° lays the plane along a
  receding floor, which then stays sharp from front to back.
- **Split-field diopter.** A half-lens on one side of an image-space line adds focus power. A near subject on that side
  and a far subject on the other are then both sharp, as in Blow Out and The Diving Bell and the Butterfly.

Rack-focus curves are not this pass: animate the camera's `focalDistance` (CameraAnimation) and the field follows it
with `useCamera`. `Stylize/TiltShift` is a screen-space Gaussian band; this field is depth-aware optics.

| Input / output | Format | Meaning |
|---|---|---|
| `posW` | RGBA32Float | World position from GBufferRaster; `w = 0` where there is no geometry |
| `cocField` | RG32Float | r = signed CoC radius in pixels (negative in front of the focus, unclamped), g = view depth |

| Property | Range / default | Meaning |
|---|---|---|
| useCamera, apertureRadius, focalDistance, fovY, farDepth | as ApertureBokeh / true, 0.05, 5, 45°, 1e6 | Thin lens; `focalDistance` is the on-axis focus (the main-lens side of a diopter) |
| tiltAngle | −85–85° / 0 | Tilt of the plane of focus; 0 = no tilt |
| tiltAxisAngle | −360–360° / 0 | Image direction of the hinge, counter-clockwise from screen right; 0 = horizontal |
| splitDiopter | bool / false | Enable the split-field diopter |
| splitFocalDistance | 0.001–1e6 / 1 | On-axis focus distance on the diopter side |
| splitPosition | [u, v] in [−1, 2] / [0.5, 0.5] | A point of the boundary in texture coordinates (u right, v down) |
| splitAngle | −360–360° / 180 | Boundary normal pointing into the diopter side: 0 right, 90 top, 180 left, 270 bottom |
| splitSoftness | 0–1 / 0.05 | Width of the soft band in image heights; 0 = hard edge |

```ts
const focus = new SpatialFocusField(device, new Properties({ splitDiopter: true, splitFocalDistance: 0.8, splitAngle: 180 }));
const bokeh = new ApertureBokeh(device, new Properties({ shape: "Polygon", bladeCount: 7 }));
graph.addEdge("GBuffer.posW", "Focus.posW");
graph.addEdge("Focus.cocField", "Bokeh.cocField");
graph.addEdge("Lighting.color", "Bokeh.color");
```

**Focus power.** The thin-lens CoC is `cocScale · (P − 1/z)`, with focus power `P = 1 / focal distance`. It is linear
in P, so a varying focus is a per-pixel P (FocusField.slang):

- *Tilt.* Every plane has 1/z linear in the view-space slope `t = (x/z, y/z)` of a pixel's ray. The tilted plane
  through the on-axis focus therefore has `P(t) = P₀ · (1 − tan(tiltAngle) · b·t)`, where
  `b = (−sin, cos)(tiltAxisAngle)` points across the hinge. A positive tilt about the horizontal hinge moves the focus
  farther towards the top of the frame, like a ground plane. About a vertical hinge (90°), it moves the focus nearer
  towards the right. A plane through the on-axis focus point rising by `c` per unit of depth is in focus everywhere for
  `tiltAngle = atan(1/c)`. Where a steep plane would pass behind the camera, P is clamped at 0 (focus at infinity).
- *Split diopter.* `P += m · (1/splitFocalDistance − P₀)`. Here `m = smoothstep(−w/2, w/2, s)`, where `s` is the
  signed distance into the diopter side in image heights and `w = splitSoftness`. Image positions are centred and
  y up, with x scaled by the aspect ratio. With `w = 0`, m is 1 where `s ≥ 0` and 0 elsewhere. Power blends linearly,
  the way a lens's power adds. In a real split diopter, the defocused glass edge mixes a sharp and a blurred image; a
  single CoC per pixel blends their focus instead.

**Boundary crossings.** ApertureBokeh scatters each pixel with its own CoC. A near subject that crosses the boundary
is sharp on the diopter side, up to its silhouette over the blurred background there. On the main-lens side it is a
defocused foreground whose blur spreads over the sharp background. Footprints are not clipped at the line, which
matches the optics for points whose light passes wholly through one half. So within one CoC of the boundary, blur
from one side overlaps the other: the defocused half of the subject veils its sharp half, and the diopter side's
blurred background spills a little into the main-lens side.

**CoC field contract.** The field is an RG32Float texture at the frame size. r is the signed CoC radius in pixels:
negative in front of the focus, unclamped (ApertureBokeh clamps to its `maxCoC`). g is the view depth along the
camera's forward axis, which orders the gather's layers. Any producer of this format can drive ApertureBokeh.

**Exactness and cost.** Both passes run the same CoC kernel (BokehCoc.cs.slang). With `tiltAngle` 0 and no added
diopter power, every focus term is a product with zero. The field is then bit for bit ApertureBokeh's own thin-lens
CoC, and so is the final image. The pass is one dispatch with one posW load per pixel. It owns no textures or
history, and every parameter is a plain property, so shots can set them per frame from any clock (random access).
Invalid or unknown properties throw and leave the previous state unchanged.

Original implementation under the project's licence; no Shadertoy or NC source adapted.
