# Aperture bokeh

`ApertureBokeh` is thin-lens depth of field whose bokeh takes the shape of the aperture: a disc, an iris of 5–9
straight blades, or the upright ovals of anamorphic lenses (The Grand Budapest Hotel, Star Trek 2009). It uses a
signed circle of confusion (CoC), so a defocused foreground spreads over sharp background, as in the shallow focus
of Blade Runner 2049, while a defocused background never bleeds onto a sharp foreground. It complements
`DepthOfField`, whose single normalised gather lets sharp pixels swallow foreground blur. The lens follows
`DepthOfField`: the scene camera's `apertureRadius` and `focalDistance` (or explicit overrides) and view depth
from `posW`. Place it before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear HDR | Image to defocus |
| `posW` | RGBA32Float | World position from GBufferRaster; `w = 0` where there is no geometry (needed unless `cocField` is connected) |
| `cocField` (optional) | RG32Float | A CoC field, e.g. from `SpatialFocusField`: r = signed CoC in pixels, g = view depth. Replaces the thin-lens CoC; the lens properties are then unused |
| `dst` | RGBA32Float | Defocused colour; alpha = `color` alpha |

| Property | Range / default | Meaning |
|---|---|---|
| useCamera | bool / true | Take aperture radius and focal distance from the scene camera |
| apertureRadius | 0–100 / 0.05 | Lens radius in scene units (without `useCamera` or a scene) |
| focalDistance | 0.001–1e6 / 5 | View depth of the focal plane (without `useCamera` or a scene) |
| fovY | 1–179° / 45 | Vertical field of view, used only without a scene |
| farDepth | 0.001–1e30 / 1e6 | View depth of pixels without geometry |
| maxCoC | 1–64 px / 16 | Largest CoC radius; bounds the gather (cost grows with maxCoC²) |
| shape | Disc, Polygon, Anamorphic / Disc | Aperture shape |
| bladeCount | 5–9 / 6 | Iris blades (Polygon) |
| rotation | −360–360° / 0 | Counter-clockwise turn of the iris or oval; at 0 a vertex points up and ovals stand upright |
| anamorphicSqueeze | 1–4 / 2 | Oval height over width (Anamorphic) |
| highlightGain | 0–8 / 0.5 | Extra energy scattered by defocused highlights, up to 1 + gain |
| highlightThreshold | 0.001–65504 / 1 | Luminance where emphasis starts; full emphasis at twice the threshold |

```ts
const bokeh = new ApertureBokeh(device, new Properties({ shape: "Anamorphic", anamorphicSqueeze: 2, maxCoC: 24 }));
graph.addPass(bokeh, "Bokeh");
graph.addEdge("Lighting.color", "Bokeh.color");
graph.addEdge("GBuffer.posW", "Bokeh.posW");
graph.addEdge("Bokeh.dst", "ToneMapper.src");
```

**CoC.** For lens radius A, focal distance zf and a frame H pixels high:
`coc(z) = A · H / (2 tan(fovY / 2)) · (1/zf − 1/z)`, in pixels. It is negative in front of the focal plane (near
field) and positive behind it (far field). |coc| is DepthOfField's CoC. It is clamped to ±`maxCoC`. A connected
`cocField` supplies the CoC per pixel instead (see docs/spatial-focus-field.md for the contract). With a uniform
focus (a SpatialFocusField without tilt or diopter), the result equals the thin-lens path bit for bit.

**Footprints.** Every pixel spreads its colour uniformly over its footprint: the aperture shape scaled by |coc|. Shapes
are inscribed in the CoC circle: polygon vertices lie on it, and the oval's long semi-axis equals it, so the short one
is |coc| / squeeze. Behind the focal plane the footprint is the shape as authored. In front of it, the footprint is
point-reflected, as front and back bokeh of an odd-bladed iris are in a real lens. Edges are anti-aliased with a
one-pixel coverage ramp centred on the boundary. In-focus pixels (|coc| ≤ 0.5) cover only themselves.

**Algorithm.** There are four compute dispatches: the CoC field (signed CoC and view depth), the scatter source with a
16 × 16 tile maximum, a tile dilation into a conservative gather reach, and the gather. The gather is scatter-as-gather:
each pixel visits every pixel within its tile's reach and sorts it into two layers.

- The *veil* holds defocused foreground taps: in front of the focal plane and not farther than the pixel, unless the
  pixel is itself in front of the focal plane. They reach the pixel with their full footprint.
- The *background* holds every other tap. A tap behind the pixel reaches it only within the pixel's own CoC, so a sharp
  foreground stays sharp. For a defocused foreground pixel, the background estimate uses the taps within its CoC.

Each tap weighs coverage / footprint area. The background is normalised, and the veil keeps its summed coverage as
opacity: `dst = lerp(background, veil, saturate(veil coverage))`.

**Cost.** The tap budget is every offset within the reach. Fully defocused pixels cost about π(maxCoC + 0.5)² taps:
≈ 860 at maxCoC 16, ≈ 3300 at 32 and ≈ 13 000 at 64. A tile that no footprint reaches costs one tap per pixel.
Each thread group is one tile, so all of its threads loop over the same offsets. Measured on an RTX 4080 SUPER at
1920 × 1080 (wall clock, including submission):

| Frame | Time |
|---|---|
| In focus | 3.7 ms |
| Fully defocused, maxCoC 16 | 9.8 ms (disc), 20.6 ms (9 blades) |
| Fully defocused, maxCoC 32 | 30 ms (disc), 69 ms (9 blades) |
| Fully defocused, maxCoC 64 | 113 ms (disc) |

**Highlight emphasis.** Spreading a highlight over a footprint of area a divides its brightness by a, so defocused
highlights with moderate HDR values fade after tone mapping. Emphasis multiplies the scattered colour by
`1 + gain · saturate((luminance − threshold) / threshold) · saturate((|coc| − 0.5) / 2)`. It only touches pixels
that spread. The default (gain 0.5) adds half the energy to highlights at twice the threshold or brighter. Set
`highlightGain` to 0 for energy-conserving output.

**Exactness and energy.** A pixel that no other footprint reaches, such as an in-focus pixel away from defocused
foreground, is written bit for bit. A zero aperture is the identity. With emphasis off, scattering over a plane of
constant depth conserves energy exactly, up to float rounding. Occlusion at depth edges removes or reweights light by
design. Taps beyond the frame repeat the edge pixels.

**Limits.** The veil sits over one background estimate. Where two defocused foreground layers overlap, they mix
instead of occluding each other. A defocused foreground cannot show background it hides in the single input
layer: the estimate comes from neighbouring background pixels.

**Resources and determinism.** The pass owns, per frame size, an RG32Float CoC field (not allocated while `cocField`
is connected) and an RGBA32Float scatter source (24 bytes per pixel, ≈ 50 MB at 1920 × 1080) plus two R32Float tile
maps. They are reallocated when the size
changes. `allocatedBytes` reports their size and `dispose(context)` frees them; RenderGraph has no teardown hook. No
history is kept: the output is a pure function of the inputs and the properties, with a fixed loop order and no
atomics. Invalid or unknown properties throw and leave the previous state unchanged.

Original implementation under the project's licence; no Shadertoy or NC source adapted.
