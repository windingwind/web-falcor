# Glass refraction

`GlassRefraction` puts what lies behind glass back into a raster frame. `DeferredLighting` shades a transmissive
material like an opaque one: it scales the diffuse term by `1 − specularTransmission` and transmits no background, so
glass reads as dark or mirror-like. This pass refracts the view ray at each glass pixel with Snell's law, displaces it
through a slab of `thickness`, looks up the glass-free background at the refracted position, blurs it by material
roughness, tints it with the transmission colour and Beer–Lambert absorption, and mixes it with reflected light by the
exact dielectric Fresnel reflectance. It is a screen-space approximation for the raster and stylised pipelines; the
path tracers (below) remain the reference. Place it after lighting and before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `vbuffer` | RGBA32Uint | V-buffer of the full scene, glass included (`GBufferRaster` or `VBufferRaster`) |
| `color` | RGBA, linear HDR | Lit frame; every pixel without glass passes through bit for bit |
| `background` (optional) | RGBA, linear HDR | Lit frame without the glass; default `color` (see Limits) |
| `backgroundPosW` (optional) | RGBA32Float | World position of that background, `w = 0` for sky (e.g. its `GBufferRaster.posW`) |
| `reflection` (optional) | RGBA, linear HDR | Radiance arriving from the mirror direction (e.g. a screen-space reflection trace); default the env map, or black |
| `dst` | RGBA32Float | Frame with refracted glass; alpha = `color` alpha |
| `transmission` (optional) | R32Float | Blend weight per pixel; 0 = untouched |
| `refractedPixel` (optional) | RG32Float | Background sample position in pixels (pixel centres at x + 0.5); the pixel's own centre where untouched |

| Property | Range / default | Meaning |
|---|---|---|
| thicknessModel | Material, Thin, Slab / Material | Thin: no displacement. Slab: parallel-sided slab of `thickness`. Material: Thin where the material has the thin-surface flag, Slab otherwise |
| thickness | 0–100 / 0.05 | Slab thickness in scene units; also the absorption path scale in both models |
| backgroundDistance | 0.001–10 000 / 2 | Without `backgroundPosW`, the background is assumed this far behind the surface along the view ray |
| roughnessBlur | 0–64 px / 8 | Standard deviation of the background blur at roughness 1 |
| offscreen | Clamp, EnvMap / Clamp | A refracted sample outside the frame takes the nearest edge pixel, or the env map along the ray (Clamp without an env map) |
| envReflection | bool / true | Reflect the scene env map when no `reflection` input is connected |
| strength | 0–1 / 1 | Multiplies every material's transmission weight; 0 = bypass (`dst = color` bit for bit) |

```ts
// Glass-free background: a second G-buffer whose clip buffer hides the glass instances (GBufferRaster clipBuffer).
graph.addPass(createPass(device, "GBufferRaster", {}), "G");
graph.addPass(createPass(device, "GBufferRaster", {}), "GOpaque");
graph.addPass(createPass(device, "DeferredLighting", {}), "L");
graph.addPass(createPass(device, "DeferredLighting", {}), "LOpaque");
graph.addPass(new GlassRefraction(device, new Properties({ thicknessModel: "Slab", thickness: 0.02 })), "Glass");
graph.addEdge("G.vbuffer", "L.vbuffer");
graph.addEdge("GOpaque.vbuffer", "LOpaque.vbuffer");
graph.addEdge("G.vbuffer", "Glass.vbuffer");
graph.addEdge("L.color", "Glass.color");
graph.addEdge("LOpaque.color", "Glass.background");
graph.addEdge("GOpaque.posW", "Glass.backgroundPosW");
graph.setInput("GOpaque.clipBuffer", glassClipBuffer); // threshold 1, mode 1 for every glass instance
```

**Which pixels are glass.** The V-buffer hit is rebuilt into the scene's `ShadingData`, as in `DeferredLighting`. A
`StandardMaterial` with `specularTransmission > 0` is glass, with weight `w = specularTransmission · strength`. The
IoR and thin-surface flag come from the material header, the transmission colour (and texture) and
`volumeAbsorption` from the material data, roughness and the normal-mapped shading normal from the material instance.
These are the fields pyscenes set on `StandardMaterial` (`specularTransmission`, `indexOfRefraction`, `thinSurface`,
`transmissionColor`, `volumeAbsorption`); the glTF importer drops `KHR_materials_transmission/ior/volume`, so imported
glass needs those edits. No G-buffer change was needed: the material ID in the V-buffer reaches all of them. Other
material types (PBRT dielectrics, hair, cloth) and `diffuseTransmission` are treated as opaque.

**Optics.** With the shading normal N facing the viewer, the view ray D and η = n_outside / n_glass (inverted when the
viewer is behind the surface):
- Snell refraction `T = η D + (η cos i − cos t) N`, `cos t = sqrt(1 − η² (1 − cos² i))`; total internal reflection
  (only possible from inside) transmits nothing;
- exact unpolarised Fresnel `F = (r_s² + r_p²) / 2` (4 % at normal incidence for IoR 1.5, 75 % at cos i = 0.05);
- slab displacement: the ray leaves a parallel-sided slab along D, shifted by `s = thickness · (T / cos t − D / cos i)`.
  The background point B (from `backgroundPosW`, else `backgroundDistance` along D) moves to B + s, the point where
  the displaced ray meets the plane through B parallel to the surface. The sample position is the pixel centre plus the
  screen offset between B + s and B. A sky background is infinitely far, where the parallel shift does not move the
  image;
- transmission `T_rgb = transmissionColor · exp(−volumeAbsorption · thickness / cos t)` (Beer–Lambert);
- roughness blur: a 5 × 5 Gaussian of σ = roughness · `roughnessBlur` pixels, taps 0.75 σ apart (±1.5 σ), each tap
  bilinear with clamp-to-edge;
- `glass = F · reflection + (1 − F) · T_rgb · background(sample)` and `dst = (1 − w) · color + w · glass`.

`GlassOptics.ts` holds the float64 reference of each formula (exported). IoR 1 is exact: the ray is not bent or
displaced, F = 0, so smooth, untinted, index-matched glass shows the background bit for bit.

**Cost.** One compute dispatch. Every pixel decodes its V-buffer hit and reads the material header; glass pixels
rebuild the shading data and material instance (as `DeferredLighting` does without its lights) and take one bilinear
lookup (4 loads), or 25 for rough glass (100 loads). Not yet measured.

**Limits.**
- Only the parallel-slab model: curved backs (spheres, lenses, bottles) neither focus nor invert the image, and every
  glass surface uses the one `thickness`. Back-face depth is not used.
- Only the front-most glass layer. The background must exclude every glass instance; glass left in it shows as its
  own opaque shading.
- Without a `background` input the pass samples `color`, where the area behind the glass is the glass itself: the
  refracted image then shows the glass's own shading. Connect a glass-free background for a correct result.
- Screen space: content outside the frame is missing (Clamp or EnvMap), and the sample is not depth-tested, so an
  object between the glass and the background point can leak into the refraction.
- At full transmission `dst` replaces the lit glass pixel, including the analytic highlights `DeferredLighting` put on
  it; route reflections through `reflection` (env map by default).
- No dispersion, caustics, coloured shadows or light transport through the glass; the blur width is in pixels, not
  scaled by the distance to the background.

**What the path tracers already do (inventory).** `PathTracer` samples the full `StandardBSDF`: delta and rough
dielectric transmission with the header IoR, diffuse transmission, nested dielectrics with priorities (interior list),
Beer–Lambert absorption from `volumeAbsorption` inside the medium, and thin surfaces (no interior). `MinimalPathTracer`
samples the same BSDF lobes and offsets transmitted rays through the surface, but keeps no interior list and applies no
volume absorption. In the raster path, `GBufferRaster`'s `mtlData` carries the material ID, header bits and lobe mask
(no IoR or transmission amount), and `DeferredLighting` shades glass as described at the top: its analytic-light
`Material` model includes the transmission lobes for lights behind the surface, the env term uses the specular
albedo, which is 0 for fully transmissive materials, and nothing behind the surface is shown.

**Determinism.** The pass keeps no state and reads no clock: the output is a pure function of the inputs, the scene and
the properties, with a fixed tap order and no atomics. Invalid or unknown properties throw and leave the previous state
unchanged.

Original implementation under the project's licence; no Shadertoy or NC source adapted. References: Snell's law and the
Fresnel equations for unpolarised light, and Beer–Lambert attenuation, as in Pharr, Jakob and Humphreys, *Physically
Based Rendering*, 4th ed. (sections 9.3 and 11.1); the screen-space refraction idea (offset a lookup into the opaque
image by the refracted direction) follows Sousa, "Generic Refraction Simulation", GPU Gems 2, chapter 19 (2005), and
Wyman, "An Approximate Image-Space Approach for Interactive Refraction", SIGGRAPH 2005, which uses back-face depth for
curved objects and is not implemented here. No code was taken from either.
