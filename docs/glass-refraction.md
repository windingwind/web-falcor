# Glass refraction

`GlassRefraction` puts what lies behind glass back into a raster frame. `DeferredLighting` shades a transmissive
material like an opaque one: it scales the diffuse term by `1 − specularTransmission` and transmits no background, so
glass reads as dark or mirror-like. This pass refracts the view ray at each glass pixel with Snell's law, displaces it
through a slab of `thickness`, finds what the displaced ray sees behind the glass, tints it with the transmission
colour and Beer–Lambert absorption, and mixes it with reflected light by the exact dielectric Fresnel reflectance. It
is a one-bounce approximation for the raster and stylised pipelines; the path tracers (below) remain the reference.
Place it after lighting and before tone mapping.

By default it needs nothing but the V-buffer and the lit frame (`backgroundSource` and `reflectionSource`
`RayTraced`): the pass traces the displaced ray and the mirror ray itself through the scene's software BVH, skipping
every transmissive triangle, and shades the first opaque hit. The batch-6 screen-space behaviour (a glass-free
`background` image the graph must provide, and env-map-only reflections) stays available as `ScreenSpace` / `EnvMap`.

```ts
// See-through glass in any raster graph: no second G-buffer, no clip buffer.
graph.addPass(createPass(device, "GBufferRaster", {}), "G");
graph.addPass(createPass(device, "DeferredLighting", {}), "L");
graph.addPass(new GlassRefraction(device, new Properties({})), "Glass");
graph.addEdge("G.vbuffer", "L.vbuffer");
graph.addEdge("G.vbuffer", "Glass.vbuffer");
graph.addEdge("L.color", "Glass.color");
```

| Input / output | Format | Meaning |
|---|---|---|
| `vbuffer` | RGBA32Uint | V-buffer of the full scene, glass included (`GBufferRaster` or `VBufferRaster`) |
| `color` | RGBA, linear HDR | Lit frame; every pixel without glass passes through bit for bit |
| `background` (optional) | RGBA, linear HDR | `ScreenSpace` only: lit frame without the glass; default `color` (see Limits) |
| `backgroundPosW` (optional) | RGBA32Float | `ScreenSpace` only: world position of that background, `w = 0` for sky (e.g. its `GBufferRaster.posW`) |
| `reflection` (optional) | RGBA, linear HDR | Radiance arriving from the mirror direction (e.g. a screen-space reflection trace); overrides `reflectionSource` |
| `dst` | RGBA32Float | Frame with refracted glass; alpha = `color` alpha |
| `transmission` (optional) | R32Float | Blend weight per pixel; 0 = untouched |
| `refractedPixel` (optional) | RG32Float | Position in pixels (pixel centres at x + 0.5) of what the glass shows: `ScreenSpace` the background sample (clamped to the frame), `RayTraced` the projected first opaque hit, or the projected ray direction on a miss (not clamped; the pixel centre behind the camera); the pixel's own centre where untouched |

| Property | Range / default | Meaning |
|---|---|---|
| backgroundSource | RayTraced, ScreenSpace / RayTraced | RayTraced: trace the displaced ray past the glass and shade the first opaque hit. ScreenSpace: look it up in `background` (batch 6) |
| reflectionSource | RayTraced, EnvMap / RayTraced | RayTraced: trace the mirror ray past the glass and shade its hit, the env map on a miss. EnvMap: the env map only (batch 6). A `reflection` input overrides both |
| roughRays | integer 1–16 / 4 | Rays per rough glass pixel and traced direction (a fixed cone, see Optics); 1 = one sharp ray |
| thicknessModel | Material, Thin, Slab / Material | Thin: no displacement. Slab: parallel-sided slab of `thickness`. Material: Thin where the material has the thin-surface flag, Slab otherwise |
| thickness | 0–100 / 0.05 | Slab thickness in scene units; also the absorption path scale in both models |
| backgroundDistance | 0.001–10 000 / 2 | `ScreenSpace`: without `backgroundPosW`, the background is assumed this far behind the surface along the view ray |
| roughnessBlur | 0–64 px / 8 | `ScreenSpace`: standard deviation of the background blur at roughness 1 |
| offscreen | Clamp, EnvMap / Clamp | `ScreenSpace`: a refracted sample outside the frame takes the nearest edge pixel, or the env map along the ray (Clamp without an env map) |
| envReflection | bool / true | Reflect the scene env map where the reflection sees no geometry (every pixel in `EnvMap` mode); false = black there |
| strength | 0–1 / 1 | Multiplies every material's transmission weight; 0 = bypass (`dst = color` bit for bit) |

```ts
// ScreenSpace (batch 6): a glass-free background from a second G-buffer whose clip buffer hides the glass instances (GBufferRaster clipBuffer).
graph.addPass(createPass(device, "GBufferRaster", {}), "G");
graph.addPass(createPass(device, "GBufferRaster", {}), "GOpaque");
graph.addPass(createPass(device, "DeferredLighting", {}), "L");
graph.addPass(createPass(device, "DeferredLighting", {}), "LOpaque");
graph.addPass(
    new GlassRefraction(device, new Properties({ backgroundSource: "ScreenSpace", thicknessModel: "Slab", thickness: 0.02 })),
    "Glass",
);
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
  `RayTraced` traces the segment through the slab along T (length `thickness / cos t`; an opaque surface inside it is
  what the glass shows) and then the exit ray from `P + T · thickness / cos t` along D. `Thin` and index-matched glass
  trace D from the surface. In `ScreenSpace` the background point B (from `backgroundPosW`, else `backgroundDistance` along D) moves to B + s, the point where
  the displaced ray meets the plane through B parallel to the surface. The sample position is the pixel centre plus the
  screen offset between B + s and B. A sky background is infinitely far, where the parallel shift does not move the
  image;
- transmission `T_rgb = transmissionColor · exp(−volumeAbsorption · thickness / cos t)` (Beer–Lambert);
- traced hits (`GlassSceneRadiance.slangh`): every ray skips transmissive triangles (StandardMaterial with
  `specularTransmission > 0`) and alpha-tested cut-outs. The first opaque hit is shaded as `DeferredLighting` does in
  its default `brdf: Material`: emission, each analytic light through `evalLightApproximate` times the material's
  `eval`, shadowed by a visibility ray (which also skips glass), and the env light as SH9 diffuse irradiance (the same
  `EnvSH` projection) plus the env map in the hit's mirror direction times its specular albedo. A miss returns the env
  map along the ray (lod roughness × mip count), or black;
- rough glass, traced: `roughRays` rays on a Vogel spiral, `normalize(d + α r_k (cos φ_k t + sin φ_k b))` with
  `α = roughness²`, `r_k = sqrt((k + 0.5) / N)`, `φ_k = k · golden angle`, averaged with equal weights
  (`GlassOptics.roughConeOffsets`). It is a fixed pattern, not a sampled GGX lobe: deterministic, but at high roughness
  the N copies can show as separate images;
- `ScreenSpace` roughness blur: a 5 × 5 Gaussian of σ = roughness · `roughnessBlur` pixels, taps 0.75 σ apart (±1.5 σ), each tap
  bilinear with clamp-to-edge;
- `glass = F · reflection + (1 − F) · T_rgb · background(sample)` and `dst = (1 − w) · color + w · glass`.

`GlassOptics.ts` holds the float64 reference of each formula (exported). IoR 1 is exact: the ray is not bent or
displaced, F = 0, so smooth, untinted, index-matched glass shows the background bit for bit.

**Cost.** One compute dispatch (plus a one-workgroup SH projection when the env map changes). Every pixel decodes its
V-buffer hit and reads the material header; only glass pixels do more. `RayTraced`, per glass pixel with L analytic
lights: smooth glass traces 1 background ray (2 for a slab: the inside segment and the exit ray) and 1 reflection ray,
plus L shadow rays at each ray that hits something: at most 3 + 2L rays (5 with one light). Rough glass traces
`roughRays` = N rays per direction: at most 1 + 2N(1 + L) rays (17 at the default N = 4 with one light). At 1080p
with glass on 40 % of the frame (0.83 M pixels) that is about 4 M rays per frame for smooth slab glass under one
light, 14 M for rough glass; each is a software-BVH traversal in a compute shader (no hardware ray tracing on
WebGPU). Not yet measured. `ScreenSpace` takes one bilinear lookup (4 loads), or 25 for rough glass (100 loads); 0.235
ms at 1080p with glass on about 40 % of the frame (batch-6 run b6-metrics1, vp11).

**Limits.**
- `RayTraced` shows one bounce: the traced hit is shaded with direct light only (no interreflection), the env
  specular term of a traced hit is not occluded (`DeferredLighting`'s `envSpecularOcclusion` is not mirrored), and
  textures are read at level 0. Only triangle meshes are traced: SDF grids, curves and displaced triangles are
  invisible behind glass and in reflections. Glass is skipped by every ray, including shadow rays: clear glass casts
  no shadow and neither tints nor focuses light (no caustics). `PathTracer` treats glass in shadow rays as opaque for
  analytic lights, so lit floors under glass roofs are brighter here than in its frames.
- Glass behind glass is skipped, not refracted again: a second pane, a glass back face or a glass object behind a
  window adds neither its tint nor its shift (one interface pair per pixel, the front-most one).
- Only the parallel-slab model: curved backs (spheres, lenses, bottles) neither focus nor invert the image, and every
  glass surface uses the one `thickness`. Back-face depth is not used.
- `ScreenSpace`: only the front-most glass layer. The background must exclude every glass instance; glass left in it
  shows as its own opaque shading.
- `ScreenSpace` without a `background` input samples `color`, where the area behind the glass is the glass itself: the
  refracted image then shows the glass's own shading. Connect a glass-free background for a correct result.
- `ScreenSpace`: content outside the frame is missing (Clamp or EnvMap), and the sample is not depth-tested, so an
  object between the glass and the background point can leak into the refraction.
- At full transmission `dst` replaces the lit glass pixel, including the analytic highlights `DeferredLighting` put on
  it; the traced reflection brings back reflected scene objects and lit surfaces, not the specular highlights of the
  analytic lights themselves (lights are not geometry).
- No dispersion, caustics or coloured shadows; the `ScreenSpace` blur width is in pixels, not scaled by the distance
  to the background.

**What the path tracers already do (inventory).** `PathTracer` samples the full `StandardBSDF`: delta and rough
dielectric transmission with the header IoR, diffuse transmission, nested dielectrics with priorities (interior list),
Beer–Lambert absorption from `volumeAbsorption` inside the medium, and thin surfaces (no interior). `MinimalPathTracer`
samples the same BSDF lobes and offsets transmitted rays through the surface, but keeps no interior list and applies no
volume absorption. In the raster path, `GBufferRaster`'s `mtlData` carries the material ID, header bits and lobe mask
(no IoR or transmission amount), and `DeferredLighting` shades glass as described at the top: its analytic-light
`Material` model includes the transmission lobes for lights behind the surface, the env term uses the specular
albedo, which is 0 for fully transmissive materials, and nothing behind the surface is shown.

**Determinism.** The pass keeps no state and reads no clock: the output is a pure function of the inputs, the scene and
the properties, with a fixed tap and ray order, a fixed (unseeded) rough-glass pattern and no atomics. The cached SH9
projection of the env map is recomputed whenever the env map object changes and is itself deterministic (fixed-order
reduction). Invalid or unknown properties throw and leave the previous state
unchanged.

Original implementation under the project's licence; no Shadertoy or NC source adapted. References: Snell's law and the
Fresnel equations for unpolarised light, and Beer–Lambert attenuation, as in Pharr, Jakob and Humphreys, *Physically
Based Rendering*, 4th ed. (sections 9.3 and 11.1); the screen-space refraction idea (offset a lookup into the opaque
image by the refracted direction) follows Sousa, "Generic Refraction Simulation", GPU Gems 2, chapter 19 (2005), and
Wyman, "An Approximate Image-Space Approach for Interactive Refraction", SIGGRAPH 2005, which uses back-face depth for
curved objects and is not implemented here. The rough-glass ray pattern is a Vogel spiral (H. Vogel, "A better way to
construct the sunflower head", Mathematical Biosciences 44, 1979) in the orthonormal basis of Duff et al., "Building
an Orthonormal Basis, Revisited", JCGT 6(1), 2017; SH9 irradiance follows Ramamoorthi and Hanrahan, "An Efficient
Representation for Irradiance Environment Maps", SIGGRAPH 2001 (via `DeferredLighting`'s existing code). No code was
taken from any of them.
