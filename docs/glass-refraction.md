# Glass refraction

`ForwardTranslucency` (fed by `SceneColorPyramid` and opaque-only `GBufferRaster` depth) is the default raster glass and
translucency path across production factories (D141 A). `GlassRefraction` is an explicit optional ray-traced refraction
node, never auto-selected: place it in a graph when software-BVH two-interface dielectric body traversal or off-screen
disoccluded receiver shading is required.

`GlassRefraction` puts what lies behind glass back into a raster frame. `DeferredLighting` shades a transmissive
material like an opaque one: it scales the diffuse term by `1 − specularTransmission` and transmits no background, so
glass reads as dark or mirror-like. This pass refracts the view ray at each glass pixel with Snell's law, displaces it
through a slab of `thickness`, finds what the displaced ray sees behind the glass, tints it with the transmission
colour and Beer–Lambert absorption, and mixes it with reflected light by the exact dielectric Fresnel reflectance. It
is an optional one-bounce ray-traced node for the raster and stylised pipelines; the path tracers (below) remain the
multi-bounce reference. Place it after lighting and before tone mapping.

By default it needs the V-buffer, the lit frame, and the graph's `EnvPrefilterPass` pair when `requirePrefiltered` is
enabled (`backgroundSource` and `reflectionSource` `RayTraced`): the pass traces the refracted ray and the mirror ray
itself through the scene's software BVH and shades the first opaque hit. Solid glass (no thin-surface flag) is followed
through its own back faces and refracted out; past the glass every transmissive triangle is skipped. Rough glass is a
per-pixel turned cone of rays, blurred. The batch-6 screen-space behaviour (a glass-free `background` image the graph
must provide, and env-map-only reflections) stays available as `ScreenSpace` / `EnvMap`.

```ts
// Explicit optional RT glass node in a raster graph (EnvPrefilterPass supplies glossy cubemap + L2 SH):
graph.addPass(createPass(device, "GBufferRaster", {}), "G");
graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" }), "Env");
graph.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true }), "Sky");
graph.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "L");
graph.addPass(new GlassRefraction(device, new Properties({ requirePrefiltered: true })), "Glass");
graph.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
graph.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
graph.addEdge("Env.envPrefiltered", "L.envPrefiltered");
graph.addEdge("Env.envIrradianceSH", "L.envIrradianceSH");
graph.addEdge("Env.envPrefiltered", "Glass.envPrefiltered");
graph.addEdge("Env.envIrradianceSH", "Glass.envIrradianceSH");
graph.addEdge("G.vbuffer", "Sky.vbuffer");
graph.addEdge("Sky.skyIndirect", "L.skyIndirect");
graph.addEdge("G.vbuffer", "L.vbuffer");
graph.addEdge("G.vbuffer", "Glass.vbuffer");
graph.addEdge("L.color", "Glass.color");
```

| Input / output | Format | Meaning |
|---|---|---|
| `vbuffer` | RGBA32Uint | V-buffer of the full scene, glass included (`GBufferRaster` or `VBufferRaster`) |
| `color` | RGBA, linear HDR | Lit frame; every pixel without glass passes through bit for bit |
| `envPrefiltered` (optional / paired) | TextureCube | `EnvPrefilterPass.envPrefiltered` GGX-filtered environment radiance (required when `requirePrefiltered: true`) |
| `envIrradianceSH` (optional / paired) | RawBuffer (144 B) | `EnvPrefilterPass.envIrradianceSH` nine L2 SH radiance coefficients (required when `requirePrefiltered: true`) |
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
| roughRays | integer 1–16 / 4 | Rays per rough glass pixel and traced direction (a per-pixel turned cone, see Optics); 1 = one sharp ray |
| shadowsThroughGlass | bool / false | Traced hits: false = glass stops shadow rays of analytic lights (as `DeferredLighting`'s shadows and `PathTracer`'s light samples); true = clear glass lets them through |
| skyVisibility | bool / true | Traced hits: scale the SH sky light by the share of 4 cosine rays that escape (glass passed); false = unshadowed sky |
| thicknessModel | Material, Thin, Slab / Material | Thin: no displacement. Slab: parallel-sided slab of `thickness`. Material: Thin where the material has the thin-surface flag; otherwise `RayTraced` traces the body's back faces (Slab when it has none) and `ScreenSpace` uses Slab |
| thickness | 0–100 / 0.05 | Slab thickness in scene units; also the absorption path scale in both models |
| backgroundDistance | 0.001–10 000 / 2 | `ScreenSpace`: without `backgroundPosW`, the background is assumed this far behind the surface along the view ray |
| roughnessBlur | 0–64 px / 8 | Standard deviation of the background blur at roughness 1 (`ScreenSpace`: 5 × 5 bilinear taps; `RayTraced`: dense gather over the traced background of glass pixels) |
| offscreen | Clamp, EnvMap / Clamp | `ScreenSpace`: a refracted sample outside the frame takes the nearest edge pixel, or the env map along the ray (Clamp without an env map) |
| alphaBlendRays | Stochastic, Cutout / Stochastic | A glTF BLEND surface (alpha < 1) met by a traced glass ray (refracted, mirror, body rays): Stochastic = the ray passes it with probability 1 - alpha (a null event as in Cycles' transparent closure, Mitsuba's `mask` and pbrt's alpha test) and otherwise hits it, so the mean over accumulated frames is the linear blend (alpha 0 and 1 are exact; single frames are noisy). Cutout = an opaque hit whatever the alpha (the behaviour before A485) |
| envReflection | bool / true | Reflect the scene env map where the reflection sees no geometry (every pixel in `EnvMap` mode); false = black there |
| strength | 0–1 / 1 | Multiplies every material's transmission weight; 0 = bypass (`dst = color` bit for bit) |

```ts
// ScreenSpace (batch 6): a glass-free background from a second G-buffer whose clip buffer hides the glass instances (GBufferRaster clipBuffer).
graph.addPass(createPass(device, "GBufferRaster", {}), "G");
graph.addPass(createPass(device, "GBufferRaster", {}), "GOpaque");
graph.addPass(createPass(device, "SkyVisibility", {}), "Sky");
graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "L");
graph.addPass(createPass(device, "SkyVisibility", {}), "SkyOpaque");
graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "LOpaque");
graph.addPass(
    new GlassRefraction(device, new Properties({ backgroundSource: "ScreenSpace", thicknessModel: "Slab", thickness: 0.02 })),
    "Glass",
);
graph.addEdge("G.vbuffer", "Sky.vbuffer");
graph.addEdge("Sky.skyIndirect", "L.skyIndirect");
graph.addEdge("G.vbuffer", "L.vbuffer");
graph.addEdge("GOpaque.vbuffer", "SkyOpaque.vbuffer");
graph.addEdge("SkyOpaque.skyIndirect", "LOpaque.skyIndirect");
graph.addEdge("GOpaque.vbuffer", "LOpaque.vbuffer");
graph.addEdge("G.vbuffer", "Glass.vbuffer");
graph.addEdge("L.color", "Glass.color");
graph.addEdge("LOpaque.color", "Glass.background");
graph.addEdge("GOpaque.posW", "Glass.backgroundPosW");
// Threshold 1, mode 1 for every glass instance. Share the clip state with both lighting passes.
graph.setInput("GOpaque.clipBuffer", glassClipBuffer);
graph.setInput("SkyOpaque.clipBuffer", glassClipBuffer);
graph.setInput("LOpaque.clipBuffer", glassClipBuffer);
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
- glass body (`RayTraced`, Material model, no thin-surface flag): from the entry point the refracted ray finds the
  closest triangle of any material. An opaque one is what the glass shows; a transmissive one is the body's back face,
  where the ray refracts out with the inverse index ratio and the interpolated vertex normal, or reflects internally
  and goes on (at most 4 interfaces, then it transmits nothing). No triangle at all means an open sheet: the slab
  model takes over. The path length inside replaces `thickness / cos t` in Beer–Lambert. Fresnel is applied at the
  entry only;
- transmission `T_rgb = transmissionColor · exp(−volumeAbsorption · L)`, L = `thickness / cos t` or the traced path
  inside a body (Beer–Lambert);
- traced hits (`GlassSceneRadiance.slangh`): every ray skips transmissive triangles (StandardMaterial with
  `specularTransmission > 0`) and alpha-tested cut-outs. The first opaque hit is shaded as `DeferredLighting` does in
  its unified material model: emission, each analytic light through `evalLightApproximate` times the material's
  `eval`, shadowed by a visibility ray (stopped by glass unless `shadowsThroughGlass`), and the env light as SH9
  diffuse irradiance (`EnvPrefilterPass.envIrradianceSH`, or the unwired legacy workgroup SH projection) times the sky visibility (`skyVisibility`: the share of four
  stratified cosine rays around the normal that escape past glass), plus the env map in the hit's mirror direction
  times its specular albedo where that mirror ray escapes (as `DeferredLighting`'s env-specular occlusion). A miss
  returns the env map along the ray (lod roughness × mip count), or black;
- rough glass, traced: `roughRays` rays on a Vogel spiral, `normalize(d + α r_k (cos(φ_k + ρ) t + sin(φ_k + ρ) b))`
  with `α = roughness²`, `r_k = sqrt((k + 0.5) / N)`, `φ_k = k · golden angle` and a per-pixel turn ρ from a stateless
  H09 hash of the pixel index (fixed seed, so the pattern does not change over time), averaged with equal weights
  (`GlassOptics.roughConeOffsets`). A second dispatch (`GlassRoughBlur.cs.slang`) then replaces each rough pixel's
  background by a dense Gaussian gather (σ = roughness · `roughnessBlur` px, every pixel within 1.5 σ, at most 17 × 17
  taps with a stride beyond) over the traced backgrounds of neighbouring glass pixels, and recomposes
  `dst = partial + (1 − F) · w · T_rgb · blurred`. It is not a sampled GGX lobe;
- `ScreenSpace` roughness blur: a 5 × 5 Gaussian of σ = roughness · `roughnessBlur` pixels, taps 0.75 σ apart (±1.5 σ), each tap
  bilinear with clamp-to-edge;
- `glass = F · reflection + (1 − F) · T_rgb · background(sample)` and `dst = (1 − w) · color + w · glass`.

`GlassOptics.ts` holds the float64 reference of each formula (exported). IoR 1 is exact: the ray is not bent or
displaced, F = 0, so smooth, untinted, index-matched glass shows the background bit for bit.

**Cost.** `RayTraced`: two compute dispatches (trace, then the rough-glass blur, which only rough pixels execute) and
three RGBA32Float intermediate images at the output size; a one-workgroup SH projection when the env map changes.
Every pixel decodes its V-buffer hit and reads the material header; only glass pixels do more. Per glass pixel with
L analytic lights, smooth glass traces 1–2 background rays (thin: 1; slab: segment and exit ray; body: one per
interface plus the exit ray, 2 for a sphere) and 1 reflection ray, and every hit adds L shadow rays, 1 env-specular
ray and 4 sky-visibility rays: about 3 + 2(L + 5) rays (15 with one light). Rough glass traces N = `roughRays` rays
per direction: about 1 + 2N(L + 6) (57 at N = 4 with one light), plus a gather of up to 289 texels. At 1080p with
glass on 40 % of the frame (0.83 M pixels) that is about 12 M software-BVH rays per frame for smooth glass under one
light and 47 M for rough glass (no hardware ray tracing on WebGPU). Not yet measured. `ScreenSpace` takes one bilinear lookup (4 loads), or 25 for rough glass (100 loads); 0.235
ms at 1080p with glass on about 40 % of the frame (batch-6 run b6-metrics1, vp11).

**Limits.**
- `RayTraced` shows one bounce: the traced hit is shaded with direct light only (no interreflection; the sky light
  is the SH term times a 4-ray visibility, a coarse stand-in for the path tracer's sky through windows), and textures
  are read at level 0. Only triangle meshes are traced: SDF grids, curves and displaced triangles are invisible behind
  glass and in reflections. By default glass stops shadow rays, as in `DeferredLighting` and `PathTracer` (whose light
  samples cannot pass delta transmitters): the floor of a pool or a room behind windows gets no direct sun. No
  caustics, no tinted shadows.
- Past the first glass body, further glass is skipped, not refracted again: a second pane or a glass object behind a
  window adds neither its tint nor its shift. Inside a body, any transmissive triangle counts as its back face (a
  glass object inside another refracts out at the inner one's surface). Fresnel is applied at the entry only.
- Thin and Slab glass use the parallel-slab model with the one `thickness`; only Material-model bodies refract through
  their real back faces. The rough-glass cone and blur are a fixed-cost approximation of the GGX transmission lobe,
  blurred in pixels, not scaled by distance.
- `ScreenSpace`: only the front-most glass layer. The background must exclude every glass instance; glass left in it
  shows as its own opaque shading.
- `ScreenSpace` without a `background` input samples `color`, where the area behind the glass is the glass itself: the
  refracted image then shows the glass's own shading. Connect a glass-free background for a correct result.
- `ScreenSpace`: content outside the frame is missing (Clamp or EnvMap), and the sample is not depth-tested, so an
  object between the glass and the background point can leak into the refraction.
- At full transmission `dst` replaces the lit glass pixel, including the analytic highlights `DeferredLighting` put on
  it; the traced reflection brings back reflected scene objects and lit surfaces, not the specular highlights of the
  analytic lights themselves (lights are not geometry).
- No dispersion, caustics or coloured shadows.

**What the path tracers already do (inventory).** `PathTracer` samples the full `StandardBSDF`: delta and rough
dielectric transmission with the header IoR, diffuse transmission, nested dielectrics with priorities (interior list),
Beer–Lambert absorption from `volumeAbsorption` inside the medium, and thin surfaces (no interior). `MinimalPathTracer`
samples the same BSDF lobes and offsets transmitted rays through the surface, but keeps no interior list and applies no
volume absorption. In the raster path, `GBufferRaster`'s `mtlData` carries the material ID, header bits and lobe mask
(no IoR or transmission amount), and `DeferredLighting` shades glass as described at the top: its analytic-light
`Material` model includes the transmission lobes for lights behind the surface, the env term uses the specular
albedo, which is 0 for fully transmissive materials, and nothing behind the surface is shown.

**Determinism.** The pass keeps no state and reads no clock: the output is a pure function of the inputs, the scene and
the properties, with a fixed tap and ray order, a rough-glass turn that is a stateless H09 hash of the pixel index
with a fixed seed (no time, no frame counter) and no atomics. The blur's intermediate images are fully rewritten each
frame before they are read. The cached SH9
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
