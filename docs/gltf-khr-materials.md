# glTF material extensions

The glTF importer maps these Khronos material extensions onto the standard material. Each section
says what the two reference viewers do, three.js `GLTFLoader` (r185, `three@0.185.1`, the repo's dev
dependency) and the Khronos glTF Sample Renderer (`source/Renderer/shaders/pbr.frag`), and how the
importer matches that. CPU tests check the mapping on the material definitions of the Khronos sample
models (`packages/falcor/tests/fixtures/khronos/`).

## Packed ambient occlusion, roughness and metallic

glTF uses the red channel for ambient occlusion, green for roughness and blue for metallic.
An asset can reference the same image in both texture slots. WebFalcor applies authored occlusion
to indirect light on the unwired raster lighting path. Direct lighting keeps its light visibility
query. A connected SkyVisibility input supplies traced visibility, so the raster pass omits the
additional baked occlusion there.
[Khronos glTF 2.0 material textures](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#materials).

The Blender 4.4.3 glTF importer retains the baked occlusion in a material settings group for
export. The group's output does not participate in the rendered material. This explains the
A367/A233 COMPAT difference at A199: a diagnostic bypass of the baked term changed the error
from 0.5833 to 0.4377 stops against the frozen Cycles reference. The raster implementation
continues to honor the glTF material contract.
[Blender 4.4.3 glTF importer](https://github.com/blender/blender/blob/v4.4.3/scripts/addons_core/io_scene_gltf2/blender/imp/pbrMetallicRoughness.py#L802-L809).

## Spotlight visibility and KHR_materials_specular in ShadowMap mode (A378/A245)

In `DeferredLighting` with `shadowMode: "ShadowMap"`, analytic lights not covered by the cascaded
shadow map (point, spot, and area lights) trace ray visibility (`RT_LIGHT_VISIBILITY`, render-fix
P9), and `GltfImporter` always maps `KHR_materials_specular` (render-fix step 6). Both landed in
`516010c6`, which moved the frozen A245 spotlight COMPAT score from `0.0399` stops (`d4f7ef1a`,
`516010c6~1`) to `0.3026` stops (`6c14f890`) and `0.3375` stops on `c0409013` (post-A211 phase 3;
NEMO `9032949`, `9033132`). Single-mechanism ablations on `c0409013` moved the frozen score to
`0.0658` stops without `RT_LIGHT_VISIBILITY` and `0.1961` stops without `KHR_materials_specular`,
while `A1c` back-face normal flipping had zero effect (`0.3375` stops) and reverting
`PrincipledEnergy` worsened it (`0.4008` stops).

Matched linear-radiance comparison against Blender 4.4.3 Cycles on `c0409013` (NEMO `9033206`, all
4 spotlights) shows that both mechanisms are physically required for Cycles parity:

- Direct spotlight radiance (all 262,144 pixels): `c0409013` mean `7.1499` vs Cycles direct
  `7.1495` (`+0.005%`, MAE `0.1379`), compared to MAE `1.0251` (`7.4x` worse; `115x` worse in the
  14,665 shadowed pixels: `16.1156` vs `0.1396`) without `RT_LIGHT_VISIBILITY` and MAE `1.6386`
  (`11.9x` worse; `18.1x` worse in the 117,305 open pixels: `19.3511` vs `15.8647`) without
  `KHR_materials_specular`.
- Full-scene beauty (world plus all 4 spotlights, 262,144 pixels): `c0409013` MAE `1.8667` vs
  Cycles, compared to `2.7223` (`+46%` worse) without `RT_LIGHT_VISIBILITY` and `3.2793` (`+76%`
  worse) without `KHR_materials_specular`.

The pre-`516010c6` `0.0399`-stop score on the frozen SH-only graph resulted from unshadowed
spotlight leakage (`15.6x` brighter tone-mapped `T.dst` in shadowed pixels) and omitted
`KHR_materials_specular` (`+23%` brighter `T.dst` in open pixels) offsetting the frozen graph's
lack of indirect light in the tone-mapped comparator. The engine retains both `RT_LIGHT_VISIBILITY`
and `KHR_materials_specular` (`DeferredLighting.shadowMapSpotlightHonorsOcclusionAndKhrSpecular`).

## KHR_materials_unlit

- three.js: `MeshBasicMaterial` with `color` and `opacity` from `baseColorFactor` and `map` from
  `baseColorTexture`; normal, occlusion and emissive inputs are skipped for unlit materials.
- Sample Renderer: the `MATERIAL_UNLIT` branch writes the base colour (factor times texture) as the final
  colour after the MASK cutoff, with no lighting.
- Importer: there is no unlit material in the engine, so the base colour becomes emission (radiance equal
  to the linear base colour, which is also what Blender's importer produces) over a standard material with
  no active lobes (`activeLobes = 0`), so the sun and the sky add nothing. Zero reflectance alone would not
  do: Schlick's Fresnel keeps a grazing reflection at F0 = 0. Base colour 0 with metallic 1 also zeroes the
  albedos raster passes read from the material properties. The material is not flagged emissive and stays
  out of the light collection, so it does not light other surfaces, as in both viewers. Alpha mode, cutoff
  and texture alpha are kept; other properties are ignored.
- Engine: StandardMaterial emits only from front faces; a double-sided material without active lobes (only
  this mapping produces one) now also emits from back faces, as both viewers show unlit back faces.
  DeferredLighting adds material emission whatever the emissive flag. Its material BRDF honours the lobes, but the
  LambertGGX model the v2r graph uses has its own Schlick term and envBRDFApprox a bias, so DeferredLighting drops
  the diffuse and specular terms of a lobe-less material (emission and the shadow visibility output stay).
- Limits: a runtime base-colour edit does not recolour an unlit material. Registry preview exposures and
  lighting-edit items tuned on scenes with unlit materials were tuned on shaded scans and need recomputing
  and revalidating on the new stack.
- GPU test: `tests/gpu/suites/gltf-khr-materials.gpu.test.ts` renders UnlitTest under three sun/sky levels in
  a grazing mirror setup through DeferredLighting (material BRDF), MinimalPathTracer and the production graph
  (`recipes.base_program`: CSM, DeferredLighting LambertGGX + ShadowMap + envSpecularOcclusion Auto, ACES
  ToneMapper at EV 0 and +2), plus a textured double-sided unlit panel from both sides. The pixel must equal the
  linear base colour, and the tone-mapped pixel must not change with the lighting.
- Record (2026-11-30, visuspool11, RTX A6000, driver 615.71.10, Node 22.13.1, headless Chromium/Vulkan,
  `v2r/run_gpu_tests_headless.mjs`): all pass, ~8 s of tests per run. With DeferredLighting from `aaa13c12` the
  production check fails (pixel 1.083 for base colour 1.0 at sun 3). Receipts:
  `~/Research/reports/v2r/2026-11-30-d87-importer/`.

## KHR_materials_transmission and KHR_materials_volume

> **Stack/6 glass fallback (conductor ruling):** `kImportGltfTransmission` is `false` in stack/6. While false, materials
> carrying KHR_materials_transmission are imported without it, without KHR_materials_volume and without
> KHR_materials_ior (glass packs and renders exactly as on aaa13c12; GPU check: the TransmissionTest glass pixel matches
> the pre-A2a render bit for bit). KHR_materials_ior still applies to every other material. Stack/6.1 sets it to
> `true` together with the A2b composite (DeferredLighting transmission Auto), under a new tolerance bar. The importer
> option `importTransmission` overrides it (tests).
> "Glass as today" strictly means no transmission/volume/ior: a glass material that also carries KHR_materials_specular,
> KHR_materials_clearcoat or a per-slot texture transform still gets those stack/6 fixes. The stack/6 retest lists such
> materials so their change is not mistaken for a gate leak. scenes-hq-c's static scan (simtech 521074,
> `~/Research/reports/v2r/2026-11-29-render-health/STACK6-glass-plus-spec-clearcoat-transform-20261130.json`):
> TEST 33 materials in 8 scenes (specular 30, clearcoat 6), DEV 3 materials in 2 scenes (HSSD-01, HSSD-02); none uses a
> per-slot transform or TEXCOORD_1, so only the specular/clearcoat changes apply to gated glass.

- three.js: `MeshPhysicalMaterial` with `transmission` (and `transmissionMap`), `thickness` (default 0),
  `attenuationColor` and `attenuationDistance` (default infinity); the transmission pass refracts a
  screen-space copy of the opaque scene.
- Sample Renderer: transmission replaces the dielectric's diffuse term by `transmissionFactor`, tinted by the
  base colour; the refracted ray runs through `thickness` times the model scale (thin when 0) and is attenuated
  by Beer-Lambert with `sigma = -log(max(attenuationColor, 1e-4)) / attenuationDistance`.
- Importer: `specularTransmission = transmissionFactor * (1 - metallicFactor)` (glTF leaves the metal lobe
  alone; the standard material's weight replaces both, so this is exact for metallic 0 or 1), transmission
  colour and texture = the base colour factor and texture, IoR stays the header default 1.5 until
  KHR_materials_ior. Without a volume (`thicknessFactor` 0) the material is thin-walled (`thinSurface`); with one
  it bounds a medium with `volumeAbsorption = -ln(max(attenuationColor, 1e-4)) / attenuationDistance` per
  world unit. The path tracer applies that absorption through its nested-dielectric interior list; the raster
  GlassRefraction pass reads the same fields.
- Impact: transmission scenes change; without the raster GlassRefraction pass (A2b), LambertGGX frames show glass
  as reflection only, so A2a ships to a stack only together with A2b. Measured on the production graph
  (TransmissionTest YellowTrans, sun 3, sky 0.4/0.5/0.7, vp11 615.71.10): before A2a the glass pixel is
  1.118, 1.242, 0.181 (opaque yellow); after A2a, without A2b, 0.019, 0.023, 0.033 (near black).
- Per-texel weight (A2c): `transmissionTexture` R times `transmissionFactor * (1 - metallicFactor)` is baked into
  a linear texture in the new `texSpecularTransmission` slot (BasicMaterialData's former tail padding, so no field
  moves and other materials stay byte-identical). `MaterialSystem.getSpecularTransmission` returns that texel, or
  the constant without a texture; StandardMaterial uses it, and so must GlassRefraction. Weight 0 is opaque (the
  frame of a masked window), not black glass. A transmissionTexture on another UV set, or with a transform that
  differs from the material's other slots (the one baked into the vertices), is dropped with a warning and the
  factor applies everywhere, rather than failing the import; per-slot UV sets are A3b. When it is the
  material's only textured slot its transform is the one baked, as before. Each drop is counted in
  `Scene.importNotes.droppedTransmissionTextures` (also in the driver's `sceneInfo().importNotes`). Used by 4 TEST scenes and 1 DEV scene (G05) at registration.
- GPU test (vp11, A6000, 615.71.10): a panel whose transmissionTexture is half 0 and half 255 must shade like the
  opaque material on one half and like the untextured transmitter on the other, in the production graph.
- Limits: `thicknessTexture` is ignored, since it only steers rasterizers' refraction offset; a metallic texture
  does not modulate the transmission weight. Raster frames without GlassRefraction show glass as reflection only.

## KHR_materials_ior

- three.js: `MeshPhysicalMaterial.ior` (default 1.5; an ior of 0 becomes 1000, three.js #26167), used for the
  dielectric F0 and for transmission refraction.
- Sample Renderer: `f0 = ((ior - 1) / (ior + 1))^2` (times the KHR_materials_specular colour), and the ior bends
  the transmission ray.
- Importer: the header IoR, from which the standard material derives the same F0 and its refraction; absent
  extension = header default 1.5 (byte-identical to before); 0 becomes 1000 as in three.js.
- Impact: materials that carry KHR_materials_ior change F0 even when they are opaque (correct per the
  specification); scenes with them are an expected change in the stack/6 retest. The header stores the IoR as
  fp16; 1000 round-trips exactly.

## Double-sided back faces in DeferredLighting (A1c)

glTF reverses the normal on back faces of double-sided materials, and the standard material does the same
(`flipShadingNormal`). DeferredLighting's LambertGGX lights and its env/SH terms used the interpolated normal
`sd.frame.N`, which points away from the viewer there: every light returned 0 (`NoV <= 0`) and ambient came from the
wrong hemisphere, so double-sided cards seen from behind went dark (the f7ce Temple grass cards). It now uses the
reversed normal on back faces of double-sided materials only; front faces and single-sided materials are unchanged.

- Fixture: a double-sided opaque panel and a textured MASK panel under sun + sky in the production graph, front and
  back views mirrored, must shade alike. vp11 (A6000, 615.71.10): with `aaa13c12` DeferredLighting the back pixel is
  0.356 against a front of 1.079 (lead confirmed); with the fix they match. Receipts as above.
- Impact: every double-sided surface seen from behind renders brighter; an expected change in the stack/6 retest.
- Not changed (found on the way): this path shades with the interpolated normal, so LambertGGX ignores normal maps.

## Per-slot UV sets and KHR_texture_transform (A3)

- three.js: each texture keeps its own `channel` (UV set) and transform matrix, applied in the shader to the
  shared UV attributes. Sample Renderer: per-texture `texCoord` and `u_*UVTransform` matrices.
- Importer: when every textured slot of a material reads TEXCOORD_0 with one common transform, that transform is
  baked into the vertices exactly as before (no record; such materials and scenes stay byte-identical, checked
  against `aaa13c12` blobs in the CPU tests). Otherwise the vertices keep raw TEXCOORD_0, TEXCOORD_1 is read if a
  slot uses it, and the material gets an extension record with each slot's UV set and 2x3 affine (scale, rotation,
  offset, the baked convention). Textures on TEXCOORD_2+ are dropped and counted in
  `Scene.importNotes.droppedTextureSlots`.
- Record (`MaterialExtension.ts`): appended last in `materialBuffer0`, 16-byte aligned; header u16 version, u16
  section flags, u32 length; texture-slot section of 5 x 32 B (base colour incl. alpha and transmission colour,
  metal-rough, normal, emissive, transmission weight). `BasicMaterialData.extensionIndex` (payload offset 100) holds
  offset / 16 + 1, 0 = none; 8 payload bytes stay spare (asserted). Later sections (sheen, specular/clearcoat,
  anisotropy) append to the same record.
- TEXCOORD_1: a separate `texCrd1` buffer parallel to the vertex buffer, only when some material reads it
  (`SCENE_HAS_UV1`); the main vertex buffer is unchanged. `VertexData.texC1`/`getTexC1()` and `ShadingData.uv1`
  (new overrides) carry it; vertex joining and the MikkTSpace merge keep vertices that differ in it apart.
- Sampling: `MaterialSystem.sampleTextureSlot` (identical to `sampleTexture` without a record) is used by
  StandardMaterial (all slots), the alpha test (G-buffer, V-buffer, shadow map, inverted hull, point cloud, ray
  queries all go through `MaterialSystem.alphaTest`), `getSpecularTransmission` and StyleAovs. The texture footprint
  scales with the slot's transform for ray-cone, ray-differential and gradient samplers (implicit derivatives follow
  the transformed UV by themselves). Normal-map texture transform: no tangent-frame correction; the normal map
  is sampled at the slot UV in the mesh tangent frame, as three.js, the Sample Renderer and Blender's importer do.
- Emissive lights: the light collection stores triangle UVs already mapped through the emissive slot, so
  `evalEmissive` samples them unchanged.
- Limits: StyleAovs and GlassRefraction see only TEXCOORD_0 (G-buffer); a UV1 slot there uses TEXCOORD_0.
  GlassRefraction (A2b, photo-light-build) should call `sampleTextureSlot` / the uv1 overload of
  `getSpecularTransmission`. Ray-cone LOD for a TEXCOORD_1 slot uses the TEXCOORD_0 triangle density.
- GPU tests (vp11, A6000, 615.71.10, `tests/gpu/suites/gltf-texture-slots.gpu.test.ts`, through the importer):
  a 7x tiled base colour through the record matches the baked material in G-buffer albedo and lit colour at
  magnified and ~9x/~24x minified distances; an emissive on TEXCOORD_1 matches a mirrored TEXCOORD_0 reference; MASK cutouts on a scaled
  slot match the baked coverage in the G-buffer and shadow-mapped shading. With the record path disabled all
  fail (receipt records-013438).

## KHR_materials_specular (A5)

- three.js: `MeshPhysicalMaterial.specularIntensity` (+ map, A channel) and `specularColor` (+ map, sRGB).
  Sample Renderer: dielectric `f0 = min(f0_ior * specularColor, 1)` with `specularWeight = specularFactor`.
- Importer/engine: a specular section in the material's extension record (factor, colour and the two textures, baked
  with their factors; both textures follow the per-slot UV rules). StandardMaterial's dielectric F0 becomes
  `saturate(F0(ior) * specularFactor * specularColor)` (metal-rough model; see F0/F90 below); the raster LambertGGX/env terms read the
  same specular reflectance. A material whose extension only has defaults gets no record (unchanged). The record's
  texture-slot section is present in every record (7 slots), the specular section follows at byte 240.
- F0/F90 (stack/6 fix, Blender COMPAT cert): Blender 4.4.3 imports the extension as Principled `Specular IOR Level =
  specularFactor / 2` and `Specular Tint = specularColorFactor`, and Cycles renders that as F0 = saturate(F0(ior) x w x
  colour) with F90 = 1, and no dielectric specular lobe at all for w = 0 (the effective ior becomes 1). The engine now
  does the same: StandardMaterial's dielectric F0 is `saturate(F0(ior) * w * specularColor)`, the
  StandardMaterialInstance specular scale is 1 for w > 0 and metallic for w = 0, and MaterialSystem.getSpecularF90
  returns 1 for w > 0 and metallic for w = 0. (The Khronos Sample Renderer instead scales F90 by w; on the DEV repro,
  NEMO 8969632, that left specularFactor 0.05-0.5 panels 1.9-5.4 stops darker than Cycles.)
- Limits: glTF also scales the dielectric's Fresnel weight on the diffuse lobe by specularFactor; the standard
  BSDF's diffuse/specular split is not Fresnel-weighted, so only the specular lobes change. The differentiable
  material path keeps F0 x w without the F90 scale. specularColorFactor above 1 is kept, also with a
  specularColorTexture: the texture is baked without the factor and the shader multiplies them (an 8-bit bake clamped
  the product at 1; DEV repro NEMO 8969731: white texture x 20 rendered like no extension, -4.3 stops vs Cycles).
- GPU test (vp11, A6000, 615.71.10): black base colour under a white sky shows F0 directly: 0.04 without the
  extension, (0.02, 0.01, 0.005) for factor 0.5 and colour (1, 0.5, 0.25), 0.04 x 128/255 for a specularTexture with
  alpha 128.

## KHR_materials_clearcoat (A5)

- three.js: `MeshPhysicalMaterial.clearcoat`, `clearcoatRoughness` (+ maps, R and G) and `clearcoatNormalMap`; the
  Sample Renderer layers `color * (1 - clearcoat * F_c) + clearcoat * f_clearcoat` with a GGX coat of F0 0.04.
- Importer/engine: a clearcoat section in the extension record (factor, roughness, the factor/roughness textures
  baked with their factors, the normal texture; all on per-slot UVs). The StandardMaterialInstance override layers a
  GGX coat (F0 0.04, its own roughness; its normal from clearcoatNormalTexture, else the geometric shading frame,
  flipped for double-sided back faces) over the base, attenuated by 1 - c Fc(n_coat . v), as the Sample Renderer
  does; the path tracer picks the coat with probability c Fc and uses the combined pdf. DeferredLighting's LambertGGX
  adds the coat per light and from the env and attenuates the rest by 1 - c Fc. A zero coat keeps no record.
- The coat's env reflection follows the same occlusion rule as the base env specular (shared
  `isEnvReflectionOccluded`: one mirror ray for reflections up to `envSpecularOcclusionMaxRoughness`).
- Limits: LambertGGX uses the shading normal for the coat (it ignores normal maps in general); the differentiable
  material path has no coat.
- GPU tests (vp11, A6000, 615.71.10): a red diffuse panel gains an uncoloured reflection and loses red under a coat in
  both raster BRDF models; factor 0 is identical to no extension. Khronos TextureTransformMultiTest's clearcoat rows
  render their markers on UV0, UV1 and the sample column alike.

## Visible transmission in DeferredLighting (A2b)

The importer maps transmission to `specularTransmission`, and StandardMaterial then scales diffuse by (1 − T). The
raster lighting therefore needs to show what lies behind the glass, or glass renders nearly black (reflection only).
DeferredLighting does this itself:
- **`transmission` property.** `Off` is the default until stack/6.1 (the stack/6 fallback: the importer gates transmission off and glass renders as on stack/5); stack/6.1 makes `Auto` the default together with the importer gate.
- **When it applies.** With `Auto`, when the scene has a StandardMaterial with `specularTransmission > 0`
  (`Scene.hasSpecularTransmission()`, checked per frame), the lit frame goes to an internal texture. GlassRefraction's
  ray-traced refraction (`GlassRefraction.composite()`, the pass's own kernel) composites it into the output.
- **Per-texel weight.** Glass pixels, their blend weight and which traced hits count as glass use the per-texel weight
  `MaterialSystem::getSpecularTransmission` (transmissionTexture, A2c).
- **Where the default lives.** In the DeferredLighting property default. `getProperties()` omits `transmission` while
  it is `Auto`, so render graphs and their serialised IR are unchanged. The mode follows from the engine commit plus the
  scene. Render receipts record it via the engine pin; a harness receipt field is up to the harness.
- **Byte-identity.** Scenes without transmissive materials, and `transmission: Off`, run the unchanged lighting kernel
  straight into the output.

Settings are those of the batch-7 GlassRefraction recipe card: RayTraced background and reflection, 4 rough rays,
Material thickness model.

**Lighting of surfaces seen through glass.** Hits of the refracted and reflected rays get the analytic lights with
shadow rays (stopped by glass) and the SH sky light scaled by GlassRefraction's four-ray sky visibility (its default).
Directly seen surfaces in DeferredLighting still get the unshadowed sky (G3). This difference is deliberate: through a
window one mostly sees an interior the sky does not reach. With the unshadowed sky there, X03's windows were 14x too
bright against Blender COMPAT; with sky visibility they read 3.2 vs Blender's 3.1 (NEMO 8963861). Consequence of
this deliberate asymmetry: an interior seen THROUGH a window gets sky visibility, but the same interior seen
directly (through an open doorway, or with the camera inside) gets the unshadowed sky. The view through glass can
therefore be darker than the view through the doorway until G3 adds sky visibility to directly seen surfaces. A future
sky-visibility option for DeferredLighting (G3, stack/7) should use the same estimate so both paths agree.

Glass casts opaque shadows (shadow rays stop at glass), as before.

## Normal maps and texture LOD in the production graph (D90, switch `productionNormalsLod`)

D90 is an unfinished feature. It sits behind the DeferredLighting property `productionNormalsLod`, default off, and
the switch is deleted once D90 is adopted. Off, the shader, its program key and every render are unchanged
(`GltfTextureSlots.productionNormalsLodIsOffByDefault`). On:
- DeferredLighting's LambertGGX path shades with the material instance's final frame (`props.guideNormal`: normal map
  on the mesh tangents, then the double-sided back-face flip). That flip is the A1c rule, so the switch on also turns
  A1c's back-face behaviour on, whatever `backFaceShadingNormal` says. The clearcoat uses its own
  `clearcoatNormalTexture` or the flipped geometric normal (glTF: the coat ignores the base normal map).
- Textures are sampled at a ray-cone LOD (pixel spread from neighbouring pinhole rays, hit distance, the triangle's
  texel density on TEXCOORD_0, incidence angle), scaled by the per-slot transform footprint, instead of LOD 0.
  three.js and the Sample Renderer get hardware mip selection from screen derivatives. The cone is isotropic, so it
  blurs more at grazing angles than anisotropic filtering, comparable to three.js's default anisotropy of 1.
- G-buffer albedo AOVs (implicit derivatives) and the lit image (ray cones) select mips that differ by rounding only.
- Still at an explicit LOD: StyleShade (LOD 0, follow-up), StyleAovs (flatLod), GlassRefraction, the alpha tests in
  ShadowMap and SkinnedInvertedHull, LidarScan and PointCloudPoints.
- DEV check (NEMO 8964390, on the stack/6.1 line with sheen/anisotropy and A1c on): better than stack/6.1 and
  normal-maps-only on every view and metric; the pre-written "speckle halves" bar failed on 4 of 6 views and was
  accepted as a recorded exception (conductor, 2026-11-30). Ported onto main without the anisotropy tangent part.

## Factor-only alpha MASK (A7)

- glTF: alpha = baseColorFactor.a x baseColorTexture.a; MASK discards below alphaCutoff. three.js and the Sample
  Renderer apply the factor with or without a texture.
- Before: with a texture the factor was baked into its alpha (correct); without one the alpha test sampled the uniform
  fallback 1 and ignored the factor, so a MASK material with factor alpha below the cutoff stayed fully visible.
- Importer: a MASK material without a base colour texture sets `applyBaseColorFactor`, so `MaterialSystem.alphaTest`
  multiplies in baseColor.a; with no texture the shaded colour is the same factor either way. OPAQUE and BLEND are
  unchanged; no shader change. BLEND (factor-only or textured) still renders opaque: the engine has no blend path.
- Retest (conductor ruling): merged only after scenes-hq-c's converter fix C3 (alpha 0 on materials without cutout
  intent becomes 1) has re-converted a81f and 1c44; renders the 5 TEST scenes (a81f, 1c44, 28f6, f770, c543) and the
  DEV Infinigen I02-I09 and expects change only where alpha is intended.
- GPU test (vp11, A6000, 615.71.10): factor alpha 0.7 against cutoff 0.5 keeps the panel, 0.3 removes it entirely.

## KHR_materials_sheen (A4; render-fix step 9)

- Importer: a sheen section in the extension record (colour, roughness, their textures on per-slot UVs); black sheen keeps
  no record. sheenColorTexture is read as sRGB RGB (times the factor), sheenRoughnessTexture from its linear ALPHA.
  Mapped by default (Blender, three.js, Filament and Babylon all import it).
- **Production model (DeferredLighting LambertGGX), as the Blender 4.4 COMPAT oracle:** Cycles' Principled sheen, the
  Zeltner et al. 2022 LTC lobe (Blender's importer: Sheen Weight 1, Tint = sheenColor, Roughness = sheenRoughness).
  Direct light: tint x albedo x the normalised LTC lobe; env light: tint x albedo x the irradiance / pi (sky visibility
  and bounce included). The sheen sits on top of coat and base, which scale by 1 - max(tint x albedo) (Cycles' layer
  order and closure_layering_weight). Transform and albedo come from Cycles' sheen_ltc table (MaterialLut/BsdfLutTables.ts).
  Test: `GltfKhrMaterials.sheenWhiteFurnaceMatchesCycles`.
- **Material model (StandardMaterialInstance: path tracer, brdf Material):** three.js's Charlie layer (Charlie
  distribution, Neubelt visibility, base scaled by 1 - 0.157 max(sheenColor)). The LTC table is not bound in the material
  system; this model is not the production one.
- Not modelled at secondary hits (sky-ray bounce, glass hits): the sheen layer.

## KHR_materials_anisotropy (render-fix step 10)

- Importer: an anisotropy section in the extension record (strength, rotation, linear RGB `anisotropyTexture` on per-slot
  UVs; strength 0 keeps no record). Direction = texture RG mapped to `[-1, 1]` (else `(1, 0)`) rotated by
  `anisotropyRotation` in the UV/MikkTSpace tangent plane (MikkTSpace tangents are generated when any material has a
  normal map or anisotropy). Strength = `anisotropyStrength` × texture B.
- **Alphas (conductor ruling, matching Cycles Principled BSDF):** `ax = r² / sqrt(1 - 0.9 a)` along the anisotropy
  direction `T`, `ay = r² * sqrt(1 - 0.9 a)` across it (`B`), clamped at `0.0064` (`kMinGGXAlpha` in
  `StandardMaterialInstance`). `ax * ay = r⁴`, so the normal-incidence peak matches isotropic roughness. Views where
  Blender's radial-tangent quirk (when no anisotropy texture is present) differs are recorded as an oracle deviation in
  the COMPAT bar doc.
- **Production model (DeferredLighting LambertGGX):** anisotropic GGX D and height-correlated visibility with
  orthonormal `(anisotropyT, anisotropyB, shadingN)`, multiplied by P1's `energy.multiscatter`. Env specular uses the
  three.js / Khronos bent-normal reflection vector (`anisotropyB` as the smoother axis, `bendFactor = 1 - a * (1 - r)`,
  `lerp(anisoNormal, N, bendFactor⁴)`), feeding both the env lookup and P4's sharp mirror ray.
- **Material model (StandardMaterialInstance):** Falcor's `AnisotropicGGX` in the base tangent frame with the same
  Cycles alpha formula, sampled by albedo weight against the other base lobes with combined pdf.
- Not modelled at secondary hits (sky-ray bounce, glass hits): anisotropy.

## KHR_materials_diffuse_transmission (A351)

Spec: https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_diffuse_transmission/README.md
(`diffuseTransmissionFactor` x `diffuseTransmissionTexture`.A, `diffuseTransmissionColorFactor` x
`diffuseTransmissionColorTexture`.RGB (sRGB); the lobe is a Lambertian transmission on the back side, thin-walled unless
`KHR_materials_volume` gives a thickness).

- **Reference renderers.** The Khronos Sample Renderer evaluates a second diffuse lobe on the back side, tinted by the
  colour and weighted by the factor, and scales the diffuse reflection by `1 - factor`; with volume it adds an attenuated
  transmitted ray. three.js's GLTFLoader behaviour was not verified for this change (no local copy to test against); the
  importer follows the Khronos spec and the Sample Renderer.
- **Blender 4.4.3.** Its glTF importer does not import this extension, so the Cycles anchor is a hand-built
  Mix Shader (Principled, Translucent BSDF; Fac = factor, Translucent colour = diffuseTransmissionColor). The web
  material follows that mapping: Principled v2 keeps `(1 - factor)` of the diffuse reflection and
  `factor x colour` of the diffuse energy leaves through the back side.
- **Importer.** A diffuse-transmission section follows the volume section in the extension record
  (`kDiffuseTransmissionSectionOffset`, 96 B: factor, colour, two texture handles, two per-slot mappings; texture slots 15
  and 16, `kTextureSlotCount` stays 14). Factor 0 keeps no record. Header `thinSurface` is true unless a volume
  thickness is present. The factor/colour fold into `basic.diffuseTransmission` and `basic.transmission` (the colour);
  textures on TEXCOORD_2 or higher are dropped and counted like the other extensions.
- **Material model.** `StandardMaterial.slang` (`setupMaterialInstance` and `setupDiffMaterialInstance`) reads the record
  through `MaterialSystem.getDiffuseTransmissionExtension`, scales by `1 - metallic`, and uses the colour as the
  transmission tint when there is no specular transmission. `StandardMaterialInstance` and the p3 raster passes pick it
  up through the existing diffuseTransmission lobe; no new BSDF code.
- **Limits.** The transmission tint is one field: with both `KHR_materials_transmission` and diffuse transmission the
  base-colour tint of specular transmission wins. The raster passes show the lobe only as reduced diffuse reflection
  (they have no back-lit light gathering); the path tracer shows it fully.

## KHR_materials_iridescence & KHR_materials_dispersion (A408)

- **Specs:**
  - `KHR_materials_iridescence`: thin-film interference over the base dielectric/metallic layer (Belcour & Barla 2017 Airy
    summation, matching Cycles 4.2+ Principled BSDF Thin Film).
  - `KHR_materials_dispersion`: chromatic refraction spread across RGB wavelengths (`dispersion = 20 / V_d`,
    `halfSpread = (ior - 1) * 0.025 * dispersion`, `ior_rgb = (max(ior - halfSpread, 1.0), ior, ior + halfSpread)`).
- **Extension record layout (`MaterialExtension.ts`, `MaterialSystem.slang`):**
  - `[flag 0x200]` `kIridescenceSectionOffset` (96 B): `factor`, `ior`, `thicknessMinimum` (nm), `thicknessMaximum` (nm),
    `texFactor` handle (R channel), `texThickness` handle (G channel), 8 B reserved, plus two 32 B per-slot UV mappings
    (`TextureSlot.IridescenceFactor = 17`, `TextureSlot.IridescenceThickness = 18`). Factor 0 omits the section.
  - `[flag 0x400]` `kDispersionSectionOffset` (16 B): `f32 dispersion`, 12 B reserved. Dispersion 0 omits the section.
- **Compile gates (no runtime off-switch):** `SCENE_HAS_IRIDESCENCE` and `SCENE_HAS_DISPERSION` skip the extension code
  paths only when no material in the scene uses the extension.
- **Shading paths:**
  - **PathTracer (`StandardMaterialInstance`):** `evalIridescence` modulates the base dielectric/metallic specular Fresnel
    and diffuse layering weight; chromatic dispersion performs unbiased 3-channel stochastic RGB sampling (`ior_r, ior_g, ior_b`,
    3× channel weight) in the specular transmission lobe.
  - **Raster (`DeferredLighting`, `ForwardTranslucency`, `GlassRefraction`):** `DeferredLighting` and `ForwardTranslucency`
    apply `evalIridescence` to base specular Fresnel and diffuse layering; both the default `ForwardTranslucency`
    (`ForwardAlphaBlend.3d.slang`) and `GlassRefraction` (`GlassTransport.cs.slang`) refract RGB separately with `ior_rgb`
    when `dispersion > 0`.

### Editable Material Property Table (`SceneMaterial` / `SceneBuilder` / `MaterialEdit`)

| Property | Type / Units | Range | Default | Notes |
|---|---|---|---|---|
| `iridescenceFactor` | `number` | `[0, 1]` | `0` | Thin-film blend weight (`0` disables iridescence; multiplied by `iridescenceTexture.r` when textured). |
| `iridescenceIor` | `number` | `[1, ∞)` | `1.3` | Thin-film dielectric index of refraction. |
| `iridescenceThicknessMinimum` | `number` (nm) | `[0, ∞)` | `100` | Lower bound of film thickness when `iridescenceThicknessTexture` is bound. |
| `iridescenceThicknessMaximum` | `number` (nm) | `[0, ∞)` | `400` | Constant film thickness (when untextured) or upper bound (when textured). |
| `dispersion` | `number` (`20 / V_d`) | `[0, ∞)` | `0` | Chromatic dispersion strength (`0` disables dispersion; `halfSpread = (ior - 1) * 0.025 * dispersion`). |
