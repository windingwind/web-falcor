# glTF material extensions

The glTF importer maps these Khronos material extensions onto the standard material. Each section
says what the two reference viewers do, three.js `GLTFLoader` (r185, `three@0.185.1`, the repo's dev
dependency) and the Khronos glTF Sample Renderer (`source/Renderer/shaders/pbr.frag`), and how the
importer matches that. CPU tests check the mapping on the material definitions of the Khronos sample
models (`packages/falcor/tests/fixtures/khronos/`).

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
