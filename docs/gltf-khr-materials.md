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
  DeferredLighting adds material emission whatever the emissive flag, and its env specular term reads the
  zero specular albedo.
- Limits: a runtime base-colour edit does not recolour an unlit material. Registry preview exposures and
  lighting-edit items tuned on scenes with unlit materials were tuned on shaded scans and need recomputing
  and revalidating on the new stack.
- GPU test: `tests/gpu/suites/gltf-khr-materials.gpu.test.ts` renders UnlitTest under three sun/sky levels
  through DeferredLighting and MinimalPathTracer, plus a textured double-sided unlit panel from both sides,
  and expects the pixel to equal the linear base colour.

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
- Limits: `transmissionTexture` has no engine slot (the factor applies everywhere, with a warning);
  `thicknessTexture` is ignored, since it only steers rasterizers' refraction offset; a metallic texture does not
  modulate the transmission weight. Raster frames without GlassRefraction show glass as reflection only.

## KHR_materials_ior

- three.js: `MeshPhysicalMaterial.ior` (default 1.5; an ior of 0 becomes 1000, three.js #26167), used for the
  dielectric F0 and for transmission refraction.
- Sample Renderer: `f0 = ((ior - 1) / (ior + 1))^2` (times the KHR_materials_specular colour), and the ior bends
  the transmission ray.
- Importer: the header IoR, from which the standard material derives the same F0 and its refraction; absent
  extension = header default 1.5 (byte-identical to before); 0 becomes 1000 as in three.js.
