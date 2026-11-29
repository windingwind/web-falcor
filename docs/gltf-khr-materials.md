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
  to the linear base colour, which is also what Blender's importer produces) over a black BSDF: base colour
  0 with metallic 1 has no diffuse and no specular lobe, so the sun and the sky add nothing. The material
  is not flagged emissive and stays out of the light collection, so it does not light other surfaces, as in
  both viewers. Alpha mode, cutoff and texture alpha are kept; other properties are ignored.
- Limits: only front faces emit (standard material emission), so the back of a double-sided unlit surface
  renders black. A runtime base-colour edit does not recolour an unlit material.
