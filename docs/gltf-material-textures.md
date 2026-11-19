# Core glTF material textures

The glTF importer now binds normal, metallic/roughness and emissive maps as well
as base color. Core PNG/JPEG images are supported. PNG source RGBA is decoded
without premultiplication, preserving RGB behind zero alpha for data maps,
emission and OPAQUE surfaces. Color factors are baked in linear space because
the engine's texture slots replace their constant fallback values.

- Base color and emissive maps use sRGB; metallic/roughness and normals are linear.
- Metallic/roughness uses G for roughness and B for metallic, multiplied by factors.
- Normal XY scale is baked and the tangent vector renormalized; missing mesh
  tangents reuse SceneBuilder's MikkTSpace preparation, including skin/morph remaps.
- Emissive RGB factors are baked; KHR_materials_emissive_strength stays a scalar.
- OPAQUE ignores source alpha; MASK uses alphaCutoff (default 0.5). BLEND retains
  the existing renderer fallback and does not gain order-dependent transparency.
- All slots require TEXCOORD_0 and a common KHR_texture_transform; mappings the
  single-UV renderer cannot represent throw explicitly.

Imports use the existing APIs without new required arguments. Texture variants
are shared within one import when role, factors, color space and alpha semantics
match. New memory depends on image dimensions and the number of distinct variants;
there is no temporal state or per-frame import work.

Original MIT adapter follows the [Khronos glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html).
PNG decoding uses pinned MIT fast-png 8.0.0; its dependency and transitive licence
texts ship in `licenses/`. No Shadertoy or external effect source was copied.
