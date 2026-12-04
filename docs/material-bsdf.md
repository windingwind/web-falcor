# web-falcor — Unified material BSDF and its energy tables

Part of the [web-falcor design docs](README.md). Ledger A211 (audit item P0-4, design D129 with the conductor's
amendment of 2026-12-04).

## Goal

The path tracers (`PathTracer`, `MinimalPathTracer`) and the raster lighting passes (`DeferredLighting`,
`ForwardAlphaBlend`, `SkyVisibility`, `GlassRefraction`, `StyleShade`) evaluate one material BSDF: the standard material
in `StandardMaterialInstance.slang`, with Cycles Principled v2 energy behaviour. That means multiscatter GGX, the
dielectric specular layered over the diffuse, Zeltner 2022 LTC sheen above the clearcoat, and clearcoat
directional-albedo attenuation. Multiscatter is always on; there is no single-scatter mode.

## BSDF energy tables: material-system data

The tables are constant material data, like Cycles' `KernelData` lookup tables or Filament's engine-owned DFG LUT. They
are not a graph node or edge. Every `Scene` appends them, 16-byte aligned, after all other regions of the material
system's `materialBuffer0` and binds their byte offset as `MaterialSystem.bsdfLutByteOffset`. They are always present.
There is no property, switch or fallback, and no pass owns a private copy. They take no extra binding, so the WebGPU
per-stage storage-buffer budget is unchanged.

Shaders read them through `MaterialSystem`, which implements `IBsdfLut`
(`WebFalcor/Rendering/Materials/BsdfEnergyLut.slangh`), for example
`evalPrincipledEnergy(ms, metallic, baseColor, dielectricF0, roughness, NoV)` with a `MaterialSystem` value, or
`gScene.materials.bsdfEnergy(...)` / `bsdfCoatAlbedo` / `bsdfSheen` from code that holds the parameter block (a
`ParameterBlock<MaterialSystem>` is not a valid generic argument for `IBsdfLut`).

Layout (float offsets; `Scene/Material/BsdfLutTables.ts` and `BsdfEnergyLut.slangh` must agree, a CPU test checks it):

| Table | Offset | Size | Axes |
|---|---|---|---|
| `ggx_E` | 0 | 32 x 32 | roughness, cos theta |
| `ggx_Eavg` | 1024 | 32 | roughness |
| `gen_schlick_ior_s` | 1056 | 16 x 16 x 16 | roughness, cos theta, F0^(1/4) |
| `gen_schlick_s` | 5152 | 16 x 16 x 16 | roughness, cos theta, 1 / (0.2 exponent + 1) |
| `sheen_ltc` | 9248 | 3 x 32 x 32 | (transformA, transformB, albedo) x cos theta x roughness |

The data are Blender v4.4.3's Cycles tables (Apache-2.0, see THIRD-PARTY-NOTICES.md).

## Node contract (R1-R7)

- **Nodes:** no new node and no node removed. The BSDF is evaluated inside the existing shading nodes (`PathTracer`,
  `MinimalPathTracer`, `DeferredLighting`, `ForwardAlphaBlend`, `SkyVisibility`, `GlassRefraction`, `StyleShade`, and every
  other pass that shades the scene's materials) through `IMaterialInstance`, as before.
- **Properties:** none added. No property selects a BSDF variant, and multiscatter has no switch.
- **Edges:** none added or removed. The tables reach shaders as scene material data (R4), like the material textures,
  not through a side channel between passes.
- **No hidden passes:** nothing is computed off-graph. The tables are constant data uploaded with the scene's material
  buffer, and no pass instantiates another.
- **No implicit mode switches:** shading never depends on graph shape. A graph with or without any neighbour shades
  the same material identically; there is no fallback path that a missing input could trigger.
- **Compiler checks (R7):** unchanged. Bindings are reflected from `MaterialSystem`.

## Migration status

| Phase | Content | Status |
|---|---|---|
| 1 | Tables and lookups moved into the material system; the raster passes' five private copies removed | done |
| 2 | Unified BSDF in `StandardMaterialInstance` (path tracers and every other material evaluator) | pending |
| 3 | The five raster passes call the material BSDF instead of their own Lambert + GGX | pending |
| 4 | `brdf: "LambertGGX"` and the `BRDF_MODEL` permutation are removed | pending |
