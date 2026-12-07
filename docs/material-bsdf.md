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
`gScene.materials.bsdfEnergy(...)` / `bsdfSheen` from code that holds the parameter block (a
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

## Unified StandardMaterial BSDF (phase 2)

`StandardMaterialInstance` (shader override of upstream `StandardMaterialInstance` / `StandardBSDF`) is the Cycles
Principled v2 energy model, layer by layer:

| Layer | Lobe | Energy term (from the tables, at the view direction) |
|---|---|---|
| base specular | GGX (`SpecularMicrofacetBRDF` with F = 1, times `principledSpecularFresnel`: metal Schlick from base colour, dielectric with Cycles' real-Fresnel shape), anisotropic GGX with KHR anisotropy | scaled by 1 + Fms (1 - E) / E (Cycles `microfacet_ggx_preserve_energy`: energy_scale 1 / E times darkening; Fss = the lobe's average Fresnel: metal lerp(base, 1, 1/21), dielectric Kulla-Conty mix(F0, 1, s_real)); albedo estimate per lobe = darkening x table albedo (Cycles `bsdf_albedo`) |
| diffuse | Lambert reflection / transmission | weighted by 1 - max_c (darkening x E_dielectric) (Cycles `closure_layering_weight` of the dielectric closure, whose weight carries the darkening) |
| specular transmission | upstream `SpecularMicrofacetBSDF` (unchanged; ThinDielectric is A217's) | none |
| clearcoat | GGX, IoR 1.5, own normal | single scatter, dielectric Fresnel (Cycles' coat has no energy preservation); layers below x (1 - c F(n_c.v, 1.5)), the smooth-surface albedo estimate Cycles uses for a non-Schlick Fresnel |
| sheen | Zeltner 2022 LTC | layers below x (1 - sheen albedo) |

All table reads happen once in `StandardMaterial.setupMaterialInstance` (`evalEnergyTerms`, through `MaterialSystem`'s
`IBsdfLut`); the instance carries a `StandardEnergyTerms` value and reads no table. `sample()` picks among sheen, coat,
specular, diffuse, diffuse transmission and specular transmission by their layered albedos, and its weight equals
`eval / evalPdf` for every non-delta lobe. Multiscatter is always on: there is no single-scatter switch. The
differentiable path (`evalAD`, A211 phase 4) is the same layered function as `eval` (`evalLayered`): the analytic lobes are
`[Differentiable]`; the table energy terms (multiscatter, diffuse layer weight, metallic mix, dielectric F0) enter through
`DiffMaterialData` slots 14..19 as first-order expansions about the primal point, with central finite differences of the
table lookups as their derivative (`StandardMaterial.energyJacobian`), so `evalAD` equals `eval` bit for bit and its gradients
match finite differences of the loss to 2e-3 (`BSDFOptimizer.gradientsMatchFiniteDifferencesAndConverge`,
`BSDFOptimizer.evalADPrimalEqualsForwardEval`). Coat, sheen and anisotropy are constants there.

The four integral tables regenerate from their definitions with `scripts/gen-bsdf-lut.mjs` (`packages/falcor/tests/bsdf-lut-regen.test.ts`);
`sheen_ltc` (Zeltner 2022 LTC fit) is shipped data only.

Node contract: no node, property, edge or permutation is added or changed. Every material evaluator (MinimalPathTracer,
PathTracer, the BSDF integrator/viewer, DeferredLighting) now evaluates this BSDF through
`gScene.materials`. Every term follows Cycles 4.4.3's Principled closure term by term (no fitted factor); offline, these terms reproduce Cycles' 16-cell multiscatter white furnace to 0.0018 (`.scratch/A211/lutgen/cycles_terms.py`). Evidence: `BsdfFurnace.whiteOpaqueConservesEnergy` (white metals and dielectrics, roughness 0..1,
within 2%) and `DeferredLighting.lambertGgxMatchesPathTracerBsdf` (the raster model equals the path
tracer's BSDF for direct light). Native-Falcor oracle images diverge on purpose (the target is Cycles); they are
re-baselined through `check_tolerance` with the old values kept.

Raster consequence: `evalPrincipledEnergy` is shared, so DeferredLighting / ForwardAlphaBlend / StyleShade's
direct dielectric specular now carries the same Kulla-Conty compensation and diffuse layering; metals are unchanged. Their direct
dielectric Fresnel is still Schlick until phase 3 moves the raster passes onto the material BSDF
(`DeferredLighting.lambertGgxMatchesPathTracerBsdf` is strict for metals, logged for dielectrics).

The material instance must fit `FALCOR_MATERIAL_INSTANCE_SIZE` (256 B; it packs to 240 B):
`packages/falcor/tests/material-instance-size.test.ts` fails with the byte count otherwise, because a larger instance
makes the WGSL backend emit nothing for every material-dispatching program without a diagnostic.

## Migration status

| Phase | Content | Status |
|---|---|---|
| 1 | Tables and lookups moved into the material system; the raster passes' five private copies removed | done |
| 2 | Unified BSDF in `StandardMaterialInstance` (path tracers and every other material evaluator) | done |
| 3 | The five raster passes call the material BSDF instead of their own Lambert + GGX | done |
| 4 | `evalAD` on the unified BSDF; table regeneration script; the `brdf` property and the `BRDF_MODEL` permutation are removed (DeferredLighting, SkyVisibility, GlassRefraction reject `brdf`; the v1 reader drops it: `A211 v1-brdf-removed`) | in review |
