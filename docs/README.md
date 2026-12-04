# web-falcor — Framework Design

A WebGPU-based reimplementation of [NVIDIA Falcor 8.0](https://github.com/NVIDIAGameWorks/Falcor)
targeting **exact 1:1 feature parity wherever the web platform allows**, with every
gap explicitly marked and explained.

Reference: upstream clone at the repo-root `Falcor/` (commit `eb540f67`, built
natively at `Falcor/build/linux-gcc` for ground-truth comparison).

---

This is the design-docs index. The design is split across the files below so each
part stays readable; the original section numbers (§1–§11) are **preserved across
the files**, so every `§N` cross-reference in the text resolves via the map below.

## Contents

| Sections | Document | Covers |
|---|---|---|
| §1–§3 | [architecture.md](architecture.md) | Goals & ground rules · WebGPU-vs-WebGL2 platform decision · architecture overview + repo layout |
| — | [architecture-rules.md](architecture-rules.md) | Core "Everything as Render Graph Node" principle · normative rules R1–R7 · violation labels (V1–V4, P9) · CPU/GPU conformance suites |
| §4–§5 | [shader-system.md](shader-system.md) | Slang→WGSL compilation pipeline · reflection-driven binding · WebFalcor platform shims · software ray tracing (no RT hardware) |
| §6 | [module-mapping.md](module-mapping.md) | Module-by-module Falcor→web mapping (`Core`, `Scene`, `Rendering`, `RenderGraph`, UI, scripting, `Utils`, `DiffRendering`) |
| §7 | [testing.md](testing.md) | Testing strategy · verified oracle results (web vs native DXR) · upstream image-test graph pass-rate |
| §8–§9 | [parity-matrix.md](parity-matrix.md) | Feature parity matrix (platform/core, all 29 render-pass directories / 38 pass classes, scene & materials, ecosystem) · known behavioral divergences |
| §10–§11 | [roadmap.md](roadmap.md) | Roadmap (M0–M8) · resolved design questions |
| — | [extending.md](extending.md) | Adding passes (`npm run new:pass`), plugins (`?plugin=`), core changes and shader overrides |
| — | [npm.md](npm.md) | The npm packages, the prebuilt viewer, the Vite plugin for runtime assets, and releasing |
| — | [migrating.md](migrating.md) | Porting your own Falcor passes, shaders and core changes: the C++ → TypeScript API mapping, WGSL/WebGPU shader rewrites, and silent behavioural differences |
| — | [scripting.md](scripting.md) | Scene and render-graph scripts in JS or Python, the JS script API, the `py2js` converter, and how equivalence is checked |
| — | [light-cookie.md](light-cookie.md) | DeferredLighting light cookies (spot/directional projection), procedural cookies (LightCookiePattern) and the StyleAovs per-instance scalar AOV |
| — | [subset-raster.md](subset-raster.md) | SubsetRaster: re-rasterise only chosen instances into separate G-buffer targets, with a visible/hidden mask |
| — | [stylized-focus.md](stylized-focus.md) | StylizedFocus (region-of-interest blur/desaturation) and SelectiveBloom (bloom from selected object ids) |
| — | [degenerate-face-normal.md](degenerate-face-normal.md) | Face normals of collinear / zero-area triangles: the finiteness guard, its fallbacks, and the shadow-map lookup check |
| — | [material-bsdf.md](material-bsdf.md) | The unified material BSDF shared by the path tracers and raster passes, and its BSDF energy tables (material-system data) |
| — | [colour-pipeline.md](colour-pipeline.md) | Exposure and display transforms: ToneMapper exposure sources, AutoExposureHistogramPass / AutoExposureMeanPass, AgX / PBR Neutral |
| — | [khronos-conformance.md](khronos-conformance.md) | Shared Khronos glTF-Sample-Assets conformance test set, 256-spp Cycles references, and engine scoring runner (A200) |

## Status markers

The ✅ / 🟡 / 🔶 / ⏳ / ❌ / 🟠 markers used throughout the parity matrix and mapping
tables are defined in [architecture.md §1](architecture.md#1-goals-and-ground-rules).
