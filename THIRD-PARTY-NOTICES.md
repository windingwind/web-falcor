# Third-party notices

web-falcor is a WebGPU reimplementation of **NVIDIA Falcor**. It is derived from
Falcor's source and shader code, and it mirrors Falcor's module layout, APIs, and
`.slang` shaders. That upstream code is licensed by NVIDIA CORPORATION under the
BSD-3-Clause license reproduced below. Its copyright notice and license terms are
retained here as the license requires (see also the `WebFalcor/Overrides` shader
headers, which mark each file derived from an upstream Falcor shader).

web-falcor's own code is licensed separately under the MIT license — see
[LICENSE](LICENSE).

---

## NVIDIA Falcor

- Project: https://github.com/NVIDIAGameWorks/Falcor
- License: BSD-3-Clause

```
Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions
are met:
  * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the distribution.
  * Neither the name of NVIDIA CORPORATION nor the names of its contributors may be used to endorse or promote products derived
    from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Falcor in turn links several NVIDIA components under their own licenses (DLSS,
RTXGI, RTXDI, NRD). web-falcor does not vendor these; where it reimplements a
feature (e.g. RTXDI), consult the upstream license before redistributing:

- DLSS: https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt
- RTXGI: https://github.com/NVIDIAGameWorks/RTXGI/blob/main/License.txt
- RTXDI: https://github.com/NVIDIAGameWorks/RTXDI/blob/main/LICENSE.txt
- NRD: https://github.com/NVIDIAGameWorks/RayTracingDenoiser/blob/master/LICENSE.txt

`npm run setup:web` downloads the SDK shader headers Falcor's shaders include
into the untracked `Falcor/external/` tree of your checkout. They are fetched
from the vendors' public repositories at the versions Falcor pins and are not
committed to or redistributed by this repository:

- NanoVDB `PNanoVDB.h` from [OpenVDB v9.1.0](https://github.com/AcademySoftwareFoundation/openvdb/tree/v9.1.0) — MPL-2.0
- [RTXDI SDK v1.3.0](https://github.com/NVIDIAGameWorks/RTXDI/tree/v1.3.0) `rtxdi-sdk/include/rtxdi/` headers — NVIDIA RTX SDKs license (link above)

---

## Prebuilt viewer and npm packages

The GitHub Pages demo and the `@web-falcor/*` npm packages (built by
`scripts/build-web.mjs` and `scripts/build-packages.mjs`) redistribute the
following, unmodified, under their own licences. The licence texts are in
[`licenses/`](licenses/), which ships with both.

| Component | Version | Licence | Source |
|---|---|---|---|
| Falcor shader sources and test scenes | `eb540f67` | BSD-3-Clause (above) | https://github.com/NVIDIAGameWorks/Falcor |
| slang-wasm (the Slang compiler) | 2026.18.2, 2026.5.2 | Apache-2.0 WITH LLVM-exception | https://github.com/shader-slang/slang |
| Pyodide | 314.0.2 | MPL-2.0 | https://github.com/pyodide/pyodide |
| numpy, Pillow (Pyodide wheels) | per `pyodide-lock.json` | BSD-3-Clause, MIT-CMU (texts inside each wheel) | https://github.com/pyodide/pyodide |
| Draco decoder | 1.5.7 | Apache-2.0 | https://github.com/google/draco |
| TinyUSDZ | 0.9.1 | Apache-2.0 and MIT (`node_modules/tinyusdz/LICENSE`) | https://github.com/lighttransport/tinyusdz |
| Assimp, OpenSubdiv, MikkTSpace, NRD (compiled to wasm) | see `packages/falcor/wasm/` | licence files beside each module | see the licence files |

The NRD and RTXDI **shader sources** and the NanoVDB header are not
redistributed. The prebuilt viewer fetches them at runtime from the vendors'
repositories (the URLs above, at the same pinned versions) and applies
web-falcor's WGSL patches to NRD's shaders in the browser
(`packages/render-passes/src/NRDPass/NRDShaderPatch.js`).


## glTF PNG decoding

PNG decoding preserves RGB behind zero alpha, which remains meaningful for
glTF data maps and emissive textures. The following JavaScript packages are
bundled in the viewer and installed as dependencies of the core npm package.
Their unmodified licence texts ship in `licenses/`.

| Component | Version | Licence | Source |
|---|---|---|---|
| fast-png | 8.0.0 | MIT (`licenses/fast-png-MIT.txt`) | https://github.com/image-js/fast-png |
| fflate | 0.8.3 | MIT (`licenses/fflate-MIT.txt`) | https://github.com/101arrowz/fflate |
| iobuffer | 6.0.1 | MIT (`licenses/iobuffer-MIT.txt`) | https://github.com/cheminfo/iobuffer |


## Test assets

The skinning tests use one third-party model, committed unmodified in
`tests/gpu/assets/`. Their reference poses come from three.js (a development
dependency only; see `scripts/gen-skinning-reference.mjs`).

| Asset | Licence | Source |
|---|---|---|
| `RobotExpressive.glb`: model by Tomás Laulhé (Quaternius), modifications by Don McCurdy | CC0 1.0 | https://github.com/mrdoob/three.js/tree/r185/examples/models/gltf/RobotExpressive |

## splashsurf

- Project: https://github.com/InteractiveComputerGraphics/splashsurf
- Revision: `56d3e6ac444cf8540c238a4391483955a9484210`
- License: [MIT](licenses/splashsurf-MIT.txt)
- `packages/render-passes/src/Physics/Splashsurf.slang` adapts the cubic
  spline and its derivative from `splashsurf_lib/src/kernel.rs`. The volume
  weighting and outward gradient follow `sph_interpolation.rs`.
- The Slang variant evaluates both the surface field and its gradient in the
  existing bounded grid using ascending particle indices. It interpolates the
  sampled gradient at each mesh vertex and uses the solver's recorded density
  for relative particle volume.
- `SplashsurfCases.ts` packs the upstream classic case table from
  `splashsurf_lib/src/marching_cubes/marching_cubes_lut.rs`.
  `LiquidMesh.slangh` uses its edge interpolation and shared connectivity,
  the weighted-neighbour feature term from `splashsurf/src/reconstruct.rs`,
  and the mesh and normal Laplacian smoothing from `postprocessing.rs`.
  The Slang adaptation uses bounded, stable GPU slots and reconstructs the
  previous mesh alongside the current mesh for replayable motion.

## Jolt Physics

- Project: https://github.com/jrouwe/JoltPhysics
- Revision: `cb1a6244912555d12b580265ce7540de262eab44`
- License: [MIT](licenses/JoltPhysics-MIT.txt)
- `JoltManifold.slang` adapts the convex clipping and contact selection
  from `Jolt/Geometry/ClipPoly.h` and
  `Jolt/Physics/Collision/ManifoldBetweenTwoFaces.cpp`. The clamped cumulative
  normal impulse and warm start follow the contact constraint implementation.
- This variant specializes Jolt's approach for box faces, spheres and a
  stationary floor, with a fixed iteration and contact order on the GPU.

- `RigidJointSolve.slangh` follows Jolt's effective-mass constraint rows and
  compliant spring terms in `Physics/Constraints/ConstraintPart`. The port
  solves ball, hinge, slider, limits and motors in the same fixed joint order
  as the Web-Falcor rigid contact loop.

## Newton

- Project: https://github.com/newton-physics/newton
- Revision: `f8419b295f128d2835a5d9e7bafb9f181ae74924`
- License: [Apache-2.0](licenses/Newton-Apache-2.0.txt)
- `NewtonCloth.slang` adapts the dihedral angle and its derivative from
  `newton/_src/solvers/vbd/particle_vbd_kernels.py` and triangle closest-point
  weights from `newton/_src/geometry/kernels.py`. The Slang port applies them
  as position constraints with stable geometry order in the existing cloth pass.
- `RigidContactXPBD.slangh` follows the rigid-contact projection of
  `newton/_src/solvers/xpbd/kernels.py` at `f844b64a9487241d1717126d0d06328ebd720bbb`.
  It accumulates contacts in fixed pair order, weights the pose corrections by
  contact count, and applies restitution after recovering velocities.
- `RigidJointXPBD.slangh` uses the positional joint constraints and
  compliance and damping equations from the same Newton revision. Joint
  rows run in array order and the actuator retains a bounded velocity impulse.
- The optional particle contact and cloth material paths follow the same
  revision's particle-shape projection, spring and bend damping equations.
  Shader ownership and contact ordering use the existing Web-Falcor layouts.
- `XPBDSoftBody.cs.slang` adapts the two tetrahedral strain constraints
  in Newton's SolverXPBD. Vertex-disjoint sets replace atomic accumulation
  so the exact ordering can be captured in replay.

## NVIDIA Warp

- Project: https://github.com/NVIDIA/warp
- Revision: `0c00d8293d48c6340fe5cdce4b3351571eda6f20`
- License: [Apache-2.0](licenses/Warp-Apache-2.0.txt)
- `clothClosestEdgeWeights` adapts the forward segment closest-point
  calculation in `warp/native/intersect.h`, also used by Newton cloth.
- `SmokeFireGrid.cs.slang` adapts the backtrace and iterative pressure projection
  in `warp/examples/core/example_fluid.py` to a three-dimensional grid with
  face-centred velocities and closed walls.
- The optional reference smoke step follows the order and equations described by
  [Mantaflow](https://github.com/tum-pbs/mantaflow) (Apache-2.0). It applies
  signed inlet velocities and buoyancy in Web-Falcor's SI units. Blender 4.4.3
  supplies the independent comparison scenes.

## SPlisHSPlasH

- Project: https://github.com/InteractiveComputerGraphics/SPlisHSPlasH
- Reference revision: `dba6b26b9387ab6bdd187d6df0a7c9d490d03500`
- Copyright (c) 2016 Jan Bender
- License: [MIT](licenses/splishsplash-MIT.txt)
- `SPHProjection.slangh` adapts the pressure factor, density rate and density projection
  from `SPlisHSPlasH/DFSPH/TimeStepDFSPH.cpp`. The bounded integer implementation uses
  fixed Jacobi iterations and retains this project's existing kernel. The opt-in
  wall pressure also evaluates equal-volume stationary samples in the solid.


## Google Filament

- Project: https://github.com/google/filament
- Revision: `91f3ea0fff085d780cd13a7d5a3c93802efae611`
- Copyright (C) 2015 The Android Open Source Project (adapted IBL and SH sources)
- Copyright 2023 The Android Open Source Project (repository licence notice)
- License: [Apache-2.0](licenses/Filament-Apache-2.0.txt)
- `packages/render-passes/src/RasterLighting/EnvPrefilter.slangh`,
  `EnvPrefilterCapture.cs.slang`, `EnvPrefilterDownsample.cs.slang`,
  `EnvPrefilterSpecular.cs.slang`, `EnvPrefilterSH.cs.slang`, and
  `EnvPrefilterPass.ts` adapt Filament's IBL prefiltering algorithms:
  - PMREM GGX filtered importance sampling (`omegaP`, `omegaS`, `K = 4` mip
    level selection after Křivánek & Colbert 2007) from
    `libs/ibl/src/CubemapIBL.cpp` and `libs/iblprefilter/`
    (`Copyright (C) 2015 The Android Open Source Project`).
  - Quadratic perceptual-roughness-to-LOD mapping
    (`perceptualRoughnessToLod` / `lodToPerceptualRoughness`) and specular
    dominant reflection direction (`getSpecularDominantDirection`) from
    `shaders/src/surface_light_indirect.fs` and `tools/cmgen/src/cmgen.cpp`
    (`Copyright (C) 2015 The Android Open Source Project`).
  - Exact spherical cubemap texel solid angle (`areaElement`) and L2 spherical
    harmonics irradiance projection from `libs/ibl/src/Cubemap.cpp` and
    `libs/ibl/src/CubemapSH.cpp`
    (`Copyright (C) 2015 The Android Open Source Project`).
- The Slang/TypeScript adaptation runs as a WebGPU `RenderPass` node outputting
  a filterable HDR cubemap mip chain (`envPrefiltered`) and a 9×`float4` L2 SH
  radiance buffer (`envIrradianceSH`) over explicit `RenderGraph` edges.

## Smoke detail references

- The vorticity confinement force is based on the equation in [Visual
  Simulation of Smoke](https://graphics.stanford.edu/courses/cs448-01-spring/papers/fedkiw.pdf)
  by Fedkiw, Stam and Jensen. The visual refinement follows the separation
  of simulated motion and advected detail in [Wavelet Turbulence for Fluid
  Simulation](https://cgl.ethz.ch/Downloads/Publications/Papers/2008/Kim08/Kim08.pdf)
  by Kim, Thürey, James and Gross. The implemented detail is seeded value
  noise. No source from either paper was copied.

## Cycles BSDF albedo tables (material-system BSDF energy data)

- Project: Blender Cycles, https://projects.blender.org/blender/blender (`intern/cycles/scene/shader.tables`)
- Revision: Blender v4.4.3
- Copyright 2011-2023 Blender Foundation
- License: [Apache-2.0](licenses/Apache-2.0.txt) (that file carries SPDX-License-Identifier: Apache-2.0)
- `packages/falcor/src/Scene/Material/BsdfLutTables.ts` holds the `ggx_E`, `ggx_Eavg`,
  `ggx_gen_schlick_ior_s`, `ggx_gen_schlick_s` and `sheen_ltc` tables verbatim as float data.
  `Scene` appends them to the material system's `materialBuffer0`, and shaders read them through
  `MaterialSystem` (`IBsdfLut`). The shader lookups in `WebFalcor/Rendering/Materials/BsdfEnergyLut.slangh`
  were written independently; no other Blender code was copied.
- Status: copied data, pending an in-repo precompute script that regenerates the tables from their
  definitions (directional-albedo and average-energy integrals) and matches this data within float
  tolerance (required before A211 phase 4 lands).

## Filament (AgX tone mapping)

- Project: https://github.com/google/filament
- Revision: `91f3ea0fff085d780cd13a7d5a3c93802efae611`
- Copyright (C) 2021 The Android Open Source Project
- License: [Apache-2.0](licenses/Apache-2.0.txt)
- `ToneMapperDisplay.ps.slang` (`toneMapAgX`, `agxLookPunchy`, default `agxMode = "Analytic"`)
  ports `AgxToneMapper` from `filament/src/ToneMapper.cpp`: the AgX inset and outset matrices
  (which Filament takes from Blender's AgX, EaryChow/AgX_LUT_Gen), the log2 encoding range, the
  sigmoid fit and the Punchy look. Changes: conversion from and to linear Rec.709 around the
  Rec.2020 transform, and a 2.4 instead of 2.2 linearisation exponent to match Blender 4.4's
  "AgX Base sRGB".

## OpenColorIO and AgX BlenderOCIO LUT generator (A411)

- Projects:
  - OpenColorIO: https://github.com/AcademySoftwareFoundation/OpenColorIO ([BSD-3-Clause](licenses/OpenColorIO-BSD-3-Clause.txt))
  - Troy James Sobotka, AgX / SB2383-Configuration-Generation: https://github.com/sobotka/AgX and https://github.com/sobotka/SB2383-Configuration-Generation ([MIT](licenses/Sobotka-AgX-MIT.txt))
  - Licence audit of Blender's prebaked `.cube` tables: Blender 4.4.3's `datafiles/colormanagement/config.ocio` references `https://github.com/EaryChow/AgX` (generated by `https://github.com/EaryChow/AgX_LUT_Gen`) and notes `See ocio-license.txt for details`, while `EaryChow/AgX_LUT_Gen` publishes no standalone permissive `LICENSE` file and Blender's shipped `colormanagement/` tree omits `ocio-license.txt` (within Blender's GPL-2.0-or-later repository). Because those prebaked `.cube` files are not clearly redistributable under a standalone permissive licence, **neither `AgX_Base_sRGB.cube` nor `luminance_compensation_bt2020.cube` is copied or redistributed**.
- Instead, `packages/render-passes/src/ToneMapper/AgXLut.ts` and `scripts/gen-agx-lut.mjs` deterministically synthesize both `RGBA16Float` 3D LUTs (`57^3` base sRGB and `37^3` BT.2020 luminance compensation) from published colorimetric specifications (ITU-R BT.709, ITU-R BT.2020, FilmLight E-Gamut primaries, CIE 2012 2-degree physiological luminance negative-offset compensation) and Troy Sobotka's MIT AgX hyperbolic sigmoid equation.
- `ToneMapperDisplay.ps.slang` (`toneMapAgXBlenderOcio`, `agxMode = "BlenderOCIO"`) and `AgXLut.ts` implement OpenColorIO v2's 6-simplex tetrahedral 3D LUT interpolation, `GradingTone` quadratic B-spline shadow curve (`Punchy`), and `GradingPrimary` log contrast/saturation equations (`VeryHighContrast`..`VeryLowContrast`) under OpenColorIO's BSD-3-Clause licence.

## Khronos PBR Neutral

- Project: https://github.com/KhronosGroup/ToneMapping
- Revision: `180b1a7bddec33f73fe41712a2963cc3ad8e5547`
- Copyright The Khronos Group Inc.
- License: [Apache-2.0](licenses/Apache-2.0.txt)
- `ToneMapperDisplay.ps.slang` (`toneMapPBRNeutral`) ports `PBR_Neutral/pbrNeutral.glsl`
  unchanged apart from GLSL-to-Slang syntax.

## Auto-exposure references

- `AutoExposureHistogramPass` follows the published metering design of Filament and Unreal
  Engine (log-luminance histogram, percentile window, EV clamp, exponential adaptation) and the
  photographic EV100 calibration of Lagarde and de Rousiers, [Moving Frostbite to Physically
  Based Rendering](https://seblagarde.wordpress.com/wp-content/uploads/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf)
  (2014, §4.6). No source code from either engine was copied.

## Joe–Kuo Sobol direction numbers

- Data: [D(6) direction numbers](https://github.com/joe-kuo/sobol_data/blob/835a7d7b1ee3bc83e575e302a985c66ec4b65249/new-joe-kuo-6.21201)
- License: [BSD-3-Clause](licenses/joe-kuo-sobol-BSD-3-Clause.txt)
- The shader contains the first 64 axes expanded to 32-bit direction columns.
