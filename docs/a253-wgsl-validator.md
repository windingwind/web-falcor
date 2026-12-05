# A253: WGSL validation in the all-shader CPU check

Standalone tool (this pin): `tests/helpers/wgsl-validator.ts` (WgslBatch) validates WGSL with Tint through Dawn, and
`tests/wgsl-dawn/wgsl-validator.dawn.ts` holds its Dawn controls (outside the default vitest glob, because the NEMO/VP landing runs `vitest` on every package and Dawn + lavapipe exist only in the vp01 runner; run them with `npm run test:wgsl` in `packages/falcor` under the env below; they FAIL, never skip, without Dawn or a CPU adapter), including A196's Resolve error class (textureLoad on a write-only storage
texture; the real GlassRefractionResolve fix, 91a732f0, is not on main yet) and the `@interpolate` fixup case. Hooking it into
the all-shader check (`shader-programs-compile.test.ts`, A211) and the release-guard step are follow-ups; the sections below
describe that integration.

`packages/falcor/tests/shader-programs-compile.test.ts` compiles every recorded program to WGSL with Slang, applies production's
`fixupWgsl` (`src/Core/Program/WgslFixups.ts`, the function `Program.ts` uses before `createShaderModule`) and validates the
result with Tint, the validator Chrome/Dawn runs in the GPU gates (gate browser: Chrome for Testing 149.0.7827.55).
It catches module-level errors such as A196's `textureLoad` on a write-only storage texture before any GPU run.
It does not cover pipeline/layout-level errors (binding counts, workgroup storage size, storage-texture format retargeting
in `ComputePass`); the A248 binding probe guards the 16-storage-buffer cap.

- Tool: npm `webgpu` (Dawn's node bindings), EXACT version in `package.json`, `package-lock.json` committed. 0.4.0 and 0.6.2
  gave identical results on all 1253 unique modules.
- Runner (vp01, Oracle Linux 9; CPU only, no GPU is touched, the child refuses a hardware adapter):
  `LD_LIBRARY_PATH=/var/tmp/wangxu-v2r-e38029/a253/lib-min VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json CUDA_VISIBLE_DEVICES=`
  `lib-min` holds ONLY symlinks to `libstdc++.so*` and `libgcc_s.so*` of a conda-forge env (libstdcxx-ng 16.2.0, needed because
  dawn.node wants GLIBCXX_3.4.30). Do not put the whole conda env on the path: its libgomp broke lavapipe's threads
  (glibc pthread assertions). Create the env with `conda create -p <dir> --override-channels -c conda-forge libstdcxx-ng`; the
  exact packages are in `docs/a253-conda-lock.txt`.
- Dawn runs as ONE batch in a child node process (`tests/helpers/wgsl-validator-child.mjs`): inside a vitest worker dawn.node aborts
  with a glibc assertion, and a Dawn process left idle between requests hangs, so the check collects the modules first.
- Cost: Tint takes about 13 s over the 1253 unique modules (+1% of the 21 min compile).
- Known failures: `tests/fixtures/wgsl-known-failures.json` (program, normalised first error line, owner, reason, optional
  expiry). An unlisted error fails; a listed entry that no longer fails fails too (stale); past its expiry it fails.
  The 3 `TextureArrays.cs.slang:testWrite` entries are expected failures by suite design (`FalcorTest.Texture_NestedArrays`).
- Device features: the gate's list (timestamp-query, texture-compression-bc, texture-compression-bc-sliced-3d, float32-filterable,
  float32-blendable, indirect-first-instance, subgroups, texture-formats-tier1, chromium-experimental-timestamp-query-inside-passes;
  uni-diag, vp04 0dbdc479 receipt), not every lavapipe feature, so a module needing an extra feature fails here as in the gate.
  Gate features the adapter lacks are logged; a missing `subgroups` fails the batch. A validation error from popErrorScope
  outside the compilation messages is reported as an error.
- Tint revision: npm `webgpu` 0.4.0 (2026-03-27); its Dawn commit is not printed by the package. Chrome 149.0.7827.55 bundles the
  Dawn of its own DEPS. 0.4.0 and 0.6.2 agree on all 1253 modules, so the revision gap did not matter on today's content.
- Landing: `land-nemo.sbatch` runs vitest on every package in the NEMO allocation, where this check cannot run (no Dawn/lavapipe in
  the bundle, hardware adapter refused, 600 s timeout): it needs an explicit reviewed exclusion and a release-guard step on vp01.
