# GPU physics milestones

| Milestone | Acceptance |
| --- | --- |
| 1. Fixed steps and state | Five CPU tests cover initialization, duplicate samples, skipped steps, rewind, invalidation and time conversion. Driver typecheck and git diff check pass. Reviewed clock separation, callback failure and the opt-in driver path against the web-falcor code standard. |
| 2. GPU particles and a world-space baffle | Apple M1 Pro WebGPU/Metal: five solver GPU tests and eight particle renderer regressions passed. The live sequence has 4,096 particles, moves the box at step 20 and samples step 36. Reverse-X count changes from 4,096 to 17. Raw solver bytes match on a different camera, and raw solver and rendered image bytes match at the same camera after skipping, a cut and rewinding. Targeted CPU checks (16), strict typechecks for the driver and render passes, Prettier, Oxlint and git diff check pass. Reviewed output ownership, deterministic contact ordering, opt-in integration and the standalone lab example against the web-falcor code standard. No scoring targets were generated. |
| 3. XPBD cloth and scene geometry | Two cold Chromium runs on vp11 (RTX A6000, driver 615.71.10) matched all state, beauty, ray hits and cut motion hashes. Three cloth tests and five particle regressions passed. A 1,024-vertex cloth released its right corner by 0.80 m in the project courtyard. Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d39-cloth-review/`. |
| 4. Sphere and box rigid bodies | Two cold Chromium runs on the same A6000 matched all state, beauty, ray hits and cut motion hashes. Three rigid tests and three cloth regressions passed. The cue ball moved the bottom block by 2.14 m and the top block fell 0.33 m. Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d39-rigid-review/`. |
| 5. SPH liquid, surface and model authoring | Two cold Chromium runs on the same A6000 matched raw particle state, gate pose, extracted triangle slots, beauty, ray hits and cut motion. Opening the courtyard sluice let 128 of 392 particles cross it. Two edited Slang stages changed the surface and replayed exactly. The compile and resource guards rejected bad source and oversized buffers. All 21 targeted GPU tests and 29 CPU tests passed. Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d39-liquid-review/`. |

At the milestone 2 follow-up, both the standalone lab and the original fountain courtyard reproduced particle-state and same-camera render bytes on an RTX A6000 (vp11, driver 615.71.10). Each run checked a new sequence, a skipped sequence from another camera, a cut back and a rewind. A second Chromium process reproduced both raw hashes for each scene. The five targeted GPU tests passed on each run. The two serialized runs held the GPU lock for 98 seconds total. Evidence is at `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d35-review/`.

## Post-D39 acceptance

- **Rotating rigid bodies.** Six GPU tests passed on vp11. The blue ball rotated about 73° and the upright box rotated about 90°. Both Chromium replays matched the raw state, camera output, ray hits and cut motion. Evidence at `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d39-rotation-review/`.
- **GPU ray-tracing refit.** Eleven GPU tests passed on vp11. The GPU updates the packed triangles and tree bounds without the old CPU refit. The CPU and GPU renders were identical in the courtyard cloth comparison. The original ray-hit coordinate hashes differ across modes, while two independent GPU runs exactly match each other. Evidence at `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d39-refit-review/`.
- **Finer liquid surface.** The 24×10×11 preset passed two independent vp11 replays, with matching raw state, mesh, camera output, ray hits and cut motion. A 512×512 frame took 100–102 ms at the fine resolution versus 85 ms on the default 18×8×9 lattice. The vertex buffer grew from 1.42 to 2.90 MiB. Thirteen targeted GPU tests passed. Evidence at `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_d39-fine-review/`.

## Reference implementation follow-up

| Sample | Scoring-class result |
| --- | --- |
| splashsurf liquid surface | Two fresh Chromium processes on RTX A6000 / 615.71.10 reproduced raw particle, gate, reconstructed mesh, image, ray-hit and cut-motion hashes. The 512 × 512 full-frame median was 104–111 ms, versus 97–102 ms in the previously verified faceted run with the same rendered particle and gate state. A same-window rerun of the old variant failed its raw particle skip check. The archived comparison uses the previously verified reference and retains the failed rerun log. Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_physics-reference-water/`. |
| Jolt box contacts | Two fresh processes reproduced pose, image, ray-hit and cut-motion hashes. The resting four-crate stack drifted 3.2 mm versus 4.5 cm with the old single contact and fell after the timed hit. Frame medians were 98–104 ms versus 104 ms. Seven GPU tests passed. Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_physics-reference-rigid/`. |
| Newton cloth | Two fresh processes reproduced cloth, image, ray-hit and cut-motion hashes. After release the same two corners were 1.35 m apart versus 0.88 m previously. Frame medians were 72–74 ms versus 61 ms. Five GPU tests passed, including opening a pre-fold and separating overlapping layers. Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_physics-reference-cloth/`. |

Both DEV Bistro clips use the verified G02 Lumberyard Bistro Interior from D37 batch-02, with source
attribution and reproduction instructions in the archived README. On the RTX A6000 / 615.71.10:

- Releasing the curtain's right corner lowered it by 0.529 m. The other corner stayed fixed.
  The final two processes measured 69–79 ms per frame. Evidence:
  `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_bistro-cloth-review/cut-recheck/`.
- The timed push turned the green bottle 89.98 degrees. The two processes measured 89–93 ms per frame.
  Evidence: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_bistro-rigid-review/`.

Both final pairs reproduced raw solver state, same-camera color, ray hits and cut motion. The raster
motion target is explicitly cleared on a physics cut so its words are all zero, independent of
small projection rounding differences. Moving frames still produce motion. A cold-run bottle
comparison before this change exposed the cut-motion discrepancy.

### Bistro curtain lighting correction

The G02 curtain restricts single-ray reflection occlusion to smoother materials. This removes
the sharp reflected window grid on rough cloth. The targeted lighting regression passed on
vp11, and two cold Chromium runs matched the cloth state, same-camera image, ray hits and
zero cut motion byte for byte. Frame medians were 46 and 72 ms. The archive includes the
matched-state comparison and the curtain release: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_bistro-cloth-clean/`.

### Complete splashsurf reconstruction and liquid replay

The imported gate sample uses shared marching-cubes edge vertices, crowding-weighted position
smoothing and smoothed normals. On RTX A6000 / 615.71.10 its 512 × 512 complete-frame medians
were 137 and 140 ms. With the same particle and gate bytes, the old mesh took 121 ms and the
gradient-only port took 126 ms. The original published frame used the floating-point solver and
took 97–102 ms.

The original replay investigation found 951 unequal float words at the first simulation step,
mostly velocities, after matching initial bytes and before the gate action. The solver now steps
on an integer grid to keep those rounding differences out of particle state. The old and new
mesh modes both passed 39 exact intermediate particle comparisons with the revised solver.
Five targeted GPU tests and two independent full-mesh runs also passed, comparing particle and
mesh data, image, ray hits and zero cut motion. The archive contains both three-panel rows,
per-step evidence and replay logs: `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_physics-full-water/`.

The original solver also diverged when seeking in the same camera, when rendering step zero
before the seek, and when replaying both sequences one frame at a time. The old arithmetic
therefore diverged independently of the seek and camera-control paths. The first observed
departure was in particle state. The exact driver-level rounding mechanism was not isolated.
See `old-production-conditions/` in the same archive.

### SPlisHSPlasH pressure projection and drop smoothing

The gate demo uses deterministic neighbour buckets and a fixed-point divergence and density
pressure projection at 60 Hz. Surface reconstruction reuses particle candidates and mesh
adjacency. The open gate passed 109 of 392 particles. At 512 × 512 on vp11 (A6000, 615.71.10),
old complete-frame medians were 128.0 and 134.3 ms, compared with 124.9 and 126.4 ms for the
new solver demo. More smoothing around small drops measured 127.5 and 128.6 ms. It keeps the
same particle and gate data. It slightly shrinks some small drops. Four solver substeps were
slower and are retained only as a comparison in the run evidence.

Six targeted GPU tests passed. Each configuration matched across two independent Chromium
runs, including the geometry, image, ray hits and zero motion on a cut. Evidence:
`/data/nas/ac146902/v2r/runs/2026-11-25_a6000_physics-dfsph/`.
