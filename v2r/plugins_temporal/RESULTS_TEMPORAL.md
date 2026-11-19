# V2R temporal passes on web-falcor: results (2026-11-13, agent tag `tmp`)

Host: visuspool03 (TITAN RTX, Turing, driver 610.57), assigned by the parent; one `nvidia-smi; who; df` check, idle, nobody logged in.
web-falcor @ e969701 (upstream tag commit, own clone under /var/tmp/wangxu-v2r-tmp), headless Chromium + Vulkan WebGPU. No A100, no test data, RPI files read-only.

## Turing adapter
nvidia / turing, features timestamp-query, subgroups, float32-filterable, texture-compression-bc; maxStorageBufferBindingSize 2 GiB, 8 storage textures per stage. Nothing missing for these passes, and GBufferRaster/MinimalPathTracer/ToneMapper run. The RT direct pass is slow on Turing (MinimalPathTracer 11.9 ms at 512², vs a whole frame of about 2.5 ms on the 4090 in the spike).

## Code
- `TemporalHistory.ts` + `TemporalCommon.slang`: shared infrastructure.
  - `History`: persistent textures, ping-pong history pairs, and a frame counter since the last reset (= RPI `Frame.t`). History resets on graph rebuild (new instances), setScene, resize, camera cut (global epoch: `V2R.cameraCut()` / `stepSeq({cut:true})`) and an optional `autoCut` distance.
  - Shared clock (fps), and a `TemporalPass` base class.
  - Slang: `warpBorder`/`reproject` (= torch grid_sample bilinear/border/align_corners=False), the RPI int64 lattice hash emulated in uint2, value/Gaussian noise, a group reduction.
  - Reused from web-falcor: TAA's allocate-on-shape-change of `prevColor`, Accumulate's setScene reset, and GBufferRaster `mvec`. `mvec` has the RPI MV convention exactly (prev − cur, fraction of W/H, y down).
  - What web-falcor lacks: its TAA never resets (no cut handling). Accumulate resets on every camera move, so it can't serve temporal filters.
- Ports: `RPITaa`, `RPIMotionBlur`, `RPIBoilingLines`, `RPIGrainT`, `RPIAutoExposure` (adapted luminance stays on the GPU), `RPITrails`. Params and names follow `rpi/passes_temporal.py`.
- Helper `TemporalDisocc`: an RPI-definition disocclusion mask from GBuffer posW + mvec + previous view depth, for live graphs.
- `../driver_temporal/`: a copy of the driver with `beginSeq / stepSeq / endSeq`. One graph stays alive across frames. Each frame takes a camera and/or input aliases (preloaded `key@NN`) and an optional cut, and returns readbacks, per-pass GPU ms and pass temporal state. The copy also adds `/reload`, `cameraCut`, `setFps` and `adapterReport`. Python wrapper: `client_temporal.py`.

## Parity vs torch TemporalRunner (`exp_temporal_parity.py`, `../out/temporal/parity/parity.json`)
- Setup: S100 (train), the 24-frame v1 path. Frozen AOVs + Mitsuba MV export (mv/disocc), identical float32 inputs on both sides, 512². Reference: torch CPU.
- Param sets: the RPI smoke params, plus alternates that cover every categorical branch.
- Error is computed frame by frame over all 24 frames.

| pass | params | max abs (worst frame) | mean abs | px > 1e-3 | GPU ms |
|---|---|---|---|---|---|
| taa | smoke (α .1, jitter 1, variance) | 4.6e-4 | 6.2e-7 | 0 | 1.71 |
| taa | α .25, jitter .5, minmax, γ 1.5 | 9.5e-7 | 8.1e-9 | 0 | 1.69 |
| taa | α .05, jitter 0, none | 4.8e-7 | 1.5e-8 | 0 | 1.24 |
| motion_blur | smoke (1.0, 12) | 7.2e-7 | 1.9e-8 | 0 | 1.11 |
| motion_blur | .5, 4 | 9.5e-7 | 4.4e-9 | 0 | 0.73 |
| boiling_lines | smoke | 1.1e-4 | 6.3e-8 | 0 | 1.99 |
| boiling_lines | thr .2, th 1, op .8, col .1, amp 1, cell 6, hold 1 | 2.0e-4 | 3.1e-8 | 0 | 1.35 |
| grain_t | smoke | 1.2e-5 | 2.1e-8 | 0 | 1.62 |
| grain_t | .03, 2.5, chroma 1, hold 3 | 1.9e-6 | 1.0e-8 | 0 | 1.77 |
| auto_exposure | smoke | 9.5e-7 | 7.3e-9 | 0 | 0.38 |
| auto_exposure | key .12, speed 4, lim 1.5, str .7 | 9.5e-7 | 1.8e-8 | 0 | 0.37 |
| trails | smoke (.85, max, screen) | 0 | 0 | 0 | 0.80 |
| trails | .6, mix, mv | 9.5e-7 | 1.7e-8 | 0 | 1.02 |

- **13/13 match to float32 level.** The largest errors come from the following:
  - TAA variance clip: cancellation in E[x²]−μ² changes the clamp bounds at a few pixels.
  - Boiling lines: the edge sigmoid, as in the v1 Outline port (4.6e-5).
- **Camera-cut reset:** in the same graph, frames 0–23, a cut, then 0–23 again. The second run is bit-identical to the first for all 13 cases, and the frame counter restarts.

## Live camera path (`exp_temporal_live.py`, `../out/temporal/live/live.json`, `../out/temporal/live_contact.png`)
- Setup: S100.glb (from vp04, vflip=false), the 24 meta.json path cameras.
- Graph: GBufferRaster → MinimalPathTracer (direct, 1 spp) → RPITaa (mv = GBuffer.mvec, disocc = TemporalDisocc) → RPIMotionBlur → ToneMapper.
- Falcor mvec vs the Mitsuba MV export: median error 0.0009 px, p95 0.0014 px, on the 90 % of pixels that are valid in both.
- TemporalDisocc vs RPI disocc: 99.4 % pixel agreement, IoU 0.89, share 4.9 % vs 5.3 %.
- MV-warped temporal error (RPI wTE, sRGB): 0.092 for the raw 1 spp image, 0.0091 after RPITaa (10×).
- Cut at frame 12, deterministic source (GBuffer albedo): the output after the cut is bit-identical to a fresh graph started at frame 12. Before the cut it is bit-identical to the run without a cut. Without a cut the output differs (0.57), so the reset is real.
- Frame time: 25.5 ms per frame including readback. GPU ms: GBuffer 1.19, Direct 11.9, Disocc 0.89, TAA 1.57, MB 0.81, TM 0.16.

## Notes / caveats
- Vite in the driver runs with watch off, so an edited plugin needs a driver restart, not only `/reload`.
- Falcor GBuffer `linearZ` is normalised, not view depth. TemporalDisocc therefore uses posW and the camera.
- Behaviour change vs a naive port: on the first frame after a reset/cut, RPIMotionBlur uses zero motion. This is RPI's frame-0 mv = 0. Falcor mvec would still point to the pre-cut camera.
- The cut-equivalence check needs deterministic sources. The PT's RNG depends on its own frame count, so it is not reset by a cut.
- GPU ms on Turing includes per-dispatch timestamps. Multi-dispatch passes (grain 8, AE 3) are not fused.
