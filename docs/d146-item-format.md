# D146 Unified Item Format (`v2r-project/1`)

D146 replaces the three legacy per-tier item surfaces (JSON IR + side arrays, sandboxed `@v2r/graph`, and single-file extreme `Proposal.cs.slang`) with **one project layout and one tool loop** across all tiers, differing only in editable scope.

## 1. Project Layout

Every item is one self-contained directory:

```text
<project>/
  project.json          # manifest (schema: "v2r-project/1")
  scene/                # read-only item scene (.pyscene / .scene.js) + assets
  refs/                 # read-only reference images (governed by ITEM_RULES.md: NEVER same-scene renders)
  graph.ts              # visible TypeScript render graph exporting buildGraph(ctx) -> RenderGraph
  passes/               # optional custom RenderPass modules (<Name>.ts + <Name>.cs.slang) wired into graph.ts
  artifacts/            # per-run outputs (r00/, r01/, ...): rendered PNGs, inspect previews, run.json
```

### Core Invariants

1. **Everything is a visible graph node:** lights (`LightEdit`), materials (`MaterialEdit`, `ClayOverride`), time (`FrameClock`, `HitStopClock`, `MultiClockShutter`), camera (`CameraEdit`, `CameraShake`, `DollyZoom`), geometry/deformation (`ObjectEdit`, `KeyframeAnimation`, `Sculpt`, `WorldBend`), and custom passes (`passes/<Name>.ts`) are all explicit nodes in `graph.ts`.
2. **Zero hidden harness passes and zero side channels:** `V2R.runProject` executes only the `RenderGraph` returned by `buildGraph(ctx)` — no `ir.lighting` / `ir.materials` side arrays, no hidden driver camera/frame-hook overwrites, and no comment-smuggled properties.
3. **Reference images (`refs/`):** governed by `ITEM_RULES.md` — `refs/` never contains a same-scene reference render.

## 2. Editable Scope Mechanisms (`editableScope`)

`project.json` configures `editableScope` as a pure mechanism; which scope a difficulty tier uses is decided per item on the item side (never hard-coded in the engine or harness tools):

| `editableScope.mode` | Writable paths | Enforced checks |
|---|---|---|
| `"params_only"` | `graph.ts` only | Path jail + TypeScript safety check + `verifyParamsOnlyTopology` (identical pass IDs, pass types, edges, and marked outputs vs baseline; optional `editablePassIds` lock). |
| `"graph"` | `graph.ts` only | Path jail + TypeScript safety check; any registered engine node may be added, removed, or rewired. `passes/` is read-only. |
| `"graph_and_passes"` | `graph.ts` and `passes/<Name>.{ts,cs.slang,slang}` | Path jail + import allowlist (`@web-falcor/falcor`, `@web-falcor/render-passes`, local `./*.slang?raw` / `./*.js`) + optional `allowedPassFiles` and `maxEmbeddedNumbers`. |

`scene/`, `refs/`, `project.json`, and `artifacts/` are always read-only to the agent.

## 3. Unified Harness Tools (`v2r/project/`)

Exposed as both a typed library (`v2r/project/index.ts`) and a JSON CLI (`node v2r/project/cli.mjs <projectDir> <cmd>`):

- **Edit files (`list`, `read`, `write`, `edit`):** path-jailed to `<project>/`, enforces `editableScope` and `params_only` topology invariance on write, returning `PASS`/`FAIL` with actionable `fix:` diagnostics.
- **`run`:** executes `scene/` + `graph.ts` (+ `passes/*.ts`) via `v2r/driver.mjs` (`POST /project/run` -> `window.V2R.runProject`), writing rendered outputs, optional `inspect` port previews, and `run.json` to `artifacts/rNN/`.
- **`read_pass <Type>`:** reads TypeScript source for library nodes indexed from the engine's public pass registries. It only reads sources present in this project's filtered library.
- **`inspect [--driver URL]`:** build the graph and list reflected output ports without executing it or allocating a render round. Pass a listed texture port to `run --inspect Pass.port` to capture it.
- Failed render rounds include fix hints for known program errors and up to two relevant skill packs. A pack from either of the preceding two render rounds is not repeated. The seven packs are also available through `skill`. Slang diagnostics name the authored file, line and column when the compiler location matches a file in `passes/`.
- **`look <path> [--crop x,y,width,height]`:** views own artifacts/previews (`artifacts/rNN/*.png`) and reference images (`refs/*.png`).
  - Crop coordinates are integer pixels from the top left. Crops affect the returned view only.
  - **Standing rule:** `look` **never** computes any comparison metric (no L1, no PSNR, no diff) against `refs/`. For `artifacts/**` it returns single-image stats of the agent's **own** output (`finite`, `minRgb`, `maxRgb`, `meanRgb`, `meanLuminance`); for `refs/**` it returns view-only metadata (`width`, `height`, `path`).

## 4. Sample Project

`v2r/examples/d146-sample-project/` is a self-contained `v2r-project/1` project (`studio_box.scene.js`, `graph.ts` with `FrameClock`, `CameraEdit`, `LightEdit`, `MaterialEdit`, `GBufferRaster`, `DeferredLighting`, `ToneMapper`, `ColorBalance`, and a different-scene `refs/style_ref.png`), verified end-to-end across all three scope mechanisms in:

- CPU contract test: `packages/render-passes/tests/d146-project-format.test.ts`
- Hardware WebGPU E2E test: `tests/gpu/suites/a432-d146-project.gpu.test.ts`

## 5. Scoring contract (A464)

What is scored: the **submitted snapshot** (`graph.ts` + `passes/` of the submitted round) is rendered on the item scene from **held-out views** and compared with the **answer program** rendered the same way. Several different programs can be correct; only the renders are compared.

- **Scoring bundle**, kept next to the item and never inside the project directory the agent works in (the same idea as a Harbor verifier's `tests/`, which are only mounted after the agent has finished):

  ```text
  <item>.scoring/
    scoring.json   {"schema": "v2r-d146-scoring/1", "scorer": "effect-score/3", "views": [{origin, target, up, fovY}, ...], "frames": [0], "startValidMax": 0.9}
    start/         graph.ts (+ passes/) the agent was given
    base/          optional: the pipeline without the effect (the "missing effect" control); default = start
    answer/        graph.ts (+ passes/) of the answer program
  ```

- **Held-out views replace the camera.** The scorer disables every `CameraEdit` node the program built and sets the scene camera to the view, so moving the camera in `graph.ts` cannot change the scored render. Nodes downstream of the camera (`CameraShake`, `DollyZoom`) still apply.
- **Render set** (`npx vite-node v2r/project/score-render.ts -- --project DIR --bundle DIR --out DIR [--round r03]`): answer (twice, the replay control), start, base if present, and the submitted snapshot, on every view and frame, written to `OUT/renders.json` plus PNGs. The submitted program is `artifacts/rNN/src/` of the chosen round (A462); until a snapshot exists the live project files are used and `renders.json` says `source: "live"`.
- **Distances and score** (`python3 v2r/project/score_d146.py --renders OUT`): LPIPS and LDR-FLIP of each program against the answer render, mean over views and frames, normalised by the pinned `effect-score/3` (`d_base` = base or start vs answer, `d_seed` = answer re-render vs answer, delta floor = replay tolerance). `S` is the mean of the two normalised distances, in [0, 1].
- **Item validity:** an item whose unchanged start program already scores `S_start >= 0.9`, or that has no headroom on any metric, is dropped (`item_valid: false`).
- **Reported separately:** `runnable` (the submission built and rendered; a NaN/Inf pixel counts as not runnable and scores 0), `effect_score`, and the snapshot and bundle hashes. `compliant` is decided by the rule check at `run`/`submit`, not by the scorer. Half-strength and wrong-location controls are not used yet, so the validity check is the headroom check alone.
- **Task text** (`kD146TaskText`): "Transfer the effect shown in the reference to this scene. Keep the camera, the geometry and the scene inputs unchanged. Edit only what the project allows, run it to look at your result, and submit the round you want scored." It replaces the old "Recover the render program".
- **R1 (ITEM_RULES.md)** limits only what the agent sees: the scorer may use renders of the answer program on the item's own scene.
