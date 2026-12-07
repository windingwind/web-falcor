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
- **`look`:** views own artifacts/previews (`artifacts/rNN/*.png`) and reference images (`refs/*.png`).
  - **Standing rule:** `look` **never** computes any comparison metric (no L1, no PSNR, no diff) against `refs/`. For `artifacts/**` it returns single-image stats of the agent's **own** output (`finite`, `minRgb`, `maxRgb`, `meanRgb`, `meanLuminance`); for `refs/**` it returns view-only metadata (`width`, `height`, `path`).

## 4. Sample Project

`v2r/examples/d146-sample-project/` is a self-contained `v2r-project/1` project (`studio_box.scene.js`, `graph.ts` with `FrameClock`, `CameraEdit`, `LightEdit`, `MaterialEdit`, `GBufferRaster`, `DeferredLighting`, `ToneMapper`, `ColorBalance`, and a different-scene `refs/style_ref.png`), verified end-to-end across all three scope mechanisms in:

- CPU contract test: `packages/render-passes/tests/d146-project-format.test.ts`
- Hardware WebGPU E2E test: `tests/gpu/suites/a432-d146-project.gpu.test.ts`
