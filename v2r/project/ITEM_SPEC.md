# V2R Item Specification (`v2r-project/1`)

Every V2R benchmark item is a self-contained `web-falcor` TypeScript render-graph project. There is no separate JSON IR and no special-case photo item format: lighting, camera-look, grading, NPR, volumetric, and photo-editing items all use the same project layout, tools, and scoring contract.

---

## 1. Project Layout

```text
<item>/
  project.json          # read-only manifest (scene, dims, outputs, refs, editableScope, budgets)
  scene/                # read-only scene asset (.glb / .gltf / .scene.js)
  refs/                 # read-only target effect reference image(s) (rendered on Scene A != Scene B)
  graph.ts              # editable entry point exporting buildGraph(ctx): RenderGraph
  passes/               # custom RenderPass modules (<Type>.ts + <Type>.cs.slang); writable only in graph_and_passes
  library/              # read-only engine catalog docs generated from V2R.catalog()
    INDEX.md            # stage-grouped index of allowed registered passes
    TROUBLESHOOTING.md  # symptom -> fix guide
    cards/<Type>.txt    # per-node ports, defaults, ranges, and createPass example
    template/           # minimal custom RenderPass (.ts + .cs.slang) template
  artifacts/            # read-only to the agent; written by cli.mjs
    .baseline-topology.json  # starting graph.ts topology & properties (required for params_only)
    preview_NN/              # low-res preview outputs (<= 256 px, accumulate=1; never submittable)
    rNN/                     # full run round: run.json, src/ (immutable snapshot), output_*.png, inspect_*.png
    submission.json          # bound submitted round written by `submit`
    look-log.jsonl           # audit log of every `look` image delivery
```

Read-only zones (`project.json`, `scene/`, `refs/`, `library/`, `artifacts/`) cannot be modified by `write` or `edit`.

---

## 2. `project.json` Manifest & Editable Scope Tiers

`project.json` is validated strictly (unknown keys are rejected). Required fields: `schema` (`"v2r-project/1"`), `id`, `scene`, `width`, `height`, `outputs` (non-empty list of `"PassId.port"`), `refs`, and `editableScope`. Optional fields: `description`, `frameRate` (default `24`), `frames` (default `[0]`), and `budgets`.

Three `editableScope.mode` tiers control what an agent may change:

| Tier (`editableScope.mode`) | Writable Files | Structural Rules |
|---|---|---|
| `params_only` | `graph.ts` | Pass list, pass types, edges, and marked outputs must match `.baseline-topology.json`. Only parameters on `editablePassIds` / `editableParams` may change. |
| `graph` | `graph.ts` | May add, remove, rewire, and configure registered library passes. `passes/` is read-only. |
| `graph_and_passes` | `graph.ts`, `passes/*.ts`, `passes/*.cs.slang` | May also author and register custom `RenderPass` + Slang compute shaders (optionally restricted by `allowedPassFiles`). |

---

## 3. Rules & Compliance

One shared rule engine (`rules-core.mjs` + `rules.mjs`) runs on `write`, `edit`, `run`, and `submit`:

- **Import allowlist**: `graph.ts` may import only `@web-falcor/falcor`, `@web-falcor/render-passes`, and `./passes/<Name>.js`. Custom passes may also import `./<Name>.cs.slang?raw`. Filesystem, network, `eval`, `new Function`, and `process.env` are forbidden.
- **Node policy (`resolveNodePolicy`)**: camera and geometry edit nodes (`CameraEdit`, `ObjectEdit`, and related scene-mutating passes) are denied by default unless explicitly opted in via `allowedNodeTypes` or overridden via `deniedNodeTypes`. Unchanged baseline passes inherited from the starting `graph.ts` remain valid. `library/` generation uses the exact same `resolveNodePolicy` so offered cards always match enforced rules.
- **Numeric literal cap**: `maxEmbeddedNumbers` limits numeric literals per editable TypeScript file to block hardcoded per-pixel tables or image patches.
- **Submission integrity**: `submit [rNN]` accepts only `^r\d+$` rounds (previews are rejected) whose `run.json` has `ok === true`, `compliant === true`, and `runnable === true`, verifies SHA-256 `srcHashes` on `artifacts/rNN/src/`, and re-runs rule checks against the recorded baseline.

---

## 4. Library & Inspection

- `library/` is generated directly from the engine's `V2R.catalog()` filtered by the item's node policy.
- `look` on `refs/*` returns only the image and dimensions (never comparison metrics). `look` on `artifacts/*` returns the image plus own-output float32 statistics (including pre-PNG `nonFiniteCount` for NaN/Inf detection).
- `run` records per-output picture warnings (black, over-exposed, NaN/Inf) in `run.json` without changing `ok`, and supports `--check`, `--preview`, `--frame`, `--accumulate`, `--frames a..b --warmup K` (with contact sheets), and `--inspect`.

---

## 5. Held-Out Scoring Contract

Scoring material lives **outside** the agent's project directory in a sibling bundle `<item>.scoring/`:

```text
<item>.scoring/
  scoring.json   # schema ("v2r-d146-scoring/1"), scorer ("effect-score/3"), held-out views, frames, accumulate (default 512)
  start/         # unmodified starting graph.ts (+ passes/)
  base/          # optional "missing effect" control (defaults to start/)
  answer/        # reference answer graph.ts (+ passes/)
```

1. **Snapshot binding**: `resolveSubmittedSnapshot` reads `artifacts/submission.json`, verifies `run.json` eligibility (`ok`, `compliant`, `runnable === true`) and `srcHashes` on `artifacts/<round>/src/`, and throws if no valid submission exists (no live-file fallback).
2. **Held-out rendering**: `renderScoringSet` renders `answer`, `answer_replay`, `start` (and optional `base`), and the submitted snapshot on every held-out view of **Scene B** (overriding the program's camera nodes with each held-out `view`).
3. **Metric (`effect-score/3`)**: `score_d146.py` computes normalized visual effect recovery relative to `start` (or `base`) and `answer`, reporting `runnable`, `compliant`, `nonFiniteCount`, and effect score separately. Items whose unmodified `start` already scores `>= 0.9` (`startValidMax`) are dropped as invalid.

---

## 6. Item Authoring Checklist

To add a new item (including photo-style grading/look items, which follow the exact same format):

1. Choose two distinct public scenes: **Scene A** (to render `refs/ref.png` with the answer effect) and **Scene B** (the item's `scene/` asset).
2. Provide a clean starting `graph.ts` with explicit default camera (`CameraEdit`) and lighting (`LightEdit`) nodes, plus `project.json` with strict `editableScope` and `outputs`.
3. Generate `library/` from `V2R.catalog()` and lock `artifacts/.baseline-topology.json` from the unmodified starting `graph.ts`.
4. Create `<item>.scoring/` with `scoring.json` (at least 2 held-out views of Scene B), `start/`, `answer/` (and optional `base/`).
5. Verify that `answer` is compliant and renders with `0` non-finite pixels, and that `start` scores below `startValidMax` (`0.9`).
