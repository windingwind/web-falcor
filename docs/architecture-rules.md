# web-falcor — Architecture Rules & Conformance

Part of the [web-falcor design docs](README.md). Complements [architecture.md](architecture.md), [extending.md](extending.md), [scripting.md](scripting.md), and [shader-system.md](shader-system.md).

---

## 1. Core Design Principle: Everything as Render Graph Node

Every rendering, lighting, preprocessing, and post-processing capability in `web-falcor` must be expressed as a first-class `RenderPass` node in a `RenderGraph`, or as an explicit, validated property on such a node:

- **One capability, one node:** Features are composed by connecting `RenderPass` nodes through declared graph edges (`addInput` / `addOutput`), never by embedding a private sub-pass inside another pass ("no pass inside a pass", no hidden passes).
- **Explicit, validated properties:** Every pass parameter is configurable via `setProperties()` / `getProperties()`, validated atomically with `PropertyReader` + `PropertyReader.rejectUnknown()`, and round-trips cleanly through `RenderGraph.exportScript()`. Unknown or misspelled property keys must throw rather than silently fall back to defaults.
- **Fixes always on:** Correctness fixes belong unconditionally in the engine; do not leave dead compatibility toggles, hidden fallback passes, or silently ignored properties behind.

---

## 2. Architecture Rules (R1–R7)

Derived from the `web-falcor` core (`RenderGraph`, `RenderPass`, `Scene`, `MaterialSystem`) and reference passes:

| Rule | Name | Requirement | Primary References |
|---|---|---|---|
| **R1** | **Graph node with declared I/O** | Every rendering feature is a `RenderPass` node in a `RenderGraph` with all inputs and outputs declared in `reflect()`. | [architecture.md](architecture.md), [extending.md](extending.md), `RenderPass.ts` |
| **R2** | **Edges only, no hidden side channels** | Passes communicate only through declared graph edges/resources (or paired `RenderData.dictionary` metadata only when explicitly paired with an edge, preferring typed buffer/texture edges). Never use hidden globals, shared mutable module-level GPU resource caches, or private sub-pass invocations. | `RenderPass.ts`, `RenderGraph.ts` |
| **R3** | **Scriptable, serializable properties** | Pass behavior is controlled via properties that reject unknown keys (`PropertyReader.rejectUnknown()`), apply updates atomically in `setProperties()`, and round-trip identically through `getProperties()` and `RenderGraph.exportScript()`. No dead or silently ignored properties. | [scripting.md](scripting.md), `PropertyReader.ts`, `RenderGraph.ts` |
| **R4** | **Scene & Material system** | Scene, light, environment-map, and material data flow through `Scene`, `MaterialSystem`, and `MaterialExtension`—never pass-private copies or out-of-band file re-parsing. | [architecture.md](architecture.md), `MaterialExtension.ts` |
| **R5** | **Shader-system conventions** | Shader features use Slang defines/specialization, `ShaderOverrides.ts`, and `shader-file-list.json` (`npm run shaders:list`). Never edit upstream `./Falcor/Source/` or ad-hoc string-patch shaders. | [shader-system.md](shader-system.md), [extending.md](extending.md) |
| **R6** | **Graph-shape independence** | No pass assumes a specific neighbor or graph topology beyond what it declares in `reflect()`. Disconnecting or rewiring an optional edge must have explicit, documented semantics—never silent mode-switching. | `RenderGraph.ts`, `RenderPass.ts` |
| **R7** | **Meaningful compiler checks** | `RenderGraph.compile()` validates input/output types, formats, sizes, and edge bindings without weakening checks (e.g. unsized raw buffers `width === 0` are permitted while fixed-size buffer mismatches still fail). | `RenderGraph.ts` |

---

## 3. Violation & Risk Labels (V1–V4, P9)

Architecture audits and conformance tests classify recurring anti-patterns using the labels below:

| Label | Rules Violated | Anti-Pattern | Failure Mode | Conforming Pattern |
|---|---|---|---|---|
| **V1** | R1, R2, R3, R6 | **Hidden sub-pass (pass inside a pass)** — e.g. `DeferredLighting` privately instantiating and running `GlassRefraction` or `EnvSH`, or `ToneMapper` embedding an internal `Luminance` pass. | Double-compositing when a graph also adds the explicit node; invisible to `getPass()` / `exportScript()`; stale cached state; outputs (`diffuse` + `specular`) disagree with `color`. | Promote every sub-pass to a first-class `RenderPass` node wired via explicit graph edges (`DeferredLighting.color -> GlassRefraction.color`, etc.). |
| **V2** | R3 | **Dead or silently ignored properties** — properties accepted by constructor/`setProperties()`, serialized by `exportScript()`, and uploaded to CBs, but bypassed in shaders so changing them has zero pixel effect. | Scripts and tests set options that validate and round-trip cleanly yet produce no visual change. | Wire every declared property to an active code path, or remove obsolete properties and reject them with a clear error. |
| **V3** | R3 | **Missing `setProperties()` or unknown-key rejection** — inheriting the no-op base `RenderPass.setProperties()`, mutating partial state on error, or reading `props.get(...)` without `PropertyReader.rejectUnknown()`. | Live `pass.setProperties(...)` silently no-ops; typos or removed option names silently fall back to defaults instead of throwing. | Parse constructor and `setProperties()` through a shared `PropertyReader` helper, validate all keys, call `reader.rejectUnknown()`, and commit atomically. |
| **V4** | R1, R3 | **Cross-pass feature inlined via `#include` instead of a graph node** — e.g. `SkyVisibility` + one-bounce GI inlined across `DeferredLighting`, `StyleShade`, and `GlassRefraction` via a shared `.slangh`. | Cannot be inspected, denoised, cached, or rewired via graph edges; parameters diverge or get hardcoded in secondary consumers. | Factor shared multi-pass computations into a dedicated `RenderPass` node emitting typed outputs consumed via optional graph edges. |
| **P9** | R6 | **Implicit graph-topology fallback** — e.g. disconnecting `CascadedShadowMap` while `shadowMode: "ShadowMap"` silently switching every light to ray-traced shadows via the implicit scene BVH. | Removing or rewiring a graph node silently changes shading semantics instead of following an explicit mode. | Make hybrid/fallback modes explicit properties (e.g. `"ShadowMap"` vs `"Hybrid"` vs `"RayTraced"`) so graph rewiring has predictable semantics. |

---

## 4. Automated Conformance Suites

Conformance with R1–R7 is enforced continuously by two suites:

- **CPU contract & static guards:** `packages/render-passes/tests/pass-contract.test.ts`
  - Verifies unknown-key rejection on both `createPass()` and `setProperties()`, atomic rollback on invalid updates, constructor-vs-`setProperties()` equivalence, and `getProperties()` round-trip fixpoint (R3 / V3).
  - Static source guards scan `packages/render-passes/src/**` to forbid:
    1. A `RenderPass` subclass directly instantiating another `RenderPass` subclass (R1, R2 / V1).
    2. New module-level `Map`/`WeakMap` GPU resource caches shared across pass instances (R2).
    3. Direct imports or patches referencing `Falcor/Source/` (R5).
- **GPU conformance suite:** `tests/gpu/suites/arch-conformance.gpu.test.ts`
  - `ArchConformance.propertySetEquivalenceAndRoundTrip` — live `setProperties()` and `exportScript()` / re-import produce pixel-identical output (R3 / V3).
  - `ArchConformance.nonDeadProperties` — declared lighting/glass properties visibly affect rendered pixels (R3 / V2).
  - `ArchConformance.noHiddenGlassDoubleComposite` — explicit `GlassRefraction` after `DeferredLighting` does not double-composite and `diffuse + specular` agrees with `color` (R1, R2, R6 / V1).
  - `ArchConformance.graphRewiringAndStateIsolation` — passes sharing a `vbuffer` in one graph match separate-graph renders with no shared mutable state leaks (R2, R6).
