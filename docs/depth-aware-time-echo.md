# Depth-aware time echo

`DepthAwareTimeEcho` composites past copies of a selected subject into the live frame with correct depth order:
the duplicate walks of music videos (Kylie Minogue, "Come Into My World", 2002) and stroboscopic afterimages.
Each frame stores the visible subject and its view depth in a `HistoryTextureRing`; up to eight echoes are read
back. An echo shows only where it lies in front of the live surface by more than `depthBias`, so live geometry
and the live subject occlude it; overlapping echoes are blended far to near. Place it before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `src` | RGBA, linear HDR | Live color |
| `posW` | RGBA32Float | World position from GBufferRaster; `w = 0` where there is no geometry |
| `subjectMask` (optional) | R channel | SubsetRaster `subsetMask`: code 1 = subject visible. Unconnected: every surface is echoed |
| `dst` | RGBA32Float | Live color with echoes; alpha = `src` alpha |

| Property | Range / default | Meaning |
|---|---|---|
| echoCount | 1–8 / 4 | Number of copies (eight history slots fit WebGPU's 16 sampled textures per stage) |
| echoSpacing | 1–120 frames / 6 | Delayed: copy k shows k × spacing frames ago. Strobe: a sample every spacing frames |
| timing | Delayed, Strobe / Delayed | Delayed copies keep moving; strobe copies are frozen samples |
| opacity, decay | 0–1 / 0.6, 0.7 | Newest copy's opacity; each older copy is multiplied by `decay` |
| tint, tintStrength | RGB 0–16, 0–1 / [0.55, 0.8, 1], 0.35 | Copies blend toward a monochrome version in `tint` at constant luminance |
| depthBias | 0–10 m / 0.02 | Copies must be this much nearer than the live surface (a still subject keeps the live frame on top) |
| reprojection | Screen, World / World | Screen: copies stay at their captured pixels. World: re-projected into the current camera |
| historyBudgetMiB | 1–16384 / 512 | Ceiling for the history textures; an over-budget configuration throws on execute |

```ts
const subject = createPass(device, "SubsetRaster", { instanceMask: characterInstances });
graph.addEdge("GBuffer.vbuffer", "Subject.sceneVBuffer");
const echo = new DepthAwareTimeEcho(device, new Properties({ echoCount: 4, echoSpacing: 8, timing: "Delayed" }));
graph.addEdge("Lighting.color", "Echo.src");
graph.addEdge("GBuffer.posW", "Echo.posW");
graph.addEdge("Subject.subsetMask", "Echo.subjectMask");
```

**World reprojection.** Each captured texel is rebuilt in world space with the camera it was captured with (kept
as ring metadata) and forward-splatted into the current camera. Two dispatches per echo keep the nearest sample
with 32-bit atomics: the largest inverted depth key wins, then the largest texel index among equal keys, so the
result is deterministic. One-pixel cracks between magnified splats are closed only where both opposite neighbours
were hit, so silhouettes are not dilated. Surfaces the subject never showed to the camera cannot appear: a copy
seen from a new side keeps its old face. Camera jitter is not modelled (under half a pixel).

**Memory.** History is RGBA16Float (8 bytes per pixel): half floats keep HDR color and about 1 cm of depth at 20 m.
Delayed timing keeps echoCount × echoSpacing frames plus a write slot (4 × 6 at 1920 × 1080 ≈ 415 MB); strobe
timing keeps echoCount + 1. World reprojection adds two 32-bit buffers of echoCount × pixels.
`allocatedBytes` reports the total and `dispose(context)` releases it (RenderGraph has no teardown hook).

**Determinism.** `HistoryTracker` resets on a fresh pass, `resetHistory()`, scene or camera changes, cuts, resizes
and changes of timing, count or spacing. The first frame after a reset has no echoes and equals `src` bit for
bit, as does `opacity` 0. Replaying a shot after `resetHistory()` reproduces a cold render bit for bit, in both
reprojection modes. Invalid or unknown properties throw and leave the previous state unchanged.

Dependency: history-texture-ring. Original implementation under the project's licence; no Shadertoy or NC source adapted.
