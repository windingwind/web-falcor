# Depth write

`DepthWrite` turns a depth source into a D32Float depth buffer that the engine's raster passes can depth-test
against, and into float textures for compute readers. Typical uses: give a ray-marched or compute layer that knows its
view depth a real depth buffer, rebuild depth from a V-buffer, or copy GBufferRaster's depth into float textures.

## Inputs and outputs

| Field | Format | Meaning |
|---|---|---|
| `viewDepth` (in, optional) | any float, first channel | View depth for `source = LinearViewDepth` |
| `ndcDepth` (in, optional) | D32Float or any float, first channel | NDC depth for `source = NdcDepth`, e.g. `GBufferRaster.depth` |
| `vbuffer` (in, optional) | RGBA32Uint | `vbuffer` of GBufferRaster / VBufferRaster for `source = VBuffer` |
| `depth` (out) | D32Float | NDC depth; bind it as the depth attachment of a raster pass |
| `depthLinear` (out) | R32Float | View depth |
| `depthNdc` (out, optional) | R32Float | NDC depth, bit for bit the values of `depth` |

All inputs and outputs have the graph's default size; a size mismatch throws. The input of the selected source must be
connected; otherwise `execute` throws and names the missing input.

| Property | Values / default | Meaning |
|---|---|---|
| `source` | `LinearViewDepth`, `NdcDepth`, `VBuffer` / `LinearViewDepth` | Which input to read, by name |

The property is read through the shared `PropertyReader`: numeric values, other names and unknown properties are
rejected, and a rejected update leaves the pass unchanged.

```ts
graph.addPass(createPass(device, "DepthWrite", { source: "VBuffer" }), "Depth");
graph.addEdge("GBuffer.vbuffer", "Depth.vbuffer");
graph.addEdge("Depth.depth", "MyRasterLayer.depth"); // depth-test against the scene
graph.addEdge("Depth.depthLinear", "MyComputePass.viewDepth");
```

## Conventions

- **View depth** is the distance in front of the eye along the camera forward axis: `d = -z_view = clip w`. It is
  positive in front of the camera and is not the Euclidean distance to the eye.
- **Z convention: standard Z, not reversed Z.** The camera projection is `perspective()` in
  `packages/falcor/src/Utils/Math/Matrix.ts` (right-handed, depth range [0, 1]): NDC depth
  `z = (m23 − m22 d) / d` with `m22 = far / (near − far)` and `m23 = −far·near / (far − near)`, so `z = 0` at the near
  plane and `z = 1` at the far plane. Nearer is smaller: raster passes test with `Less` and clear depth to 1
  (`GBufferRaster`). The inverse is `d = m23 / (z + m22)`. Jitter only moves x and y, so it does not change depth.
- **Background (no geometry):** `depth` = 1, `depthNdc` = 1, `depthLinear` = +inf. A pixel is background when the
  source has no geometry there: LinearViewDepth input not finite or ≤ 0, NdcDepth input not finite, V-buffer miss or a
  hit that is not a triangle. `depth == 1` and `depthLinear == +inf` are both exact tests for background.
- **Near and far:** NDC depth ≥ 1 (at or beyond the far plane, where the rasteriser clips) is background. NDC depth < 0
  (in front of the near plane) is clamped to the near plane, as with depth clamping: `depth` = 0 and `depthLinear` =
  the camera's near distance. The surface stays an occluder instead of vanishing.
- **Pass-through:** `NdcDepth` copies the NDC depth bit for bit into `depth` and `depthNdc` (in [0, 1)).
  `LinearViewDepth` copies the view depth bit for bit into `depthLinear`.

## Precision

`DepthConversion.ts` is the float32 CPU reference of every conversion (`ndcFromViewDepth`, `viewDepthFromNdc`,
`resolveViewDepth`, `resolveNdcDepth`, `resolveClipPosition`). The GPU agrees with it within 4 float32 steps (`4 · 2^-23`, absolute for NDC
depth, relative for view depth): the GPU may fuse the multiply-add and WGSL allows 2.5 ULP for a division.

| Source | `depth` against GBufferRaster `depth` | `depthLinear` |
|---|---|---|
| NdcDepth | bit for bit | `m23 / (z + m22)`; within 2e-5 relative of the view depth of `posW` (measured 1.0e-5) |
| LinearViewDepth (view depth of `posW`) | within 2e-6 NDC (measured 1.8e-7) | the input, bit for bit |
| VBuffer | within 2e-6 NDC (measured 2.4e-7) | clip w of the rebuilt hit; within 2e-5 relative of the view depth of `posW` (measured 2.7e-7) |

The bounds are those asserted by the GPU tests on the test scene (view depths of a few metres, near 0.1, far 1000); the measured values are from vp01 (RTX 4080 SUPER, driver 610.57.04). View depth rebuilt
from NDC depth loses precision with distance: one float32 step of NDC depth is about `d / near · 1.2e-7` relative.
For example, this is 1.2e-4 at 100 m with near = 0.1. Prefer `depthLinear` from `LinearViewDepth` or `VBuffer`
when far view depths must be exact.

**Depth-test compatibility.** A raster pass that depth-tests against `depth` gets the same result as against
GBufferRaster's depth. With NdcDepth this holds for every pixel. With the rebuilt sources it holds wherever the tested
fragment is farther than 2e-6 NDC from the surface. The GPU test draws full-screen probe planes at five depth
quantiles of the scene with `Less` against both buffers.

## How the depth target is written

WebGPU cannot bind a depth format as a storage texture, and it cannot copy a colour texture into a depth texture. The
pass therefore runs two GPU steps:

1. `DepthWrite.cs.slang` (compute, 16 × 16 groups) resolves the source into `depthNdc` and `depthLinear`. When
   `depthNdc` is not connected, it writes to a pass-owned R32Float texture instead.
2. `DepthWrite.ps.slang` is a full-screen raster pass (`FullScreenPass`, depth compare `Always`, depth write on, no
   colour target). It returns the NDC depth as `SV_Depth` (WGSL `frag_depth`). The output must be a struct member:
   the engine's Slang build lowers an `SV_Depth` return value to `@location(0)` instead of `frag_depth`. depth32float stores every float32 in
   [0, 1] exactly and the viewport range is [0, 1], so `depth` holds the resolved values unchanged.

The VBuffer kernel is compiled with the scene defines and rebuilds each hit with `gScene.getVertexData` (world-space
vertices at the V-buffer barycentrics). It projects the hit with the camera's current view-projection matrix, the
matrix the rasteriser used: NDC depth = clip z / clip w, view depth = clip w. The other kernels take `m22`, `m23` and
`near` from `scene.camera` as constants and do not bind the scene.

## Determinism, cost and limits

The pass has no randomness and no history; the same inputs and camera give the same outputs bit for bit (tested
across fresh graphs and repeated executes). Cost: one compute dispatch and one full-screen draw. Memory: one
R32Float frame (4 bytes per pixel) only when `depthNdc` is not connected.

Limits:

- The engine camera is perspective only, so there is no orthographic mode.
- Without a scene there is no camera, so every output holds the background values.
- The VBuffer source rebuilds triangle hits only. Curves, SDF and custom-primitive hits are background.
- Inputs must be single-sample and the same size as the outputs. There is no MSAA resolve or rescaling.

Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. No external
reference was used beyond the engine's own projection (Matrix.ts `perspective`, mirroring upstream Falcor) and its
V-buffer decoding (`HitInfo`, `Scene.getVertexData`).
