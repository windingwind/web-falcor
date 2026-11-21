# Stereo views

`StereoViews` renders a stereoscopic pair from the scene camera: a side-by-side image and the two eye images, for
stereo stills, VR previews or depth-from-stereo data. Two eye cameras sit half the interpupillary distance (IPD) to
each side of the scene camera and converge at the convergence distance, by default with off-axis (asymmetric) frusta.
Each eye is rendered by its own inner graph through a `MultiViewSubgraph` (catalogue H11); the scene camera itself is
never modified.

```ts
const graph = new RenderGraph(device, "Stereo");
graph.onResize(1920, 1080); // per eye; the side-by-side output is 3840 x 1080
graph.addPass(createPass(device, "StereoViews", { interpupillaryDistance: 0.064, convergenceDistance: 2.5 }), "Stereo");
graph.markOutput("Stereo.sideBySide");
graph.markOutput("Stereo.left");
graph.setScene(scene); // scene.camera.setAspectRatio(1920 / 1080), as for a mono render
graph.execute(device.renderContext);
```

## Inputs and outputs

No inputs: the pass renders the scene itself.

| Output | Size | Content |
|---|---|---|
| sideBySide | 2W x H | Left eye in the left half, right eye in the right half (full-width side by side) |
| left, right | W x H (optional) | One eye each; any subset may be connected (sideBySide is always allocated) |

W x H is the graph's default resolution. All outputs use `outputFormat`. Each eye has the scene camera's lens:
vertical field of view, aspect ratio (set it to W / H) and depth range.

## Parameters

| Property | Range / default | Meaning |
|---|---|---|
| interpupillaryDistance | [0, 1000] / 0.064 | Eye separation in scene units (64 mm adult average; 0 = both eyes are the scene camera) |
| convergenceDistance | [0.001, 1e6] / 2 | Distance along the camera axis where both eyes see the same pixel (zero parallax) |
| projection | OffAxis, ToeIn, Parallel / OffAxis | How the eyes converge (below) |
| outputFormat | RGBA32Float, RGBA16Float, RGBA8Unorm / RGBA32Float | Format of all outputs; RGBA8Unorm clamps to [0, 1], linear (no sRGB encoding) |
| viewBudgetMiB | [1, 16384] / 1024 | Ceiling for the eye graphs' resources plus the eye array |

Updates are validated as a whole: an invalid value or an unknown name throws and leaves every property as it was.
Enums are set by name. `setViewGraph(buildGraph, "Pass.field")` replaces the eye graph (default: GBufferRaster with
the Center sample pattern + DeferredLighting with ray-traced shadows, which do not depend on the eye, unlike shadow
maps fitted to each frustum), e.g. with a path tracer or a G-buffer channel. The default eye graph is the usual mono
raster graph and leaves `GBuffer.viewW` unconnected: GBufferRaster clears viewW to zero where there is no geometry, and
DeferredLighting fed with it would look the env map up in the zero direction (one flat colour instead of the sky).
Without it, DeferredLighting takes every pixel's direction from the eye camera, off-axis shift included. Custom eye
graphs that connect viewW have the same flat background.

Projections (P. Bourke, "Calculating stereo pairs", 1999):
- **OffAxis**: parallel optical axes, each eye's principal point shifted towards the other eye, so both image planes
  coincide at the convergence distance. No vertical parallax; the usual choice.
- **ToeIn**: both eyes rotated towards the convergence point on the rig axis, symmetric frusta. Adds vertical parallax
  towards the image corners (keystone); provided for comparison and for rigs that toe in.
- **Parallel**: parallel axes, symmetric frusta; zero parallax at infinity (convergenceDistance unused).

For a point on the rig axis at depth Z, with f = W / (2 tan(fovX / 2)) the focal length in pixels and C the convergence
distance, the disparity (left column minus right column) is f * IPD / Z (Parallel), f * IPD * (1/Z - 1/C) (OffAxis) and
2f * tan(atan(IPD / 2Z) - atan(IPD / 2C)) (ToeIn); `onAxisDisparityPixels` computes it.

## Engine additions

- `Camera.setProjectionShift(x, y)`: moves the principal point by (x, y) in NDC (off-axis frustum). It enters the
  jitter-free matrices (so motion vectors are those of the camera's own motion) and the ray basis (`cameraW` becomes the
  ray through NDC (0, 0)), so rasterized and ray-generated views agree. GBuffer passes do not touch it; a zero shift is
  bitwise the upstream camera.
- `DerivedView.projectionShift` and `MultiViewSubgraph.setViews(views)`: per-view shift, and replacing views (same count)
  without rebuilding the inner graphs. The pass rebuilds its eye views from the scene camera every frame, so the rig
  follows motion, zoom and property changes without reallocating.

Unconnected per-eye outputs are bound to one 1 x 1 placeholder each: WebGPU rejects one texture on two writable
storage bindings of a dispatch as aliasing.

## Determinism

The pass keeps no state of its own; the eye cameras roll their own previous-frame matrices (H11), and the eyes follow
the scene camera's cuts. Fresh graphs repeat bit for bit and a shot rendered after other shots equals its cold render.
At zero IPD each eye, and each half of the side-by-side image, equals a mono render of the eye graph bit for bit (for a
scene camera whose derived pose is exact, e.g. axis-aligned; tilted cameras agree to float32 rounding of the pose).

## Cost

Two executions of the eye graph per frame (about twice a mono render), one texture copy per eye and one compose
dispatch over 2W x H. Memory with the default eye graph: 52 bytes per eye pixel including the RGBA32Float eye array
(measured), about 216 MB for two 1920 x 1080 eyes. `allocatedBytes` reports it and `dispose(context)` releases it.

## Limits

- Two eyes; no N-view array (a `MultiViewSubgraph` with more shifted views would give one, outputs aside).
- Full-width side by side only; half-width (anamorphic) side by side, top-bottom and anaglyph are not produced.
- Ray tracers clip at near/far planes perpendicular to the shifted `cameraW`, not to the optical axis; only rays that
  reach the far plane notice. Passes that treat `cameraW` as the view axis (FroxelFog slicing, VolumetricClouds) see
  the shifted axis inside the eyes.
- The scene camera's own projection shift, jitter and aperture are not passed to the eyes (eyes are pinhole cameras).

## Tests

CPU (`packages/render-passes/tests/stereo-views.test.ts`, 10): projection shift moves NDC exactly and agrees with the
ray basis; zero shift is bitwise the upstream camera; zero-IPD eyes are the scene camera; off-axis eye matrices equal the
shared-window frustum; toe-in eyes aim at the convergence point; on-axis disparity in all three projections;
`setViews` validation; atomic properties. GPU (`stereo-views.gpu.test.ts`, 10): eye matrices and rendered positions,
main camera untouched; disparity at 1.25 m and 4 m in all three projections (within 1e-2 pixels); GBufferRT eyes match
rasterized eyes under the shift; zero IPD equals mono bit for bit, also with a varying env map (sky pixels included); only sideBySide or only left connected renders without validation errors and gives the same images; RGBA16Float / RGBA8Unorm outputs against the
RGBA32Float output; fresh graphs; cold vs consecutive; atomic property rejection.

Original implementation under the project's licence; no Shadertoy or NC source adapted. References: P. Bourke,
"Calculating stereo pairs" (1999); L. Lipton, "Foundations of the Stereoscopic Cinema" (1982); N. A. Dodgson,
"Variation and extrema of human interpupillary distance" (2004) for the default IPD.
