# Multi-view subgraph

`MultiViewSubgraph` renders one scene through several cameras derived from the main camera, each with its own inner
render graph, and copies chosen inner outputs into one texture array per channel (array layer = view index). It is the
generic hook behind cube-map projections (`TrueWideAngleProjection`) and later portals or other multi-view effects.
The main camera, and every pass outside the subgraph, sees no difference.

```ts
const faces = createCubeFaceViews(cubeFaceTanHalfFov(512, 1)); // six faces, 1-pixel guard band
const subgraph = new MultiViewSubgraph(device, {
    views: faces,
    width: 512,
    height: 512,
    channels: { color: "Lighting.color", posW: "GBuffer.posW" },
    buildGraph: (device, view) => {
        const graph = new RenderGraph(device, `Face ${view.name}`);
        graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
        graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "RayTraced" }), "Lighting");
        graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
        return graph;
    },
    maxBytes: 512 * 1024 * 1024,
});
// Inside a pass's execute(), or anywhere a scene and context are at hand:
subgraph.execute(context, scene);
const color = subgraph.getChannel("color")!; // Texture2DArray, layer CubeFace.PositiveX .. CubeFace.NegativeZ
// On teardown: subgraph.dispose(context);
```

## Derived views

A `DerivedView` is expressed in the main camera's frame (Falcor view space: +x right, +y up, -z forward):

| Field | Range / default | Meaning |
|---|---|---|
| name | non-empty, no `/`, unique | Label in errors and the view's profiler event |
| forward, up | finite, non-zero, not parallel | Viewing direction and image up, relative to the main camera |
| offset | finite / [0, 0, 0] | View origin relative to the main camera position (scene units) |
| fovYDegrees | (0, 180) | Vertical field of view |
| aspectRatio | > 0 | Width / height of the image plane |
| nearZ, farZ | 0 < near < far / main camera's | Depth range |
| projectionShift | finite / [0, 0] | Principal-point offset in NDC (`Camera.setProjectionShift`): an off-axis frustum, e.g. a stereo eye |

Every frame the pose is rebuilt from the main camera's position, target and up vector (`deriveViewPose`, float64), so
views follow camera motion and animation exactly. `setViews(views)` replaces the views (same count) without rebuilding
the inner graphs, for views that change over time (a stereo rig following the main camera's zoom); the view cameras
keep their history, so a changed view moves like a moving camera. Views are pinhole cameras (aperture 0): thin-lens focal planes
perpendicular to each view's own axis would not agree across views. Exposure and focal distance follow the main camera.

`createCubeFaceViews(tanHalfFov)` returns the six faces in +X, -X, +Y, -Y, +Z, -Z order of the main camera's frame
(`CubeFace`, `kCubeFaceBases`): +X looks right, -Z looks forward (the front face is the main camera's own orientation),
side faces keep the camera's up, the top face's image up points backwards and the bottom face's forwards.
`cubeFaceTanHalfFov(resolution, guardBandPixels)` widens each face so that its inner pixels cover exactly 90 degrees and
bilinear lookups at a face edge read rendered texels.

| Option | Range | Meaning |
|---|---|---|
| views | 1–256 views | 256 is WebGPU's default `maxTextureArrayLayers` (one layer per view) |
| width, height | 1–8192 | Shared view resolution, so each channel is one texture array |
| channels | ≥ 1, `"Pass.field"` | Inner outputs copied into the channel arrays; formats must agree across views |
| buildGraph | function | Called once per view; must return a new graph each time |
| maxBytes | > 0 | Ceiling for inner graph field resources plus channel arrays (packed sizes) |

## Camera swap and restore

The main camera is whatever `scene.camera` is when `execute()` runs. It is never written to. Each view owns a `Camera`
that becomes the scene camera only while that view's inner graph executes: `Scene.withCameraOverride(camera, render)`
pushes it, everything reading `scene.camera` (passes, `bindShaderData`, `RenderGraph.execute`) sees it, and the
previous camera is restored when `render` returns or throws. Because the main camera object is not involved at all,
its position, target, up vector, focal length, aspect ratio, jitter (and jitter sequence), previous-frame matrices and
`historyEpoch` are bit-identical before and after. The override is not part of the camera list; `selectCamera` is
refused while one is active. Overrides nest, so a view graph may itself contain a subgraph (a portal inside a cube
face); a subgraph executed from inside one of its own views throws instead of recursing.

Jitter: view cameras start without a jitter pattern; the passes of the inner graph set one if they want it, exactly as
they would on a standalone camera (GBufferRaster's `samplePattern`). The main camera's jitter is not applied to views.

## Per-view history

`RenderGraph.execute` calls `beginFrame()` on the scene camera, which is the view camera during an inner execution.
Each view therefore rolls its own previous-frame view-projection: motion vectors are those of the view's own motion, and
`HistoryTracker` inside a view compares against that view's previous frame. Each view also has its own inner graph, so
stateful passes (TAA, feedback, history rings) keep per-view state. Views follow the main camera's cuts: a different
main camera, `Camera.resetHistory()` on it, or a re-primed main camera (no motion this frame, but moved since the
subgraph's last execute; `HistoryTracker`'s rule) resets every view, as does `subgraph.resetHistory()`. The previous
matrix of a view is the one it used on the subgraph's previous execute; skipping frames lengthens its motion vectors.

## Cost and memory

Each frame costs one inner graph execution per view (N times the inner graph's GPU work; six for a cube) plus one
texture copy per view and channel. Memory is every inner graph's field resources plus the channel arrays:
`allocatedBytes` reports their packed size. The budget is checked when the subgraph allocates (first execute, after
`dispose()` or a scene change); an over-budget configuration throws and leaves nothing allocated. `dispose(context)`
releases the inner graphs' field resources (`RenderGraph.releaseResources`), the channel arrays and the memory of inner
passes that implement `dispose(context)`; the subgraph stays usable and reallocates on its next execute. Example: six
512 × 512 faces with GBufferRaster (posW, vbuffer, depth) + DeferredLighting and two RGBA32Float channels is about
6 × 512² × (16 + 16 + 4 + 16 + 32) bytes ≈ 132 MB. Inner passes that load assets need `await subgraph.init()` first.

## Engine additions

- `Scene.withCameraOverride(camera, render)` and `Scene.hasCameraOverride()`: a scoped, nestable scene camera.
- `RenderGraph.getAllocatedBytes()` and `RenderGraph.releaseResources(context)`: accounting and deterministic release
  of the resources a graph allocates for pass fields (external inputs and pass-internal resources excluded).
- A graph executed from inside a pass no longer closes the profiler frame; the outermost execution does. Each view's
  inner execution appears under a profiler event named after the view.

## Tests and determinism

CPU tests (`packages/falcor/tests/multi-view-subgraph.test.ts`): cube face bases tile the sphere, poses of an
axis-aligned main camera are bitwise the hand-written ones, tilted poses keep local directions, posed cameras project
directions where the face basis says, validation, and a nested graph execution keeping one profiler frame. GPU tests (`multi-view-subgraph.gpu.test.ts`): each cube face equals
a standalone camera with that orientation bit for bit (tilted main camera: within 1e-3 m, measured identical); the main camera's full state and an outer graph's G-buffer
(posW, motion vectors, Halton jitter) are unchanged by a subgraph; per-face motion vectors match each face's own
previous matrix (and not a neighbour's), and main-camera cuts (reset, prime) reset every face; nested subgraphs compose;
budget, dispose and re-execution reproduce the same images; invalid configurations are rejected with the main camera
restored.

Original implementation under the project's licence; no Shadertoy or NC source adapted.
