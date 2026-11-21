# Segmentation map

`SegmentationMap` writes the ground-truth segmentation of an embodied camera: exact per-pixel instance, material and
class IDs decoded from the V-buffer, plus a palette visualisation that is for viewing only. Items compare the IDs
exactly across frames and pages.

## Inputs and outputs

| Field | Format | Meaning |
|---|---|---|
| `vbuffer` (in) | RGBA32Uint | `vbuffer` of GBufferRaster / VBufferRaster; required when a scene is set |
| `instanceId` (out) | R32Uint | Geometry instance ID + 1; 0 on background |
| `materialId` (out) | R32Uint | Material ID + 1; 0 on background |
| `classId` (out, optional) | R32Uint | Class of the material from `materialClasses`; 0 on background, `0xffffffff` = unlabelled |
| `visualization` (out, optional) | RGBA8Unorm | Palette colour of the visualised ID; background (0, 0, 0, 0). Not data |

All textures have the graph's default size; a size mismatch throws.

| Property | Values / default | Meaning |
|---|---|---|
| `materialClasses` | list of integers in [1, 0xfffffffe] / `[]` | Class ID of material index i at entry i; materials past the end are unlabelled |
| `visualize` | `Instance`, `Material`, `Class` / `Instance` | Which ID the palette colours, by name |
| `paletteSeed` | integer in [0, 2^32 − 1] / 0 | Seed of the palette hash |

`visualize` and `paletteSeed` are read through the shared `PropertyReader`. `materialClasses` is a list, so the pass
validates it itself. The whole update is validated before anything is applied; an invalid update throws and leaves the
pass unchanged.

```ts
graph.addPass(createPass(device, "SegmentationMap", { materialClasses: [1, 1, 2], visualize: "Class" }), "Seg");
graph.addEdge("GBuffer.vbuffer", "Seg.vbuffer");
graph.markOutput("Seg.instanceId"); // r32uint data; Seg.visualization only for viewing
```

## Encoding

- **0 is background** in every ID output: no hit, or a hit without a geometry instance (a volume). Every other value is
  a scene index + 1. `SegmentationIds.ts` is the CPU reference (`encodeSceneIndex`, `classOfMaterial`,
  `paletteColour`).
- **Instance ID** = geometry instance ID + 1. The geometry instance ID is `HitInfo.getInstanceID().index`, the index into
  the scene's instance list (`Scene.ts`): the triangle meshes in the order the scene holds them, then SDF grids, then
  curves. The web scene flattens instancing, so every placed copy of a mesh is its own geometry instance.
- **Material ID** = material index + 1, `gScene.getMaterialID(instance)`. This is the index after the scene builder's
  material optimisation and duplicate merge.
- **Class ID** = `materialClasses[material index]`, or `0xffffffff` ("unlabelled") when the list is shorter. User
  classes are ≥ 1, so 0 stays background.
- **Palette**: `jenkinsHash(id ^ jenkinsHash(seed))` (Falcor `HashUtils.slang`). Bytes 0–2 are mapped to [64, 255]
  for r, g and b, alpha is 255, and background is transparent black. The colours are a fixed function of ID and seed
  and match `paletteColour()` byte for byte.

### Are the IDs fixed by the scene file?

Yes, for a given scene file, engine version and SceneBuilder flags. They do not depend on asynchronous load order.
From reading the engine code (`SceneBuilder.ts`, `GltfImporter.ts`, `Scene.ts`):

- Importers append meshes in file order. The glTF importer visits the scene's root nodes depth-first and awaits each
  primitive in turn (`await visit(...)`), so a Draco decode cannot reorder meshes. Texture decodes run in parallel
  (`Promise.all`), but they land in index-addressed arrays.
- `SceneBuilder` then reorders meshes like native Falcor (`sortMeshesLikeNative`): static non-instanced meshes first,
  then dynamic meshes grouped by node, then instanced groups, then displaced variants. Each group keeps its order of
  first appearance. With graph optimisation on (the default), `removeMergedNodeInstances` runs before the sort. The
  only parallel step, the MikkTSpace tangent jobs (`Promise.all` over the worker pool), writes into per-mesh entries
  and does not reorder anything.
- The `Scene` constructor numbers geometry instances in that final mesh order, then SDF grids, then curves.

Consequences: the instance ID is **not** the glTF node or mesh index. It is the position after native's mesh sort, so a
static mesh can come before a dynamic one that precedes it in the file. Material IDs follow duplicate merging
(`removeDuplicateMaterials`, unless `DontMergeMaterials` is set): two differently named materials with identical
parameters share one ID, and the second name disappears. Material names are therefore not a stable key, and
`materialClasses` is indexed by material ID. A scene built directly from a mesh list (`new Scene(device, meshes, ...)`,
as in the tests) numbers instances and materials in list order.

## Determinism, cost and limits

No randomness, no history, no time input: the same V-buffer and scene give the same bits. The GPU tests cover camera
motion and return, fresh graphs and cold against consecutive renders (stateless, so they agree without a cut). Cost:
one compute dispatch (16 × 16 groups), one instance-data and one class-table read per covered pixel. Memory: the
outputs and a class table of 4 bytes per entry.

Limits:

- The IDs are only as fine as the V-buffer: one hit per pixel at the sample position, no sub-pixel coverage or
  anti-aliased edges. With a jittered G-buffer, edge pixels change with the jitter.
- IDs change when the scene file, the SceneBuilder flags or the engine's mesh sort change. Compare IDs only between
  renders of the same build.
- Alpha-tested holes follow the V-buffer: the pass reports whatever the rasteriser kept.
- No mapping by material name, for the reason above. No per-instance class table: the class comes from the material.

## Existing outputs reused or not

- **StyleAovs `ids` / `id`** decode the same hit the same way (instance → geometry instance data → material). That
  decoding is reused, and a GPU test checks `instanceId − 1` and `materialId − 1` against StyleAovs `ids` on every
  covered pixel. StyleAovs is not used as the output: it writes RGBA32Float values in which instance 0 and background
  are both 0, its `id` channel is a hash, and it is a compact pre-standard pass whose kernel also needs a scene for
  albedo, N·L and curvature.
- **SceneDebugger** `InstanceID` / `MaterialID` modes are colour visualisations from its own primary rays, not exact
  integer data on the graph's V-buffer.
- **SubsetRaster** re-rasterises a chosen set of instances. Its `instanceMask` uses the same geometry instance IDs
  (minus one), but it does not segment the frame.

Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. References: the
engine's V-buffer decoding (`HitInfo`, `Scene.getMaterialID`) and Falcor's `jenkinsHash` (Bob Jenkins' public 32-bit
integer hash, as in `Utils/Math/HashUtils.slang`).
