# Renderer controls for V2R stack/5

Use these controls after loading a scene. Item-specific overrides belong in the replay inputs so the same commands can be applied after a cold load.

## Contact shadows

Connect `GBufferRaster.vbuffer` to `ContactAO.vbuffer`. The pass traces a fixed cosine-weighted ray set around the surface normal and weights the nearest blocker by distance and returns an ambient visibility factor in `ao` (1 for unoccluded). Set `radius` in scene units to the contact distance the item should show. Its default is 0.6. Use the factor for indirect lighting. Emissive triangles are skipped by this contact pass, so light strips and display panels keep their fill on nearby walls. Direct shadow rays keep their own visibility rules.

## Rectangular area lights

Put new lights in the program’s [`ir.lighting`](stack5-lighting-protocol.md). A rectangle uses its world position, emission direction, up vector, full width and height, and intensity in cd/m². For example:

```json
{"op":"add_light","light":{"id":"user:window","type":"rectangle","position":[1,2,3],"direction":[0,-1,0],"up":[0,0,1],"size":[1.8,1.2],"intensity":500}}
```

Set `DeferredLighting.shadowMode` to `"RayTraced"` to see partial occlusion across the emitter. The default `areaLightGrid: 16` uses 256 samples per emitter per pixel. Each pixel uses its own fixed jitter pattern, so soft edges are smooth and replays use the same samples. Fewer samples speed up previews. Direct lighting, shadows and connected physics volumes use the same analytic lights.

On the wide-panel check, the 99th-percentile error in the soft-shadow region was 1.92%. At native size and 5× the remaining noise looked like fine grain. For the Bistro Blender check, the shadowed-to-unshadowed ratio cancels different texture filtering in the raster G-buffer and deferred pass. The maximum error with the same panel samples was 0.082% across 128 points. The comparison measures diffuse shadow visibility.

## Materials and asset preflight

Call `listMaterials` to obtain indices for the current scene, then `setMaterials` with a list of indexed edits. The editable glTF material factors are linear RGBA base color, metallic and roughness. An empty list restores the imported factors. Texture and material assignments stay in the asset. For an imported normal map with X and Y stored in red and green and an entirely zero blue channel, the importer reconstructs positive Z so direct lighting can use the map.

Install the validator once with `npm --prefix v2r/validation/gltf ci`, then run:

```sh
node v2r/validation/gltf/preflight.mjs scene.glb
```

The Khronos validator reports errors and warnings as JSON. A validation error returns exit status 1. External assets must resolve inside the glTF file's directory.

## Depth, distance and IDs

Connect `GBufferRaster.vbuffer` and `GBufferRaster.posW` to the corresponding `SensorAOV` inputs. All outputs use the same visible triangle. Preserve native values in readback and apply color only in previews.

| Output | Type | Value | Background |
| --- | --- | --- | --- |
| `viewDepth` | R32Float | Distance along the camera's forward axis, in scene units | `-1` |
| `rayDistance` | R32Float | Straight-line distance from the camera, in scene units | `-1` |
| `instanceId` | R32Uint | Scene instance index plus one | 0 |
| `materialId` | R32Uint | Scene material index plus one | 0 |

## Camera

Call `setCamera(camera, width / height)` for a still, or send the camera with `stepSeq`. The pose uses `origin`, `target`, optional `up` (default +Y), and `fov` (horizontal degrees).

- `depthRange: [near, far]` controls clipping in scene units, with `0 < near < far`.
- `projectionShift: [x, y]` offsets the principal point in normalized projection coordinates, positive right and up.
- `focalDistance` and `apertureRadius` use scene units. Radius zero gives a pinhole. To blur a raster image, connect `GBufferRaster.posW` → `SpatialFocusField.posW`, then connect its `cocField` and the lit image to `ApertureBokeh.cocField` and `ApertureBokeh.color`. Send `ApertureBokeh.dst` to the tone mapper.

Omitting an optics field restores that setting from the loaded camera. Replay keyframes can carry the same fields.

## Historical motion and cuts

Read `GBufferRaster.mvec` as `RG32Float`. Each XY pair is previous UV minus current UV, with a top-left origin and positive Y down. Multiply by frame width and height for pixel units. Use a pass instance name in a driver readback, for example `G.mvec` when the graph names its G-buffer `G`.

Send `cut: true` on the first `stepSeq` of the new shot, with its camera and frame time. The reply contains the incremented `epoch`. A single-sample raster cut returns exact zero motion. Send the next ordinary frame with `cut` omitted so it can use the new shot's history. Calling `cameraCut()` separately advances the temporal epoch. Use the per-frame flag when checking the raster motion channel. For raw integer IDs, use a single-sample readback.

For harness admission, use the exact pass instances and native formats in the [certification manifest](stack5-certification.md).
