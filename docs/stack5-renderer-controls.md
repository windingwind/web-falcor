# Renderer controls for V2R stack/5

Use these controls after loading a scene. Item-specific overrides belong in the replay inputs so the same commands can be applied after a cold load.

## Contact shadows

Connect `GBufferRaster.vbuffer` to `ContactAO.vbuffer`. The pass traces a fixed cosine-weighted ray set around the surface normal and weights the nearest blocker by distance and returns an ambient visibility factor in `ao` (1 for unoccluded). Set `radius` in scene units to the contact distance the item should show. Its default is 0.6. Use the factor for indirect lighting. Emissive triangles are skipped by this contact pass, so light strips and display panels keep their fill on nearby walls. Direct shadow rays keep their own visibility rules.

## Rectangular area lights

Use `setAreaLights` with a list of names, positions, normals, up vectors, full rectangle sizes and RGB radiances. The normal points toward the lit side. Sizes use scene units. An empty list removes the item lights. Imported lights are preserved.

`DeferredLighting.areaLightGrid` is the number of samples per axis (16 by default, or fewer for interactive previews). Set `shadowMode: "RayTraced"` for partial occlusion of the lit rectangle. The pass jitters its samples independently at every pixel using a stable seed. Cost scales with the number of shadow samples and lights.

## Materials and asset preflight

Call `listMaterials` to obtain indices for the current scene, then `setMaterials` with a list of indexed edits. The editable glTF material factors are linear RGBA base color, metallic and roughness. An empty list restores the imported factors. Texture and material assignments stay in the asset.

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

Perspective camera inputs include position, target, up vector and horizontal field of view in degrees. Optional fields include `depthRange: [near, far]` in scene units, `projectionShift: [x, y]` in normalized projection coordinates, and `focalDistance` and `apertureRadius` in scene units for lens-aware rendering. Omitting optional settings restores the loaded camera's original values. Replay keyframes can also carry these settings.

## Historical motion and cuts

Read `GBufferRaster.mvec` as `RG32Float`. Each XY pair is previous UV minus current UV, with a top-left origin and positive Y down. Multiply by frame width and height for pixel units. Use a pass instance name in a driver readback, for example `G.mvec` when the graph names its G-buffer `G`.

Send `cut: true` on the first `stepSeq` of the new shot, with its camera and frame time. The reply contains the incremented `epoch`. A single-sample raster cut returns exact zero motion. Send the next ordinary frame with `cut` omitted so it can use the new shot's history. Calling `cameraCut()` separately advances the temporal epoch. Use the per-frame flag when checking the raster motion channel. For raw integer IDs, use a single-sample readback.

These ports are available for DEV adapter checks on the renderer work branch. The certified runtime manifest will name the channels exercised by the merged stack.
