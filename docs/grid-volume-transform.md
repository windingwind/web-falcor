# Grid volume placement

A `GridVolume` can be placed in the scene with a node, as in native Falcor, where `GridVolume` is an `Animatable`:

```python
volume = GridVolume('campfire')
volume.loadGrid(GridVolume.GridSlot.Density, 'campfire.vdb', 'density')
t = Transform()
t.translation = float3(2.0, 0.0, -1.5)
t.rotationEulerDeg = float3(-90, 0, 0)   # a Z-up VDB stood up in a Y-up scene
t.scaling = float3(0.01, 0.01, 0.01)     # centimetre voxels authored as 1 unit
sceneBuilder.addGridVolume(volume, sceneBuilder.addNode('campfireNode', t))
```

`SceneBuilder.addGridVolume(gridVolume, nodeID)` mirrors the native signature. The node's world matrix becomes the
volume transform (`GridVolume.transform`, a `float4x4`, or null). It is applied after each grid's own index → world map
(the voxel size and translation stored in the VDB), so the matrices the shaders read are

- `GridVolumeData.transform = volumeTransform · grid.indexToWorld`,
- `GridVolumeData.invTransform = grid.worldToIndex · inverse(volumeTransform)`,
- bounds: the axis-aligned box around the eight transformed corners of the grids' world bounds.

**Default.** Without a node (or with native's `NodeID::Invalid`) the transform is null and the volume uploads the
grid's own matrices and bounds, the same bytes as before placement existed (checked by a GPU test against a hash
recorded on the previous engine).

**What was missing.** The web `GridVolume` had no volume transform, `addGridVolume` took no node, and the upload
hard-wired an identity volume transform. A grid therefore sat wherever its VDB's index → world map put it: imported
VDBs exported from Z-up tools lay on their side in Y-up scenes, at the origin, at the authoring scale, with no way to
move, turn or scale them from a pyscene.

**Limits.** Placement is static: a node in a subtree that a scripted animation moves is rejected at build time with a
clear error (the volume is uploaded once and on grid playback, so it would be left behind). The transform must be
finite and invertible. The scene cache stores it (absent = identity, so older caches load unchanged).

**Consumers.** The placement is honoured by everything that reads `GridVolumeData`: GridVolumeSampler (transmittance
and distance sampling), SceneDebugger's volume view, and `PlaceableVolume`'s GridVolume source. Falcor's PathTracer
does not render grid volumes at all (TracePass maps `HitType::Volume` to a miss and PathTracer.slang knows only
homogeneous material volumes); adding heterogeneous volumes to it is a separate, larger change.

Licence: Original implementation under the project's licence; it mirrors native Falcor's `GridVolume` / `Animatable`
placement semantics. No Shadertoy or NC source adapted.
