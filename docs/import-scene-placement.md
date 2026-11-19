# Placement on scene import

`SceneBuilder.importScene(path, { transform })` clones a finite, invertible affine
`float4x4` or `TransformBridge` when the command is recorded. At resolution it
places only that import's triangle meshes, animation roots, skins, lights and
cameras. Existing imports remain unchanged. Source node IDs and bone bindings
are preserved by appending a placement parent rather than inserting indices.

```ts
const placement = float4x4.identity();
placement.set(0, 3, -2);
builder.importScene("/assets/actor.glb", {
    animationClip: "Walk", transform: placement,
});
```

Matrices use row-major storage and column-vector multiplication. Placement is
applied after the asset's original root transform and before animation globals
reach rendering. Singular, non-finite and perspective matrices are rejected.
Cameras retain their lens and scale distance-valued fields along the view axis.
Swept-sphere curve placement is currently rejected; triangle scenes including
skinning and morph animation are supported. No per-frame GPU pass is added.

Depends on the clip-selection branch for the combined `importScene` options API
and its shared synthetic rig test. Original MIT implementation; no source copied.
