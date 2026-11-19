# Read-only animation node poses

Use `scene.setAnimationPoseTracking(true)` and call `scene.animate(sourceTime)`
through the normal update path. `scene.getAnimationNodeCount()` returns the source
animation graph size. `scene.getAnimationNodePose(nodeID)` returns owned copies
of the evaluated world matrix and previous evaluated matrix, plus their requested
scene times. A first tracked pose has no previous matrix.

```ts
scene.setAnimationPoseTracking(true);
scene.animate(sourceTime);
const pose = scene.getAnimationNodePose(headNodeID);
if (pose) camera.setTarget(transformPoint(pose.world, headLocalOffset));
// Apply other camera controls after scene animation and before graph execution.
```

Indices refer to source scene-graph nodes, including joints; they are not mesh or
material IDs. Tracking off or no evaluation since enabling returns null. An invalid
index throws. Disabling tracking releases snapshots. Pausing scene animation leaves
the last evaluated snapshot; it does not sample a new pose behind the user's back.

Matrices come from the existing evaluator after loop/hold rules. Time metadata
records the requested source time; it is not a claim that a held node moved at
that time. “Previous” means previous animation evaluation, not an arbitrary
presentation frame or an automatic multi-substep motion-blur sample. Consumers
which render multiple times per animation tick retain their own frame metadata.

This is an opt-in CPU query hook, not new skinning, a surface/barycentric sampler,
or an effect implementation. Default scenes retain no extra matrices. Tracking
stores two float32 matrices per node (128 packed bytes per node, plus host-object
overhead); queries copy at most two matrices. No GPU buffers or shader paths change.
Original implementation under the project licence.
