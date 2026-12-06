# A334 PathTracer camera shutter

PathTracer can integrate a moving camera over a box shutter. Set
`cameraShutter: true` on the PathTracer node, omit the `vbuffer`, `viewW`,
and `mvec` edges, and configure the scene camera:

```ts
scene.camera.setShutterInterval(0, 0.5);
```

The endpoints are fractions between the previous rendered pose (0) and the
current pose (1). They must satisfy `0 <= open <= close <= 1`. Equal endpoints
select the current pose, including the default `[0, 0]`. The first rendered
frame and the first frame after `camera.resetHistory()` also use the current
pose. The history advances once per graph execution. When averaging repeated
captures of one camera move, render the opening pose before each closing-pose
capture and accumulate only the closing-pose outputs. Use distinct random
seeds for those captures.

## Design

PBRT samples shutter time as part of the camera sample and transforms the
camera-space ray with the pose at that time. Cycles likewise samples time in
the camera kernel and uses it to interpolate the camera-to-world transform
before transforming the lens ray. A334 uses the two most recent rendered poses,
with linear translation and shortest-arc quaternion interpolation.
[PBRT camera implementation](https://github.com/mmp/pbrt-v4/blob/master/src/pbrt/cameras.cpp) ·
[Cycles camera kernel](https://github.com/blender/cycles/blob/main/src/kernel/camera/camera.h)

One primary V-buffer hit cannot represent visibility at multiple shutter
times. In camera shutter mode the existing TracePass draws one time stratum
per sample, applies the sampled pose to the primary ray, and traces the full
path. It uses the current camera's optics for perspective, perspective depth
of field, or orthographic projection. Primary visibility, background, alpha
and grid-volume segments, and subsequent bounces use the existing scene
queries and shading. GeneratePaths only computes sample offsets for adaptive
sampling in this mode. Shutter settings live on the Scene camera and the
serialized PathTracer property selects the graph interface. Unsupported
V-buffer edges fail graph compilation. RTXDI and RayDiffs fail property
validation. Connected NRD outputs fail execution with an explicit error.

## Impact and verification

Existing graphs use the default V-buffer mode and retain their shading and
random sample sequence. Shutter mode traces primary visibility once per
sample and can cost more as samples per pixel increase. The shutter only
moves the camera pose. Lens parameters, scene geometry, lights, and volume
data are fixed at their current-frame state. A334 uses two poses and a box
shutter, while Cycles can use several camera poses and a shutter curve.

Verify default sharp output against the same A217 base and test closed shutter,
a camera cut, yaw, and translation on a procedural emissive or sky scene.
Compare a moving-camera render through a high-contrast foreground and mirror
against a shutter-time reference built from static renders. Record raw linear
error and timing on the same pin.
