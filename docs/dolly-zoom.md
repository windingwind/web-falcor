# Dolly zoom

`DollyZoom` extends `CameraAnimation`. It samples authored position and target
curves and changes the physical focal length in proportion to target distance.
A subject plane facing the camera retains its projected size while background
perspective changes. Camera history remains owned by the regular frame loop.

```ts
const zoom = new DollyZoom({
    position: new Vector3Curve([
        { time: 0, value: new float3(0, 1, 7) },
        { time: 1, value: new float3(0, 1, 3.5) },
    ]),
    target: new Vector3Curve([{ time: 0, value: new float3(0, 1, 0) }]),
    referenceFocalLength: 40,
});
const binding = bindCameraAnimation(scene, zoom);
// Or capture directly: zoom.apply(scene.camera, presentationTime).
// binding.dispose() releases camera control.
```

`referenceTime` defaults to zero. Optional positive, ordered lens limits reject
out-of-range samples before changing the camera. Focal lengths are millimetres;
curve times are seconds. Focus distance follows the sampled target distance.
This does not compensate for subject deformation or arbitrary rotation.

Dependency: the camera-animation-track hook (including immutable curves).
No GPU dispatch or image history is allocated. Original MIT implementation;
no reference effect source was copied.
